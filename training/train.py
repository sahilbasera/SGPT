"""Train SGPT on prepared shards with CPU or CUDA. Run as python -m training.train."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from datetime import timedelta
from itertools import islice
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from typing import Optional

import torch

from data.shard_loader import ShardLoader
from model.transformer import SGPT, SGPTConfig


ROOT = Path(__file__).resolve().parents[1]
IGNORE = -100


@dataclass(frozen=True)
class LearningRateSchedule:
    """Ramp up linearly, then decay to a floor over a fixed number of updates."""

    peak: float
    minimum: float
    warmup_steps: int
    total_steps: int

    def __post_init__(self):
        """Check the rate bounds and leave room for decay after the peak."""
        if not 0 <= self.minimum <= self.peak < math.inf or self.peak == 0:
            raise ValueError("The learning rates must satisfy 0 <= minimum <= peak, with a finite positive peak.")
        if self.warmup_steps < 0 or self.total_steps <= max(1, self.warmup_steps):
            raise ValueError("The schedule needs at least two updates and must end after warmup.")

    def rate_at(self, step):
        """Return the learning rate for the given one-based optimizer update."""
        if step < 1:
            raise ValueError("The first optimizer update is step 1.")
        # With no warmup, start at the peak on the first update.
        peak_step = max(1, self.warmup_steps)
        if step <= peak_step:
            return self.peak * (step / peak_step)
        if step >= self.total_steps:
            return self.minimum
        progress = (step - peak_step) / (self.total_steps - peak_step)
        multiplier = 0.5 * (1 + math.cos(math.pi * progress))
        return self.minimum + (self.peak - self.minimum) * multiplier


@dataclass(frozen=True)
class Progress:
    """Track completed optimizer updates, scored targets, and the data cursor."""

    step: int = 0
    epoch: int = 0
    next_block: int = 0
    scored_targets: int = 0


@dataclass(frozen=True)
class Update:
    """Report loss and data consumed by one group of microbatches."""

    loss: float
    targets: int
    microbatches: int
    next_block: int
    grad_norm: Optional[float] = None


def batch_tensors(batch, length):
    """Extract model inputs and shorten the sequences for CPU smoke tests if requested."""
    inputs, docs, labels = batch.input_ids, batch.doc_ids, batch.labels
    if length < inputs.shape[1]:
        # A short CPU window must not score a target beyond its right edge.
        labels = labels[:, :length].clone()
        labels[:, -1] = IGNORE
        return inputs[:, :length], docs[:, :length], labels
    return inputs, docs, labels


def forward_loss(model, inputs, docs, labels, precision):
    """Move one microbatch to the model's device and compute its loss."""
    device = next(model.parameters()).device
    inputs, docs, labels = (tensor.to(device) for tensor in (inputs, docs, labels))
    # Autocast changes eligible operations while keeping the model's weights in FP32.
    amp = (torch.autocast(device_type=device.type, dtype=torch.bfloat16)
           if precision == "bf16" else nullcontext())
    with amp:
        return model(inputs, docs, labels)[1]


@torch.inference_mode()
def evaluate(model, loader, batch_size, length, *, precision="fp32"):
    """Measure held-out cross-entropy averaged over all scored validation tokens."""
    model.eval()
    loss_sum, total_targets = 0.0, 0
    for batch in loader.batches(batch_size):
        inputs, docs, labels = batch_tensors(batch, length)
        targets = int((labels != IGNORE).sum())
        if targets:
            loss = forward_loss(model, inputs, docs, labels, precision)
            loss_sum += loss.item() * targets
            total_targets += targets
    if not total_targets or not math.isfinite(loss_sum):
        raise RuntimeError("Validation needs scored targets and finite loss.")
    return loss_sum / total_targets


def elapsed_since(started_at):
    """Format this invocation's wall time for training and checkpoint messages."""
    return str(timedelta(seconds=int(monotonic() - started_at)))


def report_validation(model, loader, args, step, started_at):
    """Show when a full pass over the held-out data starts and what it measured."""
    print(f"Running validation at step {step:,} | elapsed {elapsed_since(started_at)}", flush=True)
    loss = evaluate(model, loader, args.batch_size, args.sequence_length, precision=args.precision)
    print(f"Validation at step {step:,} | loss {loss:.8f} | elapsed {elapsed_since(started_at)}", flush=True)
    return loss


@torch.no_grad()
def clip_gradients(parameters, max_norm):
    """Return the global L2 norm and scale gradients only if it exceeds the limit."""
    gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
    if not gradients:
        return 0.0
    # The norm of the per-tensor norms equals the norm of all entries concatenated.
    norms = torch.stack([torch.linalg.vector_norm(gradient) for gradient in gradients])
    total_norm = torch.linalg.vector_norm(norms).item()
    if not math.isfinite(total_norm):
        raise RuntimeError("Nonfinite gradient norm before clipping.")
    if total_norm > max_norm:
        scale = max_norm / total_norm
        for gradient in gradients:
            gradient.mul_(scale)
    return total_norm


def train_step(model, optimizer, batches, length, grad_accum_steps, *,
               learning_rate=None, max_grad_norm=None, precision="fp32"):
    """Consume up to grad_accum_steps batches and take one token-weighted update."""
    optimizer.zero_grad(set_to_none=True)
    loss_sum, total_targets, microbatches = 0.0, 0, 0
    next_block = 0
    for batch in islice(batches, grad_accum_steps):
        microbatches += 1
        next_block = batch.next_block
        inputs, docs, labels = batch_tensors(batch, length)
        targets = int((labels != IGNORE).sum())
        if not targets:
            continue
        loss = forward_loss(model, inputs, docs, labels, precision)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss.")
        # SGPT returns a mean over valid targets. Recover the sum before backward.
        # Keep the original mean-loss path when accumulation is disabled.
        (loss * targets if grad_accum_steps > 1 else loss).backward()
        loss_sum += loss.item() * targets
        total_targets += targets
    if not microbatches:
        return None
    if not total_targets:
        return Update(0.0, 0, microbatches, next_block)
    if grad_accum_steps > 1:
        # Backward added each microbatch's gradients to .grad. Average the sum once.
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(total_targets)
    grad_norm = None
    if max_grad_norm is not None:
        grad_norm = clip_gradients(model.parameters(), max_grad_norm)
    if learning_rate is not None:
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
    optimizer.step()
    return Update(loss_sum / total_targets, total_targets, microbatches, next_block, grad_norm)


def save_checkpoint(path, model, optimizer, identity, progress, *, initialized_from=None):
    """Replace the checkpoint atomically with the latest model and training state."""
    state = {
        "identity": identity,
        "progress": asdict(progress),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "rng": torch.get_rng_state(),
    }
    device = next(model.parameters()).device
    if device.type == "cuda":
        state["cuda_rng"] = torch.cuda.get_rng_state(device)
    if initialized_from is not None:
        state["initialized_from"] = initialized_from
    atomic_torch_save(path, state)


def atomic_torch_save(path, state):
    """Write beside the destination and replace it only after the save succeeds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        staged = Path(file.name)
    try:
        torch.save(state, staged)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def milestone_path(checkpoint, step):
    """Name a milestone snapshot beside its run's rolling checkpoint."""
    return checkpoint.with_name(f"{checkpoint.stem}.step-{step}.weights.pt")


def save_milestone(checkpoint, model, config, progress, validation_loss, started_at, *, initialized_from=None):
    """Keep model weights, config, and eval metadata without the optimizer state."""
    path = milestone_path(checkpoint, progress.step)
    if path.exists():
        print(f"Milestone snapshot already saved at step {progress.step:,} | "
              f"elapsed {elapsed_since(started_at)} | {path}", flush=True)
        return
    state = {
        "model": model.state_dict(),
        "config": asdict(config),
        "progress": asdict(progress),
        "validation_loss": validation_loss,
    }
    if initialized_from is not None:
        state["initialized_from"] = initialized_from
    atomic_torch_save(path, state)
    print(f"Saved milestone snapshot at step {progress.step:,} | elapsed {elapsed_since(started_at)} | {path}",
          flush=True)


def load_checkpoint(path, model, optimizer, identity):
    """Restore training state after checking the dataset and run settings."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    # Older checkpoints may omit settings that were introduced later.
    saved_identity = {"grad_accum_steps": 1, "schedule": None, "max_grad_norm": None,
                      "device": "cpu", "precision": "fp32", **state["identity"]}
    if saved_identity != identity:
        raise ValueError("Checkpoint dataset or training settings differ from this run.")
    device = next(model.parameters()).device
    if device.type == "cuda" and "cuda_rng" not in state:
        raise ValueError("The CUDA checkpoint is missing its GPU random state.")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"], device)
    return Progress(**state["progress"]), state.get("initialized_from")


def initialize_weights(path, model):
    """Copy compatible weights from a prior stage and record its training progress."""
    state = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    parent_config = state["config"] if "config" in state else state["identity"]["config"]
    if parent_config != asdict(model.config):
        raise ValueError("Initialization checkpoint architecture differs from this run.")
    model.load_state_dict(state["model"])
    return {"checkpoint": str(path), "progress": state["progress"]}


def train(args, schedule=None):
    """Train tiny or full SGPT on the selected device and save resumable checkpoints."""
    started_at = monotonic()
    milestone_steps = set(args.milestone_steps)
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    train_data = ShardLoader(args.manifest, "train")
    validation_manifest = args.validation_manifest or args.manifest
    validation = ShardLoader(validation_manifest, "validation")
    same_manifest = train_data.manifest_sha256 == validation.manifest_sha256
    if validation_manifest.resolve() == args.manifest.resolve() and not same_manifest:
        raise ValueError("The shard manifest changed while opening this dataset.")
    if args.sequence_length > min(train_data.block_size, validation.block_size, SGPTConfig().max_seq_len):
        raise ValueError("Sequence length exceeds a packed block size or the model context limit.")
    config = SGPTConfig(max_seq_len=args.sequence_length)
    if args.model == "tiny":
        config = replace(config, num_layers=2, model_dim=32, num_heads=4, mlp_dim=64)
    identity = {
        "manifest_sha256": train_data.manifest_sha256,
        "config": asdict(config),
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "seed": args.seed,
        "learning_rate": args.learning_rate,
        "schedule": asdict(schedule) if schedule is not None else None,
        "max_grad_norm": args.max_grad_norm,
        "device": args.device,
        "precision": args.precision,
    }
    if not same_manifest:
        identity["validation_manifest_sha256"] = validation.manifest_sha256
    model = SGPT(config).to(device=device, dtype=torch.float32)
    initialized_from = None
    if args.init_from is not None:
        initialized_from = initialize_weights(args.init_from, model)
        print(f"Loaded weights from {args.init_from} at step {initialized_from['progress']['step']:,} | "
              "starting this stage with a fresh AdamW optimizer", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    progress = Progress()
    if args.resume:
        progress, initialized_from = load_checkpoint(args.checkpoint, model, optimizer, identity)
        if progress.step > args.steps or not 0 <= progress.next_block <= train_data.block_count:
            raise ValueError("Invalid checkpoint cursor or requested step precedes the checkpoint.")

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"SGPT {args.model}: {parameter_count:,} parameters, {args.sequence_length} positions, "
          f"{device_name}, {args.precision.upper()}", flush=True)
    print(f"Starting at step {progress.step:,}/{args.steps:,} | "
          f"blocks per microbatch {args.batch_size} | up to {args.grad_accum_steps} microbatches per update",
          flush=True)
    val_loss = report_validation(model, validation, args, progress.step, started_at)
    if progress.step in milestone_steps:
        # Complete the snapshot if a previous session stopped after its recovery save.
        save_milestone(args.checkpoint, model, config, progress, val_loss, started_at,
                       initialized_from=initialized_from)
    model.train()
    while progress.step < args.steps:
        epoch, start_block = progress.epoch, progress.next_block
        starting_step = progress.step
        batches = train_data.batches(args.batch_size, seed=args.seed, epoch=epoch,
                                     start_block=start_block)
        while progress.step < args.steps:
            # Skipped batches leave the completed update count and next rate unchanged.
            rate = schedule.rate_at(progress.step + 1) if schedule is not None else args.learning_rate
            update = train_step(model, optimizer, batches, args.sequence_length,
                                args.grad_accum_steps, learning_rate=rate,
                                max_grad_norm=args.max_grad_norm, precision=args.precision)
            if update is None:
                break
            if not update.targets:
                continue
            # Commit the next data position only after the weights have been updated.
            progress = Progress(step=progress.step + 1, epoch=epoch,
                                next_block=update.next_block,
                                scored_targets=progress.scored_targets + update.targets)
            clip_log = ""
            if update.grad_norm is not None:
                clipped = update.grad_norm > args.max_grad_norm
                clip_log = f" | grad norm {update.grad_norm:.8g} | clipped {clipped}"
            print(f"Update {progress.step:,}/{args.steps:,} | elapsed {elapsed_since(started_at)} | "
                  f"{update.microbatches} microbatches | epoch {epoch + 1}, "
                  f"blocks {update.next_block:,}/{train_data.block_count:,} | train loss {update.loss:.8f} | "
                  f"scored tokens {progress.scored_targets:,} | lr {rate:.8g}{clip_log}", flush=True)

            milestone = progress.step in milestone_steps
            finished = progress.step == args.steps
            if progress.step % args.save_every == 0 or milestone or finished:
                save_checkpoint(args.checkpoint, model, optimizer, identity, progress,
                                initialized_from=initialized_from)
                print(f"Saved recovery checkpoint at step {progress.step:,} | "
                      f"elapsed {elapsed_since(started_at)} | {args.checkpoint}", flush=True)
            if milestone or finished:
                val_loss = report_validation(model, validation, args, progress.step, started_at)
                if milestone:
                    save_milestone(args.checkpoint, model, config, progress, val_loss, started_at,
                                   initialized_from=initialized_from)
                model.train()
        if progress.step == args.steps:
            break
        if start_block == 0 and progress.step == starting_step:
            raise RuntimeError("A complete training epoch contained no scored targets.")
        progress = replace(progress, epoch=epoch + 1, next_block=0)

    print(f"Training done | {progress.step:,}/{args.steps:,} optimizer updates | "
          f"elapsed {elapsed_since(started_at)} | final validation loss {val_loss:.8f} | "
          f"checkpoint {args.checkpoint}", flush=True)


def main():
    """Parse training options and guard against overwriting an existing run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Manifest for the prepared training shards.")
    parser.add_argument("--validation-manifest", type=Path,
                        help="Use the held-out split in this manifest instead of the training manifest.")
    parser.add_argument("--checkpoint", type=Path, help="Path to this run's latest checkpoint.")
    parser.add_argument("--steps", type=int, default=3, help="Total optimizer steps, including resumed steps.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--model", choices=("tiny", "full"), default="tiny")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32",
                        help="Use BF16 autocast on CUDA, or use FP32 throughout.")
    parser.add_argument("--save-every", type=int,
                        help="Checkpoint every N optimizer updates and at the end (CPU: 1, CUDA: 50).")
    parser.add_argument("--milestone-steps", type=int, nargs="+", default=(),
                        help="Optimizer updates at which to evaluate and retain model-only snapshots.")
    parser.add_argument("--batch-size", type=int, default=1, help="Blocks per microbatch.")
    parser.add_argument("--grad-accum-steps", type=int, default=1,
                        help="Microbatches per optimizer update. Flush a shorter group at epoch end.")
    parser.add_argument("--max-grad-norm", type=float,
                        help="Clip the global gradient norm to this limit before AdamW (default: off).")
    parser.add_argument("--sequence-length", type=int,
                        help="Positions per block (tiny model: 128, full model: 2048).")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--learning-rate", type=float, default=0.001,
                        help="Constant learning rate or peak rate when scheduling is enabled.")
    parser.add_argument("--schedule-steps", type=int,
                        help="Enable cosine decay and reach the minimum rate at this total update count.")
    parser.add_argument("--warmup-steps", type=int, default=0,
                        help="Scheduled updates used for linear warmup (default: 0).")
    parser.add_argument("--min-learning-rate", type=float,
                        help="Rate at and after the end of decay (default: 10%% of the peak).")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--resume", action="store_true", help="Resume this stage from --checkpoint.")
    start.add_argument("--init-from", type=Path,
                       help="Start a new stage with model weights from this checkpoint and fresh AdamW state.")
    args = parser.parse_args()
    if args.sequence_length is None:
        args.sequence_length = SGPTConfig().max_seq_len if args.model == "full" else 128
    if args.save_every is None:
        args.save_every = 50 if args.device == "cuda" else 1
    if args.checkpoint is None:
        if args.init_from is not None:
            parser.error("Choose a new --checkpoint destination for the continuation stage.")
        args.checkpoint = ROOT / "checkpoints" / f"shard_{args.model}_{args.device}_{args.precision}.pt"
    if min(args.steps, args.batch_size, args.grad_accum_steps, args.save_every) < 1 or args.sequence_length < 2:
        parser.error("Steps, batch size, accumulation, and save interval must be positive. "
                     "Sequence length must be at least two.")
    if any(step < 1 for step in args.milestone_steps):
        parser.error("Milestone steps must be positive optimizer update numbers.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use a GPU machine with a CUDA-enabled PyTorch build.")
    if args.precision == "bf16" and (args.device != "cuda" or not torch.cuda.is_bf16_supported()):
        parser.error("BF16 mixed precision requires a CUDA device with BF16 support.")
    if not 0 < args.learning_rate < math.inf or not 0 <= args.seed < 2**63:
        parser.error("Provide a finite positive learning rate and a seed from 0 through 2**63 - 1.")
    if args.max_grad_norm is not None and not 0 < args.max_grad_norm < math.inf:
        parser.error("Provide a finite positive --max-grad-norm.")
    schedule = None
    if args.schedule_steps is not None:
        minimum = args.min_learning_rate
        if minimum is None:
            minimum = args.learning_rate * 0.1
        try:
            schedule = LearningRateSchedule(args.learning_rate, minimum, args.warmup_steps,
                                            args.schedule_steps)
        except ValueError as error:
            parser.error(str(error))
    elif args.warmup_steps != 0 or args.min_learning_rate is not None:
        parser.error("Warmup and minimum learning rate require --schedule-steps.")
    if args.init_from is not None and not args.init_from.is_file():
        parser.error(f"Initialization checkpoint not found: {args.init_from}")
    if args.resume and not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    if not args.resume and args.checkpoint.exists():
        parser.error("Checkpoint already exists. Use --resume or choose another --checkpoint.")
    if not args.resume and any(milestone_path(args.checkpoint, step).exists() for step in args.milestone_steps):
        parser.error("A milestone snapshot already exists. Choose another --checkpoint.")
    train(args, schedule)


if __name__ == "__main__":
    main()
