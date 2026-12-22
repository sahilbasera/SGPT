"""Generate raw text continuations from an SGPT checkpoint."""

import argparse
import math
from pathlib import Path

import torch
from transformers import AutoTokenizer

from model.transformer import SGPT, SGPTConfig
from tokenizer.download import TOKENIZER_DIR


def load_model(path, device):
    """Load the model and architecture from a recovery checkpoint or milestone snapshot."""
    state = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    config = state["config"] if "config" in state else state["identity"]["config"]
    model = SGPT(SGPTConfig(**config))
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state["progress"]["step"]


@torch.inference_mode()
def generate(model, prompt_ids, eos_id, max_new_tokens, temperature, top_k, rng):
    """Append one token at a time until EOS or the length limit."""
    device = model.token_embedding.weight.device
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    continuation = []
    limit = min(max_new_tokens, model.config.max_seq_len - len(prompt_ids))
    for _ in range(limit):
        logits, _ = model(input_ids, torch.zeros_like(input_ids))
        scores = logits[0, -1].float()
        if temperature == 0:
            token = int(scores.argmax())
        else:
            values, candidates = scores.topk(min(top_k, scores.numel()))
            weights = ((values.double() - values[0]) / temperature).softmax(dim=-1)
            choice = torch.multinomial(weights, 1, generator=rng)
            token = int(candidates[choice].item())
        if token == eos_id:
            break
        continuation.append(token)
        input_ids = torch.cat((input_ids, input_ids.new_tensor([[token]])), dim=1)
    return continuation


def main():
    """Load the local tokenizer and print completions for one or more prompts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", action="append", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.8, help="Use zero for greedy decoding.")
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if min(args.max_new_tokens, args.top_k) < 1 or not 0 <= args.temperature < math.inf:
        parser.error("Provide positive token and top-k limits and a finite nonnegative temperature.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))

    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR), use_fast=True,
                                              local_files_only=True, trust_remote_code=False)
    model, step = load_model(args.checkpoint, torch.device(args.device))
    if len(tokenizer) != model.config.vocab_size:
        parser.error("The checkpoint vocabulary size differs from the local tokenizer.")
    print(f"SGPT checkpoint at update {step:,} | {args.device} | seed {args.seed}", flush=True)
    for prompt in args.prompt:
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False, verbose=False)
        if not 1 <= len(prompt_ids) < model.config.max_seq_len:
            parser.error("Each prompt needs at least one token and room for a completion.")
        rng = torch.Generator(device=args.device).manual_seed(args.seed)
        ids = generate(model, prompt_ids, tokenizer.eos_token_id, args.max_new_tokens,
                       args.temperature, args.top_k, rng)
        completion = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
        print(f"\nPrompt\n{prompt}\n\nCompletion ({len(ids)} tokens)\n{completion}", flush=True)


if __name__ == "__main__":
    main()
