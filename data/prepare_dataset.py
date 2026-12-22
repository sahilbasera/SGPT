"""Prepare verified SGPT shards from saved JSONL or streamed FineWeb-Edu."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
import hashlib
from heapq import merge
from itertools import islice, zip_longest
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
from transformers import AutoTokenizer

from data.packing import BLOCK_SIZE, IGNORE, next_token_labels
from tokenizer.download import TOKENIZER_DIR


SHARDS_DIR = Path(__file__).resolve().parent / "shards"
DATASET = "HuggingFaceFW/fineweb-edu"
CONFIG = "sample-10BT"
FINEWEB_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
STREAM_BATCH_ROWS = 256
DEFAULT_TRAIN_TOKENS = 100_000_000
SAMPLING_RULE = "seeded file and per-file row group shuffle, interleaved row groups"
SPLIT_RULE = "SHA-256 of exact UTF-8 text, integer modulo 100"


def file_sha256(path):
    """Hash a file in chunks so verification uses bounded memory."""
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def document_split(fingerprint, validation_percent):
    """Reuse an exact-text fingerprint for both deduplication and split assignment."""
    bucket = int.from_bytes(fingerprint, "big") % 100
    return "validation" if bucket < validation_percent else "train"


def verify_shard(path, inputs, owners, eos, vocab_size):
    """Read the written file back and check its arrays and every scored position."""
    with np.load(path, allow_pickle=False) as shard:
        tokens, docs, labels = (shard[key] for key in ("input_ids", "doc_ids", "labels"))
    for array in (tokens, docs, labels):
        if array.shape != inputs.shape or array.dtype != np.int32:
            raise ValueError(f"Wrong shape or dtype in {path.name}")
    np.testing.assert_array_equal(tokens, inputs)
    np.testing.assert_array_equal(docs, owners)
    if (tokens < 0).any() or (tokens >= vocab_size).any():
        raise ValueError(f"Invalid token ID in {path.name}")

    real = docs >= 0
    token_count = int(real.sum())
    if not real.ravel()[:token_count].all() or (docs[~real] != -1).any() or (tokens[~real] != eos).any():
        raise ValueError(f"Invalid padding in {path.name}")
    rows, cols = np.nonzero(labels != IGNORE)
    # Count valid edges independently, then verify that every stored label uses one.
    same_doc = docs[:, 1:] == docs[:, :-1]
    expected_count = int(np.count_nonzero(real[:, 1:] & same_doc))
    if len(rows) != expected_count or (cols == BLOCK_SIZE - 1).any():
        raise ValueError(f"Incorrect target count or a target crosses a block in {path.name}")
    if not (real[rows, cols] & (docs[rows, cols] == docs[rows, cols + 1])).all():
        raise ValueError(f"A scored target crosses a document boundary or padding in {path.name}")
    np.testing.assert_array_equal(labels[rows, cols], tokens[rows, cols + 1])
    return {"blocks": len(tokens), "tokens_with_eos": token_count,
            "pad_positions": tokens.size - token_count, "scored_targets": expected_count}


class ShardWriter:
    """Buffer one shard for a split, carrying document continuations across files."""

    def __init__(self, folder, split, blocks_per_shard, eos, vocab_size):
        """Allocate storage for one shard's token IDs and document IDs."""
        self.folder = folder
        self.split = split
        self.eos = eos
        self.vocab_size = vocab_size
        self.tokens = np.empty(blocks_per_shard * BLOCK_SIZE, dtype=np.int32)
        self.owners = np.empty_like(self.tokens)
        self.used = 0
        self.documents = 0
        self.tokens_written = 0
        self.shards = []

    def add_document(self, owner, ids):
        """Append a document and its end token, writing each full shard as it fills."""
        ids.append(self.eos)
        self.documents += 1
        self.tokens_written += len(ids)
        offset = 0
        while offset < len(ids):
            take = min(len(ids) - offset, len(self.tokens) - self.used)
            end = self.used + take
            self.tokens[self.used:end] = ids[offset:offset + take]
            self.owners[self.used:end] = owner
            self.used = end
            offset += take
            if self.used == len(self.tokens):
                self.flush()

    def flush(self):
        """Write buffered blocks, padding the final partial block when necessary."""
        if not self.used:
            return
        end = self.used + (-self.used % BLOCK_SIZE)
        self.tokens[self.used:end] = self.eos
        self.owners[self.used:end] = -1
        inputs = self.tokens[:end].reshape(-1, BLOCK_SIZE)
        owners = self.owners[:end].reshape(inputs.shape)
        path = self.folder / f"{self.split}-{len(self.shards):05d}.npz"
        np.savez_compressed(path, input_ids=inputs, doc_ids=owners,
                            labels=next_token_labels(inputs, owners))
        stats = verify_shard(path, inputs, owners, self.eos, self.vocab_size)
        self.shards.append({"file": path.name, "sha256": file_sha256(path), **stats})
        self.used = 0

    def finish(self):
        """Flush the remaining blocks and reconcile the written token counts."""
        self.flush()
        counts = {key: sum(shard[key] for shard in self.shards)
                  for key in ("blocks", "tokens_with_eos", "pad_positions", "scored_targets")}
        if not counts["scored_targets"] or counts["tokens_with_eos"] != self.tokens_written:
            raise ValueError(f"Invalid or empty {self.split} split. Check the sample and validation percentage.")
        return {"documents": self.documents, **counts, "shards": self.shards}


def saved_documents(sample_dir, source):
    """Yield local JSONL text and verify the complete file against its source manifest."""
    source_hash = hashlib.sha256()
    source_bytes = documents = 0
    with (sample_dir / "documents.jsonl").open("rb") as rows:
        for line in rows:
            source_hash.update(line)
            source_bytes += len(line)
            documents += 1
            yield json.loads(line)["text"]
    if (source_hash.hexdigest(), source_bytes, documents) != (source["sha256"], source["bytes"], source["documents"]):
        raise ValueError("Input JSONL differs from its source manifest.")


def read_text_group(reader, index):
    """Read the text column of one Parquet row group in source order."""
    return reader.read_row_group(index, columns=["text"], use_threads=False).column(0).to_pylist()


def fineweb_documents(filesystem, paths, seed, *, workers=1):
    """Interleave shuffled Parquet row groups across source files and read only text."""
    from pyarrow.parquet import ParquetFile

    rng = random.Random(seed)
    paths = sorted(paths)
    rng.shuffle(paths)
    with ExitStack() as stack:
        readers, row_groups = [], []
        for path in paths:
            stream = stack.enter_context(filesystem.open(path, "rb", cache_type="none"))
            reader = ParquetFile(stream, pre_buffer=True)
            stack.callback(reader.close)
            readers.append(reader)
            indices = list(range(reader.num_row_groups))
            rng.shuffle(indices)
            row_groups.append(indices)

        executor = stack.enter_context(ThreadPoolExecutor(max_workers=workers)) if workers > 1 else None
        for round_indices in zip_longest(*row_groups):
            active = [(reader, index) for reader, index in zip(readers, round_indices) if index is not None]
            active_readers, indices = zip(*active)
            # Consume parallel reads in the same seeded order as sequential reads.
            load = executor.map if executor is not None else map
            for texts in load(read_text_group, active_readers, indices):
                yield from texts


def encode_rows(tokenizer, documents, start=0):
    """Tokenize bounded text batches while preserving source row indices."""
    documents = iter(documents)
    while True:
        rows = list(islice(documents, STREAM_BATCH_ROWS))
        if not rows:
            return
        valid = [isinstance(text, str) and bool(text.strip()) for text in rows]
        texts = [text for text, keep in zip(rows, valid) if keep]
        encodings = tokenizer(texts, add_special_tokens=False, truncation=False, verbose=False,
                              return_attention_mask=False)["input_ids"] if texts else ()
        encodings = iter(encodings)
        for owner, (text, keep) in enumerate(zip(rows, valid), start):
            yield owner, text, next(encodings) if keep else None
        start += len(rows)


def packed_documents(manifest_path, shards):
    """Recover the token sequence of each baseline document across shard boundaries."""
    owner = -1
    pieces = []
    for entry in shards:
        path = manifest_path.parent / entry["file"]
        if path.parent != manifest_path.parent or file_sha256(path) != entry["sha256"]:
            raise ValueError(f"Baseline shard does not match its manifest: {entry['file']}")
        with np.load(path, allow_pickle=False) as shard:
            tokens = shard["input_ids"].ravel()
            ids = shard["doc_ids"].ravel()
        ends = np.flatnonzero(ids[1:] != ids[:-1]) + 1
        for start, end in zip(np.r_[0, ends], np.r_[ends, len(ids)]):
            current = int(ids[start])
            if current < 0:
                break
            if current != owner:
                if current < owner:
                    raise ValueError("Baseline document order is inconsistent.")
                if pieces:
                    yield owner, np.concatenate(pieces)
                owner, pieces = current, []
            pieces.append(tokens[start:end])
    if pieces:
        yield owner, np.concatenate(pieces)


def replay_baseline(documents, baseline_path, baseline, tokenizer):
    """Verify the original stream prefix against its saved tokens and collect text hashes."""
    prefix = baseline["source"]["sampled_documents"]
    expected = merge(*(packed_documents(baseline_path, stats["shards"])
                       for stats in baseline["splits"].values()), key=lambda item: item[0])
    saved = next(expected, None)
    seen = set()
    rejected = 0
    consumed = 0
    reserved = set(tokenizer.all_special_ids)
    for owner, text, ids in encode_rows(tokenizer, islice(documents, prefix)):
        consumed = owner + 1
        valid = bool(ids) and not reserved.intersection(ids)
        if valid != (saved is not None and saved[0] == owner):
            raise ValueError(f"Baseline replay differs at source row {owner:,}.")
        if valid:
            if saved[1][-1] != tokenizer.eos_token_id or not np.array_equal(saved[1][:-1], ids):
                raise ValueError(f"Baseline replay token mismatch at source row {owner:,}.")
            seen.add(hashlib.sha256(text.encode("utf-8")).digest())
            saved = next(expected, None)
        else:
            rejected += 1
    document_count = sum(stats["documents"] for stats in baseline["splits"].values())
    if consumed != prefix or saved is not None or consumed - rejected != document_count:
        raise ValueError("Could not reproduce the complete baseline stream prefix.")
    print(f"Verified and skipped {consumed:,} baseline source rows ({document_count:,} packed documents)", flush=True)
    return seen


def prepare(sample_dir, output_dir, blocks_per_shard, validation_percent):
    """Pack the existing local sample using its checked source manifest."""
    source = json.loads((sample_dir / "manifest.json").read_text(encoding="utf-8"))
    return prepare_shards(saved_documents(sample_dir, source), source, output_dir,
                          blocks_per_shard, validation_percent)


def prepare_fineweb(output_dir, blocks_per_shard, validation_percent, train_tokens, seed, *, baseline_path=None):
    """Pack a reproducible token-budgeted sample of the pinned FineWeb-Edu revision."""
    from huggingface_hub import HfFileSystem

    filesystem = HfFileSystem(token=False)
    repo_path = f"datasets/{DATASET}@{FINEWEB_REVISION}"
    paths = sorted(path for path in filesystem.ls(f"{repo_path}/sample/10BT", detail=False)
                   if path.endswith(".parquet"))
    if len(paths) < 2:
        raise ValueError("Expected multiple Parquet files in FineWeb-Edu sample-10BT.")
    source = {
        "dataset": DATASET, "config": CONFIG, "split": "train", "revision": FINEWEB_REVISION,
        "source_url": f"https://huggingface.co/datasets/{DATASET}/tree/{FINEWEB_REVISION}/sample/10BT",
        "license": "odc-by", "files": [path.split("/sample/10BT/", 1)[1] for path in paths],
        "sampling": {"algorithm": SAMPLING_RULE,
                     "seed": seed, "train_tokens_with_eos_target": train_tokens},
    }
    baseline = None
    if baseline_path is not None:
        raw_baseline = baseline_path.read_bytes()
        baseline = json.loads(raw_baseline)
        original = baseline["source"]
        if (any(original.get(key) != source[key] for key in ("dataset", "config", "split", "revision", "files"))
                or any(original["sampling"].get(key) != source["sampling"][key] for key in ("algorithm", "seed"))
                or baseline["split_rule"] != {"algorithm": SPLIT_RULE, "validation_percent": validation_percent}
                or baseline["block_size"] != BLOCK_SIZE or set(baseline["splits"]) != {"train", "validation"}):
            raise ValueError("The baseline must use the same pinned sample, seed, packing and split rule.")
        source["continuation"] = {"baseline_manifest_sha256": hashlib.sha256(raw_baseline).hexdigest(),
                                  "skipped_source_prefix_rows": original["sampled_documents"],
                                  "baseline_train_tokens_with_eos": baseline["splits"]["train"]["tokens_with_eos"]}
    with closing(fineweb_documents(filesystem, paths, seed, workers=8 if baseline else 1)) as documents:
        return prepare_shards(documents, source, output_dir, blocks_per_shard,
                              validation_percent, train_tokens=train_tokens,
                              baseline_path=baseline_path, baseline=baseline)


def prepare_shards(documents, source, output_dir, blocks_per_shard, validation_percent, *, train_tokens=None,
                   baseline_path=None, baseline=None):
    """Tokenize and pack documents, stopping after a whole document reaches the budget."""
    tokenizer_manifest = json.loads((TOKENIZER_DIR / "download_manifest.json").read_text(encoding="utf-8-sig"))
    for item in tokenizer_manifest["files"]:
        path = TOKENIZER_DIR / item["file"]
        if not path.is_file() or file_sha256(path) != item["sha256"]:
            raise ValueError(f"Missing or invalid tokenizer file: {path.name}. Run python -m tokenizer.download.")
    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR), local_files_only=True,
                                              trust_remote_code=False, use_fast=True)
    eos, vocab_size = tokenizer.eos_token_id, len(tokenizer)
    if eos is None or not 0 <= eos < vocab_size:
        raise ValueError("Tokenizer requires a valid EOS token.")
    reserved = set(tokenizer.all_special_ids)
    tokenizer_info = {"repository": tokenizer_manifest["repository"], "revision": tokenizer_manifest["revision"],
                      "vocab_size": vocab_size, "eos_token_id": eos}

    start_row = 0
    seen = set()
    documents = iter(documents)
    if baseline is not None:
        if tokenizer_info != baseline["tokenizer"]:
            raise ValueError("The tokenizer does not match the baseline.")
        start_row = baseline["source"]["sampled_documents"]
        print(f"Replaying {start_row:,} source rows to verify the baseline and index its documents", flush=True)
        seen = replay_baseline(documents, baseline_path, baseline, tokenizer)
    encoded_rows = encode_rows(tokenizer, documents, start_row)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    # Publish the dataset only after all shards and the manifest pass the checks.
    with TemporaryDirectory(prefix=".prepare-", dir=output_dir.parent) as temp:
        staging = Path(temp) / "dataset"
        staging.mkdir()
        splits = ("train",) if baseline is not None else ("train", "validation")
        writers = {split: ShardWriter(staging, split, blocks_per_shard, eos, vocab_size) for split in splits}
        skipped = {"empty_or_invalid_document": 0, "empty_encoding_or_reserved_token": 0}
        if baseline is not None:
            skipped.update(held_out_document=0, exact_duplicate_document=0)
        train_writer = writers["train"]
        progress_interval = 25_000_000 if baseline is not None else 5_000_000
        next_report = progress_interval
        for owner, text, ids in encoded_rows:
            problem = None
            if ids is None:
                problem = "empty_or_invalid_document"
            elif not ids or reserved.intersection(ids):
                problem = "empty_encoding_or_reserved_token"
            if problem:
                if train_tokens is None:
                    raise ValueError(f"{problem.replace('_', ' ')} at input row {owner + 1}")
                skipped[problem] += 1
                continue

            fingerprint = hashlib.sha256(text.encode("utf-8")).digest()
            split = document_split(fingerprint, validation_percent)
            if baseline is not None:
                if fingerprint in seen:
                    skipped["exact_duplicate_document"] += 1
                    continue
                if split == "validation":
                    skipped["held_out_document"] += 1
                    continue
                seen.add(fingerprint)
            writers[split].add_document(owner, ids)
            if train_tokens is not None and train_writer.tokens_written >= train_tokens:
                break
            if train_tokens is not None and train_writer.tokens_written >= next_report:
                print(f"Packed {train_writer.tokens_written:,}/{train_tokens:,} training tokens", flush=True)
                next_report = (train_writer.tokens_written // progress_interval + 1) * progress_interval

        if train_tokens is not None:
            if train_writer.tokens_written < train_tokens:
                raise ValueError(f"Stream exhausted at {train_writer.tokens_written:,}/{train_tokens:,} training tokens.")
            source["sampled_documents"] = owner + 1
            source["skipped_documents"] = skipped
        manifest = {
            "format_version": 1,
            "source": source,
            "tokenizer": tokenizer_info,
            "split_rule": {"algorithm": SPLIT_RULE, "validation_percent": validation_percent},
            "block_size": BLOCK_SIZE,
            "blocks_per_shard": blocks_per_shard,
            "ignored_label": IGNORE,
            "padding_doc_id": -1,
            "splits": {split: writer.finish() for split, writer in writers.items()},
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if output_dir.exists():
            raise FileExistsError(f"Output directory already exists: {output_dir}")
        staging.rename(output_dir)
    return manifest


def main():
    """Configure sharding and print totals for the written splits."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--sample-dir", type=Path,
                        help="Local directory containing documents.jsonl and its source manifest.")
    source.add_argument("--stream", action="store_true", help="Read the pinned FineWeb-Edu Parquet files.")
    parser.add_argument("--train-tokens", type=int, help="Streaming training target including EOS (default 100M).")
    parser.add_argument("--continue-from", type=Path,
                        help="With --stream, verify and exclude the corpus prefix in a baseline manifest.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for streaming file and row group order.")
    parser.add_argument("--output-dir", type=Path,
                        help="New directory for shards and their manifest.")
    parser.add_argument("--blocks-per-shard", type=int, help="Defaults to 512 for streaming and 4 for JSONL.")
    parser.add_argument("--validation-percent", type=int,
                        help="Document holdout percentage, default 1%% for streaming and 10%% for JSONL.")
    args = parser.parse_args()
    if args.train_tokens is not None and (not args.stream or args.train_tokens < 1):
        parser.error("--train-tokens requires --stream and a positive token count.")
    if args.continue_from is not None and (not args.stream or not args.continue_from.is_file()):
        parser.error("--continue-from requires --stream and an existing baseline manifest.")
    train_tokens = args.train_tokens or DEFAULT_TRAIN_TOKENS
    name = f"fineweb_edu_{train_tokens}_tokens" if args.stream else "local_sample"
    output_dir = args.output_dir or SHARDS_DIR / name
    blocks_per_shard = args.blocks_per_shard
    if blocks_per_shard is None:
        blocks_per_shard = 512 if args.stream else 4
    validation_percent = args.validation_percent
    if validation_percent is None:
        validation_percent = 1 if args.stream else 10
    if blocks_per_shard < 1 or not 1 <= validation_percent <= 99:
        parser.error("Provide a positive shard size and a validation percentage from 1 to 99.")
    if output_dir.exists():
        parser.error(f"Output directory already exists: {output_dir}")
    if args.stream:
        manifest = prepare_fineweb(output_dir, blocks_per_shard, validation_percent, train_tokens, args.seed,
                                  baseline_path=args.continue_from)
    else:
        manifest = prepare(args.sample_dir, output_dir, blocks_per_shard, validation_percent)
    print(output_dir)
    for split, stats in manifest["splits"].items():
        print(f"{split}: {stats['documents']} documents, {stats['blocks']} blocks, "
              f"{stats['tokens_with_eos']} non-padding tokens, {len(stats['shards'])} shards")


if __name__ == "__main__":
    main()
