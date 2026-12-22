"""Read SGPT's packed NPZ shards as reproducible, model-ready CPU batches."""

from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import Tensor


ARRAY_NAMES = ("input_ids", "doc_ids", "labels")


@dataclass(frozen=True)
class Shard:
    """Record the path, block count, and checksum for one shard file."""

    path: Path
    blocks: int
    sha256: str


@dataclass(frozen=True)
class Batch:
    """Carry the three model input tensors and the next block position."""

    input_ids: Tensor
    doc_ids: Tensor
    labels: Tensor
    next_block: int  # Position to pass as start_block after consuming this batch.


class ShardLoader:
    """Iterate through one split using memory for one shard and one batch."""

    def __init__(self, manifest_path, split):
        """Validate and index the chosen split without opening the shard files."""
        if split not in ("train", "validation"):
            raise ValueError("Split must be train or validation.")
        manifest_path = Path(manifest_path)
        raw_manifest = manifest_path.read_bytes()
        manifest = json.loads(raw_manifest)
        if manifest["format_version"] != 1:
            raise ValueError("Unsupported shard format version.")
        if manifest["ignored_label"] != -100 or manifest["padding_doc_id"] != -1:
            raise ValueError("Shard masking conventions do not match SGPT.")
        self.manifest_sha256 = hashlib.sha256(raw_manifest).hexdigest()
        self.block_size = manifest["block_size"]
        self.split = split
        split_info = manifest["splits"][split]
        shards = []
        for entry in split_info["shards"]:
            name = Path(entry["file"])
            if name.name != entry["file"] or name.suffix != ".npz":
                raise ValueError("Shard names must point to NPZ files beside the manifest.")
            if type(entry["blocks"]) is not int or entry["blocks"] < 1:
                raise ValueError(f"Invalid block count for {name.name}.")
            shards.append(Shard(manifest_path.parent / name, entry["blocks"], entry["sha256"]))
        self.shards = tuple(shards)
        self.block_count = sum(shard.blocks for shard in self.shards)
        if (type(self.block_size) is not int or self.block_size < 1 or not self.shards
                or self.block_count != split_info["blocks"]
                or len({shard.path for shard in self.shards}) != len(self.shards)):
            raise ValueError(f"Invalid shard listing or block counts for {split}.")

    def _read_shard(self, shard):
        """Check the file hash, then load and validate the three packed arrays."""
        payload = shard.path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != shard.sha256:
            raise ValueError(f"Shard checksum mismatch: {shard.path.name}")
        with np.load(BytesIO(payload), allow_pickle=False) as archive:
            arrays = tuple(archive[key] for key in ARRAY_NAMES)
        shape = (shard.blocks, self.block_size)
        if any(array.shape != shape or array.dtype != np.int32 for array in arrays):
            raise ValueError(f"Unexpected array shape or dtype in {shard.path.name}.")
        return arrays

    def batches(self, batch_size, *, seed=0, epoch=0, start_block=0):
        """Yield one epoch from a block offset; validation always uses manifest order."""
        if batch_size < 1 or epoch < 0 or not 0 <= start_block <= self.block_count:
            raise ValueError("Invalid batch size, epoch, or starting block.")
        if start_block == self.block_count:
            return

        shuffle = self.split == "train"
        rng = random.Random(seed + epoch)
        shards = list(self.shards)
        if shuffle:
            rng.shuffle(shards)

        capacity = min(batch_size, self.block_count - start_block)
        # Keep any unfinished batch in these buffers when moving to the next shard.
        buffers = tuple(np.empty((capacity, self.block_size), dtype=np.int32) for _ in ARRAY_NAMES)
        filled, consumed, skip = 0, start_block, start_block
        for shard in shards:
            indices = list(range(shard.blocks))
            if shuffle:
                # Advance the RNG even for skipped shards to reproduce the epoch on resume.
                rng.shuffle(indices)
            if skip >= shard.blocks:
                skip -= shard.blocks
                continue

            offset, skip = skip, 0
            arrays = self._read_shard(shard)
            while offset < shard.blocks:
                take = min(capacity - filled, shard.blocks - offset)
                selection = indices[offset:offset + take]
                for buffer, array in zip(buffers, arrays):
                    buffer[filled:filled + take] = array[selection]
                filled += take
                offset += take
                consumed += take
                if filled == capacity or consumed == self.block_count:
                    # The int64 conversion gives each batch its own storage.
                    tensors = [torch.from_numpy(buffer[:filled]).long() for buffer in buffers]
                    yield Batch(*tensors, next_block=consumed)
                    filled = 0
            del arrays  # Release this shard before opening the next one.
