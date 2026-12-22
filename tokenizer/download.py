"""Fetch and verify the pinned tokenizer assets. Run as python -m tokenizer.download."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


TOKENIZER_DIR = Path(__file__).resolve().parent / "smollm2"


def matches_manifest(content, item):
    """Check a tokenizer file against the pinned length and SHA-256 checksum."""
    return len(content) == item["bytes"] and hashlib.sha256(content).hexdigest() == item["sha256"]


def main():
    """Download missing assets and verify each file before saving it."""
    manifest = json.loads((TOKENIZER_DIR / "download_manifest.json").read_text(encoding="utf-8-sig"))
    for item in manifest["files"]:
        path = TOKENIZER_DIR / item["file"]
        if path.is_file() and matches_manifest(path.read_bytes(), item):
            continue
        with urlopen(item["url"], timeout=60) as response:
            content = response.read(item["bytes"] + 1)
        if not matches_manifest(content, item):
            raise ValueError(f"Tokenizer download does not match its manifest: {path.name}")
        with NamedTemporaryFile(dir=TOKENIZER_DIR, delete=False) as temporary:
            staged = Path(temporary.name)
        try:
            staged.write_bytes(content)
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)
    print(f"Verified {len(manifest['files'])} tokenizer files in {TOKENIZER_DIR}")


if __name__ == "__main__":
    main()
