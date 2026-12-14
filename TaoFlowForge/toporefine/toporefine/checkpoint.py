"""Validate released checkpoint structure and SHA256 without loading a model."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct

FORMAT = "toporefine-inference-v1"
MODULES = ("ae.encoder", "ae.vertex_decoder", "prefix_decoder")


def checkpoint_config(directory):
    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text())
    if config.get("format") != FORMAT:
        raise ValueError("Expected a TopoRefine inference checkpoint manifest.")
    name = config.get("weights", "")
    if not name or Path(name).name != name or "\\" in name or name in (".", ".."):
        raise ValueError("Weight filename must be a basename within the checkpoint directory.")
    if not re.fullmatch(r"[0-9a-f]{64}", config.get("sha256", "")):
        raise ValueError("Checkpoint manifest requires a lowercase SHA256 digest.")
    return config


def verify_checkpoint(directory, checksum=True):
    directory = Path(directory)
    config = checkpoint_config(directory)
    weights = directory / config["weights"]
    file_size = weights.stat().st_size
    if config.get("size_bytes", file_size) != file_size:
        raise ValueError("Checkpoint file size does not match config.json.")
    with weights.open("rb") as stream:
        lead = stream.read(8)
        if len(lead) != 8:
            raise ValueError("Truncated safetensors header.")
        header_size = struct.unpack("<Q", lead)[0]
        if not 2 <= header_size <= min(8 * 1024 * 1024, file_size - 8):
            raise ValueError("Invalid safetensors header length.")
        header = json.loads(stream.read(header_size))
        metadata = header.pop("__metadata__", {})
        if "format" in metadata and metadata["format"] != FORMAT:
            raise ValueError("Weight metadata does not match the inference checkpoint format.")
        if len(header) != config.get("tensor_count", len(header)):
            raise ValueError("Checkpoint tensor count differs from the manifest.")
        module_bytes = {name: 0 for name in MODULES}
        intervals = []
        for name, tensor in header.items():
            module = next((prefix for prefix in MODULES if name.startswith(prefix + ".")), None)
            if module is None:
                raise ValueError(f"Unexpected checkpoint tensor: {name}")
            if tensor.get("dtype") != "F32":
                raise ValueError("This release expects the original FP32 model tensors.")
            shape = tensor.get("shape", [])
            if any(not isinstance(n, int) or n < 0 for n in shape):
                raise ValueError(f"Invalid shape for {name}.")
            bounds = tensor.get("data_offsets", [])
            if len(bounds) != 2 or any(not isinstance(n, int) for n in bounds):
                raise ValueError(f"Invalid storage bounds for {name}.")
            start, end = bounds
            if start < 0 or end < start or end - start != math.prod(shape) * 4:
                raise ValueError(f"Invalid storage size for {name}.")
            module_bytes[module] += end - start
            intervals.append((start, end))
        if not all(module_bytes.values()):
            raise ValueError("Checkpoint must include encoder, coordinate decoder and count decoder.")
        offset = 0
        for start, end in sorted(intervals):
            if start != offset:
                raise ValueError("Checkpoint tensors overlap or leave a storage gap.")
            offset = end
        if offset != file_size - header_size - 8:
            raise ValueError("Checkpoint data length differs from its tensor headers.")
        actual_digest = None
        if checksum:
            stream.seek(0)
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
            actual_digest = digest.hexdigest()
            if actual_digest != config["sha256"]:
                raise ValueError("Checkpoint SHA256 mismatch.")
    return {
        "status": "verified" if checksum else "structure_checked",
        "size_bytes": file_size,
        "tensor_count": len(header),
        "module_bytes": module_bytes,
        "checksum_verified": bool(checksum),
        "sha256": actual_digest,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--skip-checksum", action="store_true", help="Check structure only; do not verify weight bytes.")
    args = parser.parse_args(argv)
    try:
        result = verify_checkpoint(args.checkpoint_dir, not args.skip_checksum)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
