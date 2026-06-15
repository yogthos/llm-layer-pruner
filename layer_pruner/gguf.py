"""Read GGUF metadata without loading model weights."""
import struct
from pathlib import Path
from typing import Any


# GGUF value types
_GGUF_TYPES: dict[int, tuple[str, int]] = {
    0:  ("u8", 1),    1:  ("i8", 1),     2:  ("u16", 2),
    3:  ("i16", 2),    4:  ("u32", 4),    5:  ("i32", 4),
    6:  ("f32", 4),    7:  ("bool", 1),   8:  ("string", 0),
    9:  ("array", 0),  10: ("u64", 8),    11: ("i64", 8),
    12: ("f64", 8),
}


def _read_string(f) -> str:
    length = struct.unpack("<Q", f.read(8))[0]
    return f.read(length).decode("utf-8")


def _read_value(f, val_type: int) -> Any:
    if val_type == 0:
        return struct.unpack("<B", f.read(1))[0]
    elif val_type == 1:
        return struct.unpack("<b", f.read(1))[0]
    elif val_type == 2:
        return struct.unpack("<H", f.read(2))[0]
    elif val_type == 3:
        return struct.unpack("<h", f.read(2))[0]
    elif val_type == 4:
        return struct.unpack("<I", f.read(4))[0]
    elif val_type == 5:
        return struct.unpack("<i", f.read(4))[0]
    elif val_type == 6:
        return struct.unpack("<f", f.read(4))[0]
    elif val_type == 7:
        return struct.unpack("<?", f.read(1))[0]
    elif val_type == 8:
        return _read_string(f)
    elif val_type == 10:
        return struct.unpack("<Q", f.read(8))[0]
    elif val_type == 11:
        return struct.unpack("<q", f.read(8))[0]
    elif val_type == 12:
        return struct.unpack("<d", f.read(8))[0]
    elif val_type == 9:
        array_type = struct.unpack("<I", f.read(4))[0]
        array_len = struct.unpack("<Q", f.read(8))[0]
        result = []
        for _ in range(array_len):
            result.append(_read_value(f, array_type))
        return result
    else:
        raise ValueError(f"Unknown GGUF value type: {val_type}")


def read_metadata(path: str | Path) -> dict[str, Any]:
    """Read all KV metadata from a GGUF file header."""
    path = Path(path)
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        version = struct.unpack("<I", f.read(4))[0]
        n_tensors = struct.unpack("<Q", f.read(8))[0]
        n_kv = struct.unpack("<Q", f.read(8))[0]

        metadata = {
            "_version": version,
            "_n_tensors": n_tensors,
        }

        for _ in range(n_kv):
            key = _read_string(f)
            val_type = struct.unpack("<I", f.read(4))[0]
            metadata[key] = _read_value(f, val_type)

        # Normalize: find the architecture prefix
        arch = metadata.get("general.architecture", "")
        metadata["_architecture"] = arch

        # Extract block_count regardless of prefix
        for k, v in metadata.items():
            if k.endswith(".block_count"):
                metadata["_block_count"] = v
                break

        return metadata


def get_model_info(path: str | Path) -> dict[str, Any]:
    """Return a summary dict with architecture, layer count, and model name."""
    md = read_metadata(path)
    return {
        "path": str(path),
        "name": md.get("general.name", "unknown"),
        "architecture": md.get("_architecture", "unknown"),
        "block_count": md.get("_block_count", 0),
        "n_tensors": md.get("_n_tensors", 0),
    }
