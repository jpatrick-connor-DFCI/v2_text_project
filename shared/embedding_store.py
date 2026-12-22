"""Bounded I/O for the full, original-index embedding store."""
import fcntl
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import zstandard as zstd

from shared.artifacts import atomic_json, identity, read_json


def _mapped(path):
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if array.ndim != 2 or not array.flags.c_contiguous or array.dtype.kind != "f":
        raise ValueError(f"Expected a C-order floating point embedding matrix in {path}")
    if array.offset + array.nbytes != path.stat().st_size:
        raise ValueError(f"Invalid embedding payload length in {path}")
    return array


def mapped_embeddings(source, cache_dir):
    """Require a private cache under the project's data output, never the legacy store."""
    root = Path(cache_dir) / "embedding_cache"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    dest = root / "vectors.npy"
    meta = root / "vectors.json"
    with (root / "write.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        before = identity(source)
        if dest.exists() and read_json(meta) == {"source": before, "array": identity(dest)}:
            return _mapped(dest)
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as out:
            tmp = Path(out.name)
            try:
                with open(source, "rb") as inp, zstd.ZstdDecompressor().stream_reader(inp) as reader:
                    shutil.copyfileobj(reader, out, length=8 << 20)
                out.close()
                _mapped(tmp)
                if identity(source) != before:
                    raise RuntimeError("Embedding source changed during decompression")
                os.replace(tmp, dest)
                atomic_json(meta, {"source": before, "array": identity(dest)})
                return _mapped(dest)
            finally:
                tmp.unlink(missing_ok=True)
