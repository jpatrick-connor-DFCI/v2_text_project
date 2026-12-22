"""Columnar copies of generated feature CSVs, with a fallback for legacy files."""
import os
from pathlib import Path
import tempfile

import polars as pl

from shared.artifacts import atomic_json, identity, read_json


def _paths(path):
    base = str(path).removesuffix(".csv.gz")
    return Path(base + ".parquet"), Path(base + ".parquet.json")


def write_features(frame, path):
    """Keep CSV as the contract. Parse it once to preserve CSV type inference."""
    dest, marker = _paths(path)
    with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
        csv = Path(folder) / Path(path).name
        columnar = Path(folder) / dest.name
        frame.write_csv(csv, compression="gzip")
        pl.scan_csv(csv).sink_parquet(columnar, maintain_order=True)
        os.replace(csv, path)
        os.replace(columnar, dest)
        atomic_json(marker, {"csv": identity(path), "parquet": identity(dest)})


def read_features(path, columns=None):
    dest, marker = _paths(path)
    if dest.is_file() and read_json(marker) == {"csv": identity(path), "parquet": identity(dest)}:
        return pl.read_parquet(dest, columns=columns)
    return pl.read_csv(path, columns=columns)
