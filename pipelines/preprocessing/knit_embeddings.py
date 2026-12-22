"""Knit batchwise note embeddings and metadata into full analysis-ready files."""

from __future__ import annotations

import io
import os
import re
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
import zstandard as zstd
from tqdm.auto import tqdm

from config import DATA_PATH as _DATA_PATH_STR, COHORT_PATH

# Paths and constants
# This step typically runs back on the main cluster after batch embeddings have
# been copied from the GCP embedding workspace into `EMBEDS_PATH`.
DATA_PATH = Path(_DATA_PATH_STR)
BATCHED_DATA_PATH = Path(os.environ.get("BATCHED_DATA_PATH", str(DATA_PATH / "batched_datasets")))
META_PATH = Path(os.environ.get("META_PATH", str(BATCHED_DATA_PATH / "batched_tokens" / "metadata")))
EMBEDS_PATH = Path(os.environ.get("EMBEDS_PATH", str(BATCHED_DATA_PATH / "embeddings")))
PROC_PATH = Path(os.environ.get("PROC_PATH", str(BATCHED_DATA_PATH / "processed_datasets")))
COHORT_FILE = Path(
    os.environ.get(
        "COHORT_FILE",
        str(Path(COHORT_PATH) / "cohort_df.parquet"),
    )
)

METADATA_FILE_RE = re.compile(r"clinical_notes_tokenized_batch_(\d+)_metadata\.parquet$")
EMBED_FILE_RE = re.compile(r"clinical_notes_embeddings_batch_(\d+)\.npy\.zst$")


def discover_batch_indices(path: Path, pattern: re.Pattern[str]) -> set[int]:
    """Return all batch indices matching a filename pattern in a directory."""
    batch_indices = set()

    for file_path in path.iterdir():
        if not file_path.is_file():
            continue

        match = pattern.fullmatch(file_path.name)
        if match:
            batch_indices.add(int(match.group(1)))

    return batch_indices


def load_batch_metadata(batch_idx: int) -> pl.DataFrame:
    """Load one metadata batch from disk."""
    metadata_df = pl.read_parquet(META_PATH / f"clinical_notes_tokenized_batch_{batch_idx}_metadata.parquet")
    return metadata_df.with_columns(
        pl.lit(f"batch_{batch_idx}").alias("SUB_BATCH_FILE_ID"),
        pl.int_range(pl.len(), dtype=pl.Int64).alias("WITHIN_SUB_BATCH_INDEX"),
    )


def load_batch_embeddings(batch_idx: int) -> np.ndarray:
    """Load one zstd-compressed embeddings batch from disk."""
    with open(EMBEDS_PATH / f"clinical_notes_embeddings_batch_{batch_idx}.npy.zst", "rb") as handle:
        raw = zstd.decompress(handle.read())
    return np.load(io.BytesIO(raw))


def parse_note_datetimes(metadata_df: pl.DataFrame) -> pl.Expr:
    """Parse note timestamps from EVENT_DATE, which is tz-aware UTC in the
    PROFILE_DATA notes parquets (the only tz-aware column in the ecosystem);
    convert to naive to match every other date column."""
    return (
        pl.col("EVENT_DATE")
        .cast(pl.String)
        .str.to_datetime(strict=False, time_zone="UTC")
        .dt.replace_time_zone(None)
    )


def main() -> None:
    """Merge per-batch metadata and ModernBERT embeddings into full cohort files."""
    PROC_PATH.mkdir(parents=True, exist_ok=True)

    cohort_df = pl.read_parquet(COHORT_FILE).with_columns(
        pl.col("DFCI_MRN").cast(pl.Int64, strict=False),
        pl.col("first_treatment_date").cast(pl.Datetime, strict=False).alias("FIRST_TREATMENT_START_DT"),
    )
    cohort_dates = ["DFCI_MRN", "FIRST_TREATMENT_START_DT"]
    if "sequencing_date" in cohort_df.columns:
        cohort_df = cohort_df.with_columns(
            pl.col("sequencing_date").cast(pl.Datetime, strict=False).alias("SEQUENCING_DT")
        )
        cohort_dates.append("SEQUENCING_DT")

    metadata_batch_indices = discover_batch_indices(META_PATH, METADATA_FILE_RE)
    embedding_batch_indices = discover_batch_indices(EMBEDS_PATH, EMBED_FILE_RE)

    if not metadata_batch_indices:
        raise FileNotFoundError(f"No metadata batch files found in {META_PATH}")
    if not embedding_batch_indices:
        raise FileNotFoundError(f"No embedding batch files found in {EMBEDS_PATH}")

    missing_embeddings = sorted(metadata_batch_indices - embedding_batch_indices)
    if missing_embeddings:
        raise FileNotFoundError(
            "Missing embedding batches for metadata batch indices: "
            + ", ".join(str(batch_idx) for batch_idx in missing_embeddings)
        )

    batch_indices = sorted(metadata_batch_indices & embedding_batch_indices)
    print(f"Found {len(batch_indices)} completed batch indices.")

    metadata_list = []
    for batch_idx in tqdm(batch_indices, desc="Loading metadata"):
        metadata_list.append(load_batch_metadata(batch_idx))
    sizes = [frame.height for frame in metadata_list]
    metadata_df = pl.concat(metadata_list, how="vertical_relaxed")
    del metadata_list

    # metadata_df is positionally row-aligned with `embeddings` above (length-checked per
    # batch, EMBEDDING_INDEX assigned below); a duplicate DFCI_MRN in cohort_df would fan
    # this left join out and silently break that alignment.
    n_cohort_mrn = cohort_df.get_column("DFCI_MRN").len()
    n_cohort_mrn_unique = cohort_df.get_column("DFCI_MRN").n_unique()
    if n_cohort_mrn_unique != n_cohort_mrn:
        raise ValueError(
            f"cohort_df has {n_cohort_mrn - n_cohort_mrn_unique} duplicate DFCI_MRN value(s); "
            "the metadata<->embedding positional alignment below requires a unique key."
        )

    metadata_df = metadata_df.with_columns(
        pl.col("DFCI_MRN").cast(pl.Int64, strict=False),
        parse_note_datetimes(metadata_df).alias("NOTE_DATETIME"),
    ).join(cohort_df.select(cohort_dates), on="DFCI_MRN", how="left", maintain_order="left", validate="m:1")
    valid_note_mask = metadata_df.get_column("NOTE_DATETIME").is_not_null().to_numpy()
    dropped_missing_note_dt = int((~valid_note_mask).sum())

    if dropped_missing_note_dt:
        metadata_df = metadata_df.filter(pl.col("NOTE_DATETIME").is_not_null())

    metadata_df = metadata_df.with_columns(
        pl.int_range(pl.len(), dtype=pl.Int64).alias("EMBEDDING_INDEX"),
        (pl.col("NOTE_DATETIME") - pl.col("FIRST_TREATMENT_START_DT")).dt.total_days().alias("NOTE_TIME_REL_TREATMENT"),
        (pl.col("NOTE_DATETIME") - pl.col("FIRST_TREATMENT_START_DT")).dt.total_days().alias("NOTE_TIME_REL_FIRST_TREATMENT_START"),
    )
    if "SEQUENCING_DT" in metadata_df.columns:
        metadata_df = metadata_df.with_columns(
            (pl.col("NOTE_DATETIME") - pl.col("SEQUENCING_DT")).dt.total_days().alias("NOTE_TIME_REL_SEQUENCING")
        )

    metadata_file = PROC_PATH / "full_clinical_notes_embeddings_metadata.parquet"
    embeds_file = PROC_PATH / "full_clinical_notes_embeddings_as_array.npy.zst"

    with tempfile.TemporaryDirectory(dir=PROC_PATH) as scratch:
        raw = Path(scratch) / "vectors.npy"
        compressed = Path(scratch) / "vectors.zst"
        start = written = 0
        dest = None
        for batch_idx, size in tqdm(list(zip(batch_indices, sizes)), desc="Knitting vectors"):
            block = load_batch_embeddings(batch_idx)
            if block.ndim != 2 or len(block) != size:
                raise ValueError(f"Batch {batch_idx} metadata/embedding row mismatch")
            if dest is None:
                dest = np.lib.format.open_memmap(raw, mode="w+", dtype=np.float16,
                                                 shape=(metadata_df.height, block.shape[1]))
            if block.shape[1] != dest.shape[1]:
                raise ValueError(f"Batch {batch_idx} embedding dimension mismatch")
            keep = valid_note_mask[start:start + size]
            stop = written + int(keep.sum())
            dest[written:stop] = block[keep]
            start += size
            written = stop
        if written != metadata_df.height:
            raise ValueError("Final embedding row count differs from metadata")
        dest.flush()
        del dest
        with raw.open("rb") as src, compressed.open("wb") as out:
            zstd.ZstdCompressor(level=15).copy_stream(src, out, size=raw.stat().st_size)
        meta = Path(scratch) / "metadata.parquet"
        metadata_df.write_parquet(meta)
        os.replace(compressed, embeds_file)
        os.replace(meta, metadata_file)

    missing_tstart = metadata_df.get_column("FIRST_TREATMENT_START_DT").null_count()
    missing_seqdate = metadata_df.get_column("SEQUENCING_DT").null_count() if "SEQUENCING_DT" in metadata_df.columns else 0

    print(f"Saved merged metadata to {metadata_file}")
    print(f"Saved merged embeddings to {embeds_file}")
    print(f"Rows dropped for missing NOTE_DATETIME: {dropped_missing_note_dt}")
    print(f"Rows with missing FIRST_TREATMENT_START_DT: {missing_tstart}")
    print(f"Rows with missing SEQUENCING_DT: {missing_seqdate}")


if __name__ == "__main__":
    main()
