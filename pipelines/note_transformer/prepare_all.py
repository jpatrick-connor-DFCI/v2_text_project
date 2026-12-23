"""Prepare every note-transformer input for the full-cohort sweep, in one local run.

    python -m pipelines.note_transformer.prepare_all --anchor treatment

1. Builds the shared note store for the anchor (skipped when it is already up to date).
2. Reads the endpoint list written by the ``manifests`` stage
   (``slurm/slurm_manifests/note_transformer_tasks.tsv``) and prepares a store-backed bundle for
   every endpoint, one process per scheme so each scheme's prediction frame is loaded once.

Up-to-date bundles are skipped, so re-running resumes. One failed endpoint does not stop the
rest; the run exits non-zero and lists the failures at the end. Each step is a separate process,
so the memory of the store build is released before the bundles are prepared. Run it with the
``clinical_notes_gpu`` Python: bundle validation imports torch (no GPU is used).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time

from anchors import ANCHORS, DEFAULT_ANCHOR
from pipelines.note_transformer.full_cohort_plan import ENDPOINT_MANIFEST, read_tsv

PREPARE = "pipelines.note_transformer.prepare_os_inputs"


def scheme_groups(rows) -> list[tuple[str, list[str]]]:
    """Endpoints grouped by scheme, in manifest order (a scheme seen again later starts a new group)."""
    groups: list[tuple[str, list[str]]] = []
    for row in rows:
        if len(row) != 2 or not all(row):
            raise SystemExit(f"Unsupported manifest row {row!r}: expected 'scheme<TAB>event'")
        scheme, event = row
        if groups and groups[-1][0] == scheme:
            groups[-1][1].append(event)
        else:
            groups.append((scheme, [event]))
    return groups


def _run(cmd: list[str]) -> int:
    print("$ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd).returncode


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--anchor", default=DEFAULT_ANCHOR, choices=sorted(ANCHORS))
    p.add_argument("--manifest", default=ENDPOINT_MANIFEST)
    p.add_argument("--skip-store", action="store_true", help="the note store is already built")
    p.add_argument("--overwrite", action="store_true",
                   help="rebuild the store and every bundle (a rebuilt store invalidates every bundle)")
    args = p.parse_args(argv)
    overwrite = ["--overwrite"] if args.overwrite else []
    started = time.time()

    try:
        rows = [tuple(r) for r in read_tsv(args.manifest)]
    except FileNotFoundError:
        raise SystemExit(f"Endpoint list not found: {args.manifest}. Run the manifests stage first "
                         "(run(\"manifests\") in run_pipeline.ipynb).")
    groups = scheme_groups(rows)
    print(f"[prepare] {len(rows)} endpoints in {len(groups)} scheme group(s), anchor {args.anchor}", flush=True)

    if not args.skip_store:
        print("[prepare] shared note store", flush=True)
        if _run([sys.executable, "-m", PREPARE, "--build-notes-store", "--anchor", args.anchor, *overwrite]):
            raise SystemExit("[prepare] the note store failed to build; no bundles were prepared")

    failed = []
    for i, (scheme, events) in enumerate(groups, 1):
        print(f"[prepare] group {i}/{len(groups)}: {scheme}, {len(events)} endpoint(s)", flush=True)
        code = _run([sys.executable, "-m", PREPARE, "--scheme", scheme, "--events", ",".join(events),
                     "--anchor", args.anchor, "--cohort", "text", "--notes-store", "auto", *overwrite])
        if code:
            failed.append(scheme)
    minutes = (time.time() - started) / 60
    if failed:
        print(f"[prepare] finished in {minutes:.0f} min; some endpoints failed in: {', '.join(failed)} "
              "(see the [error] lines above). Re-running retries only what is not prepared.")
        return 1
    print(f"[prepare] all {len(rows)} endpoints prepared or up to date in {minutes:.0f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
