"""Plan the full-cohort note-transformer sweep: endpoint manifest and cost-balanced GPU bins.

The Cox full-cohort array packs a fixed ``ROWS_PER_TASK`` because its rows cost about the same.
Transformer endpoints do not: time per epoch tracks the number of training events (overall
survival ~240 s/epoch, lung mets ~49 s/epoch on one L40S), so a fixed row count would put a
13-hour bin next to a 10-minute one. ``bins`` estimates each prepared endpoint's GPU time from its
``prepare_manifest.json`` and packs endpoints into array tasks that fit the 8 h GPU wall.

    python -m pipelines.note_transformer.full_cohort_plan manifest      # endpoints TSV (scheme, event)
    python -m pipelines.note_transformer.full_cohort_plan bins --dry-run
    python -m pipelines.note_transformer.full_cohort_plan bins          # writes the bins TSV

Cost model (minutes, per endpoint)::

    rounds   = ceil(trials / parallel_trials)
    epoch_s  = epoch_overhead_s + sec_per_train_event * train_events
    est_min  = rounds * epochs_per_trial * epoch_s * (parallel_trials / parallel_speedup) / 60
               + startup_min + test_min

Defaults are calibrated on the 2026-12-08 profiling run of icd3_post:Z85, with the sped-up trainer
(batched steps, GPU note cache): 4 trials sharing one L40S, ~11-12 s per epoch per trial with
~6.5k train events (estimated from its 2,037 landmark-0 test events), validation <1 s, and a
~3.5 min note-cache build per worker. ``epoch_s`` is therefore the per-trial epoch time while
``parallel_trials`` trials share the GPU, so ``parallel_speedup`` defaults to ``parallel_trials``
(factor 1). Values are rounded up so bins err long; the deadline guard rescales by the worst
observed actual/estimate ratio. Recalibrate from the ``[time]`` lines and pass the values on the
next ``bins`` call.
"""

import argparse
from pathlib import Path
from pipelines.note_transformer import completion
import json
import math
import os
import sys

from anchors import ANCHORS, DEFAULT_ANCHOR
from pipelines.note_transformer.prepare_os_inputs import MANIFEST_NAME, default_inputs_dir, transformer_root

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MANIFEST_DIR = os.path.join(REPO_ROOT, "slurm", "slurm_manifests")
SOURCE_MANIFEST = os.path.join(MANIFEST_DIR, "full_cohort_endpoints.tsv")
ENDPOINT_MANIFEST = os.path.join(MANIFEST_DIR, "note_transformer_tasks.tsv")
BINS_FILE = os.path.join(MANIFEST_DIR, "note_transformer_bins.tsv")

RAW_SCHEME = {"icd3": "icd3_post", "icd4": "icd4_post", "phecode": "phecode_post"}
# death_met:vte is the older VTE definition; the ICD-defined vte:vte endpoint has its own launcher.
DEATH_MET_EXCLUDE = {"vte"}
# Rows of the ICD-3 Cox manifest that are not ICD-10 categories: death and vte repeat the
# death_met:death and VTE endpoints, IMO is the vendor's unmapped-diagnosis placeholder.
NON_CODE_EVENTS = {"death", "vte", "IMO"}
DEFAULT_SCHEMES = ("death_met", "icd3_post")


# --------------------------------------------------------------------------- endpoint manifest


def read_tsv(path: str) -> list[list[str]]:
    with open(path) as handle:
        return [line.rstrip("\n").split("\t") for line in handle if line.strip()]


def select_endpoints(
    source_rows: list[list[str]], schemes=DEFAULT_SCHEMES, include_non_codes: bool = False
) -> list[tuple[str, str]]:
    """``(scheme, event)`` rows of the Cox manifest for ``schemes``, in manifest order, deduplicated.

    death_met keeps death + the metastasis events; code schemes drop ``NON_CODE_EVENTS`` unless
    ``include_non_codes``.
    """
    out, seen = [], set()
    for row in source_rows:
        if len(row) != 2:
            raise ValueError(f"expected 2 tab-separated fields, got {row!r}")
        scheme, event = RAW_SCHEME.get(row[0], row[0]), row[1]
        if scheme not in schemes or (scheme == "death_met" and event in DEATH_MET_EXCLUDE):
            continue
        if scheme != "death_met" and event in NON_CODE_EVENTS and not include_non_codes:
            continue
        if (scheme, event) not in seen:
            seen.add((scheme, event))
            out.append((scheme, event))
    return out


# --------------------------------------------------------------------------- cost model + packing


def estimate_minutes(train_events: int, trials: int, a) -> float:
    rounds = math.ceil(trials / a.parallel_trials)
    epoch_s = a.epoch_overhead_s + a.sec_per_train_event * train_events
    train_min = rounds * a.epochs_per_trial * epoch_s * (a.parallel_trials / a.parallel_speedup) / 60.0
    return train_min + a.startup_min + a.test_min


def pack_bins(items: list[dict], cap_min: float) -> list[list[dict]]:
    """Best-fit decreasing: fewest bins under ``cap_min``; an item above the cap gets its own bin.

    Within a bin, endpoints run largest first, so the deadline guard defers only small ones.
    """
    bins: list[list[dict]] = []
    loads: list[float] = []
    for item in sorted(items, key=lambda x: (-x["est_min"], x["scheme"], x["event"])):
        est = item["est_min"]
        best = None
        for i, load in enumerate(loads):
            if load + est <= cap_min and (best is None or load > loads[best]):
                best = i
        if best is None:
            bins.append([item])
            loads.append(est)
        else:
            bins[best].append(item)
            loads[best] += est
    return bins


def endpoint_items(endpoints, a) -> tuple[list[dict], list[str]]:
    items, missing, rebuild_only = [], [], []
    for scheme, event in endpoints:
        inputs_dir = default_inputs_dir(a.anchor, "text", None, scheme, event, store=True)
        path = os.path.join(inputs_dir, MANIFEST_NAME)
        if not os.path.exists(path):
            missing.append(f"{scheme}:{event}")
            continue
        with open(path) as handle:
            counts = json.load(handle)["counts"]
        train_events = int(counts["per_split"]["train"]["events"])
        if train_events < 1 or int(counts["per_split"]["val"]["events"]) < 1:
            missing.append(f"{scheme}:{event} (no train/val events)")
            continue
        trials = a.death_met_trials if scheme == "death_met" else a.other_trials
        trials = a.trials_override or trials
        root = os.path.join(transformer_root(a.anchor, scheme, event), a.tag)
        spec = completion.request(inputs_dir, a.tag, trials, a.n_epochs, a.device, a.num_threads)
        state = completion.status(root, spec, scheme, event, a.anchor)
        if state == "complete":
            continue
        if state == "compare":
            # Inference is finished and only the comparison table is missing: CPU work done
            # here, never queued for a GPU. Retraining would not repair a failed rebuild (the
            # predictions are intact; the fault is in the Cox comparator files), so a failure
            # is reported and the endpoint left out while the rest of the plan goes ahead.
            if a.dry_run:
                rebuild_only.append(f"{scheme}:{event}")
                continue
            try:
                from pipelines.note_transformer.run_os_transformer import rebuild_comparison
                rebuild_comparison(root, inputs_dir, scheme, event, a.anchor)
            except Exception as exc:  # noqa: BLE001 - any failure is this endpoint's alone
                missing.append(f"{scheme}:{event} (comparison rebuild failed: "
                               f"{type(exc).__name__}: {exc})")
            continue
        items.append({
            "scheme": scheme, "event": event, "trials": trials, "train_events": train_events,
            "est_min": estimate_minutes(train_events, trials, a),
            "inputs_dir": inputs_dir, "root": transformer_root(a.anchor, scheme, event),
        })
    if rebuild_only:
        print(f"[bins] {len(rebuild_only)} finished endpoint(s) need only their comparison table "
              "rebuilt (no GPU time; done at launch), first: " + rebuild_only[0])
    return items, missing


# --------------------------------------------------------------------------- CLI


def cmd_manifest(a) -> int:
    endpoints = select_endpoints(read_tsv(a.source), tuple(a.schemes), a.include_non_codes)
    with open(a.out, "w") as handle:
        for scheme, event in endpoints:
            handle.write(f"{scheme}\t{event}\n")
    by = {}
    for scheme, _ in endpoints:
        by[scheme] = by.get(scheme, 0) + 1
    print(f"[manifest] {len(endpoints)} endpoints -> {a.out}  {by}")
    return 0


def cmd_bins(a) -> int:
    endpoints = [tuple(r) for r in read_tsv(a.manifest)]
    items, missing = endpoint_items(endpoints, a)
    if not items:
        if not a.dry_run:
            Path(a.out).write_text("")
        if missing:
            print(f"[bins] {len(missing)} unavailable endpoints, first: {missing[0]}")
        print("[bins] no pending prepared endpoints")
        return int(bool(missing) and len(missing) == len(endpoints))
    bins = pack_bins(items, a.cap_min)
    total = sum(i["est_min"] for i in items)
    loads = sorted((sum(i["est_min"] for i in b) for b in bins), reverse=True)
    over = [i for i in items if i["est_min"] > a.cap_min]
    print(f"[bins] {len(items)} endpoints in {len(bins)} array tasks; est. {total / 60:.0f} GPU-hours total")
    print(f"[bins] largest task loads (h): {', '.join(f'{x / 60:.1f}' for x in loads[:8])}")
    if over:
        print(f"[bins] {len(over)} endpoint(s) exceed the {a.cap_min:.0f} min cap and will need a re-run "
              "(they resume): " + ", ".join("%s:%s ~%.1fh" % (i["scheme"], i["event"], i["est_min"] / 60) for i in over))
    if missing:
        shown = ", ".join(missing[:10]) + (" ..." if len(missing) > 10 else "")
        print(f"[bins] {len(missing)} endpoint(s) not prepared or unusable, left out: {shown}")
    if a.max_concurrent:
        print(f"[bins] at {a.max_concurrent} GPUs at once: >= {total / 60 / a.max_concurrent:.1f} h wall")
    if a.dry_run:
        return 0
    with open(a.out, "w") as handle:
        for task_id, b in enumerate(bins):
            for i in b:
                handle.write(f"{task_id}\t{i['scheme']}\t{i['event']}\t{i['trials']}\t{i['est_min']:.0f}"
                             f"\t{i['inputs_dir']}\t{i['root']}\n")
    print(f"[bins] wrote {a.out}")
    return 0


def _parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest", help="endpoint TSV from the Cox full-cohort manifest")
    m.add_argument("--source", default=SOURCE_MANIFEST)
    m.add_argument("--out", default=ENDPOINT_MANIFEST)
    m.add_argument("--schemes", default=",".join(DEFAULT_SCHEMES))
    m.add_argument("--include-non-codes", action="store_true",
                   help=f"keep {sorted(NON_CODE_EVENTS)} rows of the code schemes")
    b = sub.add_parser("bins", help="cost-balanced GPU array tasks from the prepared bundles")
    b.add_argument("--manifest", default=ENDPOINT_MANIFEST)
    b.add_argument("--out", default=BINS_FILE)
    b.add_argument("--anchor", default=DEFAULT_ANCHOR, choices=sorted(ANCHORS))
    b.add_argument("--tag", default="full_cohort")
    b.add_argument("--device", default="cuda")
    b.add_argument("--num-threads", type=int, default=8)
    b.add_argument("--n-epochs", type=int)
    b.add_argument("--trials-override", type=int)
    b.add_argument("--death-met-trials", type=int, default=20)
    b.add_argument("--other-trials", type=int, default=10, help="trials for every non-death_met endpoint (ICD-3)")
    b.add_argument("--parallel-trials", type=int, default=4)
    b.add_argument("--parallel-speedup", type=float, default=None,
                   help="throughput of parallel_trials workers relative to one trial alone "
                        "(default: parallel_trials, since epoch time is measured while sharing)")
    b.add_argument("--epochs-per-trial", type=float, default=22.0)
    b.add_argument("--sec-per-train-event", type=float, default=0.002)
    b.add_argument("--epoch-overhead-s", type=float, default=2.0)
    b.add_argument("--startup-min", type=float, default=6.0, help="data load + GPU note-cache build")
    b.add_argument("--test-min", type=float, default=2.0)
    b.add_argument("--cap-min", type=float, default=420.0, help="target load per 8 h task (minutes)")
    b.add_argument("--max-concurrent", type=int, default=8, help="only for the wall-time estimate")
    b.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    if a.cmd == "manifest":
        a.schemes = [s.strip() for s in a.schemes.split(",") if s.strip()]
    elif a.parallel_speedup is None:
        a.parallel_speedup = float(a.parallel_trials)
    if a.cmd != "manifest" and (min(a.death_met_trials, a.other_trials, a.parallel_trials) < 1 or a.parallel_speedup <= 0):
        p.error("trials, --parallel-trials and --parallel-speedup must be positive")
    return a


def main(argv=None) -> int:
    a = _parse_args(argv)
    return cmd_manifest(a) if a.cmd == "manifest" else cmd_bins(a)


if __name__ == "__main__":
    sys.exit(main())
