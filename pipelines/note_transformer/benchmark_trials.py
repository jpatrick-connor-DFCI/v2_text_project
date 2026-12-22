"""Compare trial concurrency on one allocated GPU, using identical search plans and fresh tags."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import uuid

from pipelines.note_transformer.prepare_os_inputs import default_inputs_dir, transformer_root


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", default="treatment")
    parser.add_argument("--scheme", default="death_met")
    parser.add_argument("--event", default="death")
    parser.add_argument("--inputs-dir")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--num-trials", type=int, default=4)
    parser.add_argument("--n-epochs", type=int, default=2)
    parser.add_argument("--num-threads", type=int, default=8)
    args = parser.parse_args(argv)
    if args.num_trials < 4:
        parser.error("Use at least four trials to measure four workers")
    root = Path(transformer_root(args.anchor, args.scheme, args.event))
    inputs = args.inputs_dir or default_inputs_dir(args.anchor, "text", None, args.scheme, args.event, store=True)
    prefix = "benchmark_" + uuid.uuid4().hex[:12]
    previous = None
    for workers in (1, 2, 4):
        tag = f"{prefix}_{workers}"
        command = [sys.executable, "-m", "pipelines.note_transformer.run_os_transformer",
                   "--stage", "search", "--inputs-dir", inputs, "--device", args.device,
                   "--anchor", args.anchor, "--scheme", args.scheme, "--event", args.event,
                   "--num-threads", str(args.num_threads), "--n-epochs", str(args.n_epochs),
                   "--num-trials", str(args.num_trials), "--parallel-trials", str(workers), "--tag", tag]
        started = time.perf_counter()
        records = []
        with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as child:
            for line in child.stdout:
                print(line, end="", flush=True)
                if line.startswith("{"):
                    try:
                        records.append(json.loads(line))
                    except ValueError:
                        continue
        wall = time.perf_counter() - started
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, command)
        search = root / tag / "search"
        plan = json.loads((search / "search_manifest.json").read_text())
        if previous is not None and plan != previous:
            raise RuntimeError("The benchmark search plans differ")
        previous = plan
        summary = json.loads((search / "search_summary.json").read_text())
        completed = summary["successful_trials"]
        requests = sum(row.get("cache_requests", 0) for row in records)
        hits = sum(row.get("cache_hits", 0) for row in records)
        timings = dict(tag=tag, workers=workers, device=args.device, wall_s=wall,
                       successful_trials=completed, trials_per_hour=3600 * completed / wall,
                       cache_hit_rate=hits / requests if requests else None,
                       cache_setup_s=[row["cache_setup_s"] for row in records if "cache_setup_s" in row],
                       trial_validation_s=[row["validation_seconds"] for row in records if "validation_seconds" in row],
                       max_worker_gpu_bytes=max((row.get("peak_gpu_bytes", 0) for row in records), default=0))
        (root / tag / "benchmark.json").write_text(json.dumps(timings, indent=2))
        print(json.dumps(timings), flush=True)


if __name__ == "__main__":
    main()
