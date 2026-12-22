"""Single-configuration fitting, atomic checkpoints and deterministic epoch resume."""

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch

from .config import Config
from .dataset import StaticTransform, digest, load_data
from .evaluate import evaluate_model
from .losses import grouped_sampled_cox_loss
from .model import NoteSurvivalTransformer
from .risk_sets import RiskSetSampler


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def _atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Some PyTorch zip writers reject dot-prefixed extensionless filenames.
    fd, temporary = tempfile.mkstemp(prefix="pending_", suffix=path.suffix, dir=path.parent)
    os.close(fd)
    try:
        writer(temporary)
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_json(value, path):
    _atomic(path, lambda temporary: Path(temporary).write_text(
        json.dumps(json_safe(value), indent=2, sort_keys=True, allow_nan=False) + "\n"))


def atomic_torch(value, path):
    _atomic(path, lambda temporary: torch.save(value, temporary))


def atomic_csv(frame, path):
    _atomic(path, lambda temporary: frame.to_csv(temporary, index=False))


def load_checkpoint(path):
    # Checkpoints contain optimizer/RNG metadata: load only trusted package artifacts.
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("schema_version") != 1 or state.get("package") != "note_survival_transformer":
        raise ValueError("Unsupported checkpoint schema")
    return state


def seed_everything(seed, num_threads=1):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(num_threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends, "cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False


def _rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


NOTE_CACHE_CAP = 128  # largest max_notes in the search space; one cache serves every trial


def _sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def train_epoch(model, data, sampler, static_transform, optimizer, config, epoch, timings=None):
    """One optimizer step per batch_size groups.

    Local adaptation: the step's groups go through the model as ONE batch (rows carry their own
    landmarks) and their losses come from one grouped logsumexp. The step loss is the mean of the
    groups' sampled losses, exactly as the original's per-group backward of loss / len(chunk), so
    the gradient is the same up to floating-point summation order. Finiteness is checked once per
    step (losses and gradient norm together) instead of twice per group, before the optimizer
    step, so a nonfinite loss still never updates the weights. A singleton risk set has zero loss
    and is included in the group mean. ``timings`` (dict) collects batch/compute seconds when
    profiling.
    """
    model.train()
    groups = iter(sampler.epoch_groups(config.seed + 1009 * (epoch + 1)))
    step_losses = []
    while True:
        chunk = []
        for _ in range(config.batch_size):
            group = next(groups, None)
            if group is None:
                break
            chunk.append(group)
        if not chunk:
            break
        tick = time.perf_counter() if timings is not None else None
        ids = [p for group in chunk for p in group.member_ids]
        landmarks = np.concatenate([np.full(len(g.member_ids), g.landmark) for g in chunk])
        batch, lengths = data.batch(ids, landmarks, config, static_transform, config.device)
        if timings is not None:
            _sync(config.device)
            now = time.perf_counter()
            timings["batch_s"] = timings.get("batch_s", 0.) + now - tick
            tick = now
        optimizer.zero_grad(set_to_none=True)
        scores = model._prepared(batch, lengths)
        losses = grouped_sampled_cox_loss(scores, [len(g.member_ids) for g in chunk],
                                          np.concatenate([g.weights for g in chunk]))
        losses.mean().backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),
                                             config.max_grad_norm or float("inf"))
        loss_ok, norm_ok = torch.stack([torch.isfinite(losses).all(), torch.isfinite(norm)]).tolist()
        if not loss_ok:
            raise RuntimeError("Nonfinite sampled Cox loss")
        if not norm_ok:
            raise RuntimeError("Nonfinite gradient norm")
        optimizer.step()
        step_losses.append(losses.detach())
        if timings is not None:
            _sync(config.device)
            timings["compute_s"] = timings.get("compute_s", 0.) + time.perf_counter() - tick
    if not step_losses:
        raise ValueError("No eligible primary events for training")
    all_losses = torch.cat(step_losses).double()
    return float(all_losses.sum()) / all_losses.numel()


def note_cache_budget(device):
    """Bytes one process may use for its note cache: NT_NOTE_CACHE_GB, else an equal share
    (NT_GPU_SHARERS processes, set by the parallel search) of 80% of the GPU, less 1.5 GiB."""
    if os.environ.get("NT_NOTE_CACHE_GB"):
        return float(os.environ["NT_NOTE_CACHE_GB"]) * 2**30
    total = torch.cuda.get_device_properties(torch.device(device)).total_memory
    sharers = max(1, int(os.environ.get("NT_GPU_SHARERS", "1")))
    return max(0., 0.8 * total / sharers - 1.5 * 2**30)


def maybe_enable_note_cache(data, config):
    """NT_NOTE_CACHE=auto (default: CUDA only) | 1 (any device) | 0 (never);
    NT_NOTE_CACHE_DTYPE=float16 (default, half the memory) | float32 (exact)."""
    mode = os.environ.get("NT_NOTE_CACHE", "auto")
    if mode == "0" and hasattr(data, "disable_note_cache"):
        data.disable_note_cache()
    if mode == "0" or not hasattr(data, "enable_note_cache"):
        return None
    cuda = config.device.startswith("cuda")
    if mode == "auto" and not cuda:
        return None
    if config.max_notes > NOTE_CACHE_CAP:
        print(f"[note-cache] off: max_notes {config.max_notes} > cap {NOTE_CACHE_CAP}", flush=True)
        return None
    started = time.perf_counter()
    dtype = {"float16": torch.float16, "float32": torch.float32}[os.environ.get("NT_NOTE_CACHE_DTYPE", "float16")]
    summary = data.enable_note_cache(config.device, config.landmarks, NOTE_CACHE_CAP, dtype=dtype,
                                     max_bytes=note_cache_budget(config.device) if cuda else None)
    if summary is None:
        print(f"[note-cache] off: {data.note_cache_skipped}", flush=True)
    elif summary.get("built_s") is None:
        summary["built_s"] = round(time.perf_counter() - started, 1)
        print(f"[note-cache] {summary['notes']:,} notes, {summary['gib']:.1f} GiB {summary['dtype']} "
              f"on {summary['device']} in {summary['built_s']}s", flush=True)
    return summary


def fit(data, config, output_dir, resume=False, stop_after_epoch=None, thread_cap=None, log_tag=None):
    """Fit using train/validation only. Test IDs are never evaluated here.

    stop_after_epoch is an integration/testing hook for an orderly interruption;
    resume restarts at the next completed-epoch boundary. A killed partial epoch
    is replayed from the preceding atomic last_model checkpoint.
    """
    if data.outcomes is None or data.splits is None:
        raise ValueError("Training requires outcomes and patient-level splits")
    static = StaticTransform.fit(data.patients, data.split_ids("train"))
    if config.input_dim not in (0, data.input_dim) or config.static_dim not in (0, static.output_dim):
        raise ValueError("Configured input/static dimensions do not match data")
    config = replace(config, input_dim=data.input_dim, static_dim=static.output_dim).validate(True)
    if config.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    # thread_cap limits torch CPU threads when several fits share a job (parallel search
    # trials) without changing config.num_threads, which is part of the run fingerprint.
    threads = min(config.num_threads, thread_cap) if thread_cap else config.num_threads
    seed_everything(config.seed, threads)
    sampler = RiskSetSampler(data.outcomes, data.split_ids("train"), config.landmarks,
                             config.risk_set_max_controls, config.use_ipw)
    if len(sampler.event_indices) == 0:
        raise ValueError("No eligible primary events; review landmarks/outcomes")
    if sampler.singleton_events == len(sampler.event_indices):
        raise ValueError("All eligible event groups are singleton risk sets; training has no ranking signal")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    run_fingerprint = digest({"data": data.fingerprint, "config": config.to_dict(),
                              "static": static.to_dict(), "objective_version": 1})
    manifest = {"run_fingerprint": run_fingerprint, "data_fingerprint": data.fingerprint,
                "config": config.to_dict(), "risk_set_audit": sampler.summary(),
                "embedding_model_id": data.embedding_model_id, "static_transform": static.to_dict()}
    manifest_path = output / "run_manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing["run_fingerprint"] != run_fingerprint:
            raise ValueError("Resume/input/config fingerprint mismatch; use a new output directory")
        if not resume:
            raise ValueError("Output directory already contains a run; use --resume or a new directory")
    elif resume and any(output.iterdir()):
        raise ValueError("Cannot resume an output directory without a valid manifest")
    atomic_json(manifest, manifest_path)
    atomic_json(config.to_dict(), output / "config.json")
    data.cache_hits = data.cache_requests = 0
    cache_start = time.perf_counter()
    cache = maybe_enable_note_cache(data, config)
    print(json.dumps({"trial": log_tag, "cache_setup_s": round(time.perf_counter()-cache_start, 3),
                      "cache_enabled": cache is not None, "cache_gib": (cache or {}).get("gib")}), flush=True)
    if config.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(config.device)
    profile = os.environ.get("NT_PROFILE") == "1"
    model = NoteSurvivalTransformer(config).to(config.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config.num_epochs) if config.scheduler == "cosine" else None
    best_score, best_epoch, best_metrics, stale, history, start_epoch = -float("inf"), -1, [], 0, [], 0
    elapsed_previous = 0.
    last_path = output / "last_model.pt"
    best_path = output / "best_model.pt"
    if resume and last_path.exists():
        state = load_checkpoint(last_path)
        if state["run_fingerprint"] != run_fingerprint:
            raise ValueError("Checkpoint fingerprint mismatch")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler_state_dict"])
        _restore_rng(state["rng_state"])
        best_score, best_epoch = state["best_validation_score"], state["best_epoch"]
        best_metrics, stale, history = state["best_landmark_metrics"], state["stale_epochs"], state["history"]
        start_epoch, elapsed_previous = state["epoch"] + 1, state["runtime_seconds"]
        if state["completed"]:
            result = json.loads((output / "result.json").read_text()) if (output / "result.json").exists() else _result(state, best_path)
            if not best_path.exists():
                raise ValueError("Completed run is missing its best checkpoint")
            atomic_json(result, output / "result.json")
            return result
    started = time.monotonic()
    base = {"schema_version": 1, "package": "note_survival_transformer", **manifest,
            "model_id": run_fingerprint[:16]}
    validation_seconds = 0.0
    for epoch in range(start_epoch, config.num_epochs):
        timings = {} if profile else None
        tick = time.perf_counter()
        loss = train_epoch(model, data, sampler, static, optimizer, config, epoch, timings)
        _sync(config.device)
        train_s = time.perf_counter() - tick
        tick = time.perf_counter()
        score, metrics, _ = evaluate_model(model, data, data.split_ids("val"), config, static, metrics_only=True)
        val_s = time.perf_counter() - tick
        validation_seconds += val_s
        if not math.isfinite(score):
            raise ValueError("Validation has no computable C-index at any landmark; model selection is undefined")
        improved = score > best_score + config.min_delta
        if improved:
            best_score, best_epoch, best_metrics, stale = score, epoch, metrics, 0
        else:
            stale += 1
        history.append({"epoch": epoch + 1, "train_sampled_loss": loss,
                        "weighted_validation_c_index": score, "landmark_metrics": metrics,
                        "learning_rate": optimizer.param_groups[0]["lr"]})
        if scheduler is not None:
            scheduler.step()
        completed = epoch + 1 == config.num_epochs or (epoch + 1 >= config.min_epochs and stale >= config.patience)
        state = {**base, "epoch": epoch, "model_state_dict": model.state_dict(),
                 "best_validation_score": best_score, "best_epoch": best_epoch,
                 "best_landmark_metrics": best_metrics, "history": history,
                 "stale_epochs": stale, "runtime_seconds": elapsed_previous + time.monotonic() - started,
                 "completed": completed}
        if improved:
            atomic_torch(state, best_path)
        state.update(optimizer_state_dict=optimizer.state_dict(),
                     scheduler_state_dict=scheduler.state_dict() if scheduler else None,
                     rng_state=_rng_state())
        atomic_torch(state, last_path)
        _atomic(output / "training_log.jsonl", lambda temporary: Path(temporary).write_text(
            "".join(json.dumps(json_safe(row), sort_keys=True) + "\n" for row in history)))
        line = {"epoch": epoch + 1, "train_loss": loss, "val_c_index": score, "best_val_c_index": best_score,
                "train_s": round(train_s, 1), "val_s": round(val_s, 1)}
        if completed:
            line.update(cache_hits=data.cache_hits, cache_requests=data.cache_requests,
                        validation_seconds=validation_seconds)
        if config.device.startswith("cuda"):
            line["peak_gpu_bytes"] = torch.cuda.max_memory_allocated(config.device)
        if timings:
            line.update({k: round(v, 1) for k, v in timings.items()})
        if log_tag is not None:
            line = {"trial": log_tag, **line}
        print(json.dumps(line), flush=True)
        if completed:
            result = _result(state, best_path)
            atomic_json(result, output / "result.json")
            return result
        if stop_after_epoch is not None and epoch + 1 >= stop_after_epoch:
            return {"status": "interrupted", "checkpoint_path": str(last_path.resolve())}
    raise RuntimeError("Training did not produce a final result")


def _result(state, best_path):
    return {"status": "success", "config": state["config"], "run_fingerprint": state["run_fingerprint"],
            "validation_score": state["best_validation_score"], "best_epoch": state["best_epoch"] + 1,
            "landmark_metrics": state["best_landmark_metrics"], "risk_set_audit": state["risk_set_audit"],
            "checkpoint_path": str(best_path.resolve()), "runtime_seconds": state["runtime_seconds"]}


def add_data_arguments(parser, require_outcomes=True):
    parser.add_argument("--note_embeddings_path", required=True)
    parser.add_argument("--note_metadata_path", required=True)
    parser.add_argument("--outcomes_path", required=require_outcomes)
    parser.add_argument("--splits_path", required=require_outcomes)
    parser.add_argument("--patients_path")
    parser.add_argument("--embedding_model_id", default="unspecified")


def data_from_args(args):
    return load_data(args.note_embeddings_path, args.note_metadata_path,
                     args.outcomes_path, args.splits_path, args.patients_path,
                     embedding_model_id=args.embedding_model_id)


def parse_landmarks(value):
    try:
        values = tuple(float(x) for x in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("landmarks must be comma-separated numbers") from error
    if not values or not all(math.isfinite(x) for x in values) or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("landmarks must be finite, nonempty and unique")
    return tuple(sorted(values))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--config")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--landmarks", type=parse_landmarks)
    parser.add_argument("--n_epochs", type=int)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--risk_set_max_controls", type=int)
    parser.add_argument("--max_notes", type=int)
    parser.add_argument("--device")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--evaluate_test", action="store_true", help="Explicit final test evaluation after validation selection")
    args = parser.parse_args(argv)
    config = Config.from_json(args.config) if args.config else Config()
    for name in ("landmarks", "batch_size", "risk_set_max_controls", "max_notes", "device"):
        if getattr(args, name) is not None:
            setattr(config, name, getattr(args, name))
    if args.n_epochs is not None:
        config.num_epochs = args.n_epochs
    config.validate()
    data = data_from_args(args)
    result = fit(data, config, args.output_dir, args.resume)
    if args.evaluate_test:
        from .predict import final_test_evaluation
        final_test_evaluation(result["checkpoint_path"], data, Path(args.output_dir) / "test", args.device)
    print(json.dumps(json_safe(result), indent=2))


if __name__ == "__main__":
    main()
