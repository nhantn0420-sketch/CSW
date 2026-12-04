"""Run the experiment matrix sequentially, lock the protocol, then evaluate test once.

Stages
------
* ``train``  - train + validate every experiment of the suite (skips COMPLETE runs). No test access.
* ``lock``   - freeze the list of trained runs to be tested (``PROTOCOL_LOCK_<suite>.json``).
               Requires every run of the suite to be trained and validated.
* ``test``   - evaluate each locked run on the test split exactly once, then benchmark it.
* ``status`` - print the status of all runs of the profile.

Suites: ``core`` = E01-E05, ``extension`` = E06-E08, ``all`` = E01-E08.

CLI::

    python -m yelp_regression.run_experiments --config configs/main.yaml --suite core --stage train
    python -m yelp_regression.run_experiments --config configs/main.yaml --suite core --stage lock
    python -m yelp_regression.run_experiments --config configs/main.yaml --suite core --stage test
"""

from __future__ import annotations

import argparse
import traceback
from typing import Any

from .config import (EXPERIMENTS, FOLLOWUP_SUITES, SUITES, baseline_run_spec, load_config, make_run_id,
                     suite_experiments, transformer_run_spec)
from .data import load_manifest
from .runs import ProtocolError, list_runs, lock_path, read_status, run_paths
from .utils import get_logger, now_iso, read_json, setup_logging, stable_hash, write_json

log = get_logger("run_experiments")


def planned_run(cfg: dict[str, Any], exp_id: str, seed: int, manifest_fp: str,
                max_steps: int | None = None) -> dict[str, Any]:
    spec_def = EXPERIMENTS[exp_id]
    if spec_def["kind"] == "baseline":
        spec = baseline_run_spec(cfg, spec_def["model"], seed, manifest_fp)
    else:
        training = {**cfg["training"], "head": spec_def["head"]}
        if max_steps is not None:
            training["max_steps"] = max_steps
        spec = transformer_run_spec({**cfg, "training": training}, spec_def["model"], spec_def["loss"], seed,
                                    manifest_fp)
    return {"experiment_id": exp_id, "run_id": make_run_id(spec), "spec": spec, **spec_def}


def _selected(cfg, suite, only, seeds, max_steps) -> list[dict[str, Any]]:
    manifest = load_manifest(cfg)
    exps = suite_experiments(suite)
    if only:
        unknown = set(only) - set(exps)
        if unknown:
            raise ValueError(f"--only {sorted(unknown)} not in suite {suite} ({exps})")
        exps = [e for e in exps if e in only]
    return [planned_run(cfg, e, s, manifest["manifest_fingerprint"], max_steps) for e in exps for s in seeds]


def stage_train(cfg, runs, resume: bool, max_steps: int | None, stop_on_error: bool) -> list[dict[str, Any]]:
    from .baseline import train_baseline
    from .train import train_transformer

    summary = []
    for r in runs:
        log.info("=== %s (%s, loss=%s, head=%s, seed=%s) ===", r["experiment_id"], r["model"], r["loss"], r["head"],
                 r["spec"]["seed"])
        try:
            if r["kind"] == "baseline":
                run_id = train_baseline(cfg, r["model"], seed=r["spec"]["seed"], resume=resume)
            else:
                run_id = train_transformer(cfg, r["model"], loss=r["loss"], seed=r["spec"]["seed"],
                                           max_steps=max_steps, resume=resume, head=r["head"])
            if run_id != r["run_id"]:
                raise RuntimeError(f"Run id drift: planned {r['run_id']} but trained {run_id}")
            summary.append({"experiment_id": r["experiment_id"], "run_id": run_id, "result": "COMPLETE"})
        except Exception as exc:  # noqa: BLE001
            log.error("%s failed: %s", r["experiment_id"], exc)
            log.debug(traceback.format_exc())
            summary.append({"experiment_id": r["experiment_id"], "run_id": r["run_id"],
                            "result": f"FAILED: {type(exc).__name__}: {exc}"})
            if stop_on_error:
                break
    return summary


def stage_lock(cfg, suite: str, runs) -> dict[str, Any]:
    manifest = load_manifest(cfg)
    entries, problems = [], []
    for r in runs:
        rp = run_paths(cfg, r["run_id"])
        st = read_status(rp)
        val_path = rp.results / "val_metrics.json"
        if st is None or st.get("train_status") != "COMPLETE" or not val_path.is_file():
            problems.append(f"{r['experiment_id']} {r['run_id']}: train_status="
                            f"{None if st is None else st.get('train_status')}, val_metrics={val_path.is_file()}")
            continue
        entries.append({"experiment_id": r["experiment_id"], "run_id": r["run_id"], "spec_hash": st["spec_hash"],
                        "val_mae": read_json(val_path)["raw"]["mae"]})
    if problems:
        raise ProtocolError("Cannot lock protocol; these runs are not trained/validated:\n  " + "\n  ".join(problems))
    path = lock_path(cfg, suite)
    lock = {
        "suite": suite,
        "profile": cfg["profile"],
        "manifest_fingerprint": manifest["manifest_fingerprint"],
        "test_split_fingerprint": manifest["split_fingerprints"]["test"],
        "runs": entries,
        "primary_metric": "test MAE on raw (unrounded, unclipped) predictions",
        "secondary_metrics": ["RMSE", "MSE", "R2"],
        "selection_rule": "each run's checkpoint was selected by lowest validation MAE; test is evaluated once",
        "config_hash": stable_hash({k: v for k, v in cfg.items() if not k.startswith("_")}, 16),
        "followup": suite in FOLLOWUP_SUITES,
    }
    if suite in FOLLOWUP_SUITES:
        lock["followup_note"] = FOLLOWUP_SUITES[suite]
        earlier = [p.name for p in lock_path(cfg, suite).parent.glob("PROTOCOL_LOCK_*.json")
                   if p.name != lock_path(cfg, suite).name]
        lock["locked_after"] = sorted(earlier)
    if path.is_file():
        existing = read_json(path)
        if [e["run_id"] for e in existing["runs"]] == [e["run_id"] for e in entries]:
            log.info("Protocol already locked (%s) with the same runs", path)
            return existing
        raise ProtocolError(f"{path} already exists with different runs; locks are immutable.")
    lock["locked_at"] = now_iso()
    write_json(path, lock)
    log.info("Locked %d runs -> %s", len(entries), path)
    return lock


def stage_test(cfg, suite: str, device: str, skip_benchmark: bool) -> list[dict[str, Any]]:
    from .benchmark import benchmark_run
    from .evaluate import evaluate_run

    path = lock_path(cfg, suite)
    if not path.is_file():
        raise ProtocolError(f"No protocol lock for suite '{suite}'. Run --stage lock first (after all training).")
    lock = read_json(path)
    manifest = load_manifest(cfg)
    if lock["manifest_fingerprint"] != manifest["manifest_fingerprint"]:
        raise ProtocolError("Current data manifest differs from the locked manifest")
    summary = []
    for entry in lock["runs"]:
        rp = run_paths(cfg, entry["run_id"])
        if (rp.results / "test_metrics.json").is_file():
            summary.append({**entry, "result": "already tested"})
            continue
        try:
            rep = evaluate_run(cfg, entry["run_id"], "test", device=device)
            res = {**entry, "result": "COMPLETE", "test_mae": rep["raw"]["mae"]}
        except Exception as exc:  # noqa: BLE001
            summary.append({**entry, "result": f"FAILED: {type(exc).__name__}: {exc}"})
            continue
        if not skip_benchmark:
            try:
                benchmark_run(cfg, entry["run_id"], device=device)
            except Exception as exc:  # noqa: BLE001
                log.warning("Benchmark failed for %s: %s", entry["run_id"], exc)
                res["benchmark"] = f"FAILED: {exc}"
        summary.append(res)
    return summary


def print_status(cfg) -> None:
    runs = list_runs(cfg)
    if not runs:
        print(f"No runs for profile '{cfg['profile']}'.")
        return
    print(f"{'experiment':<10} {'train':<9} {'test':<9} {'val_MAE':>8}  run_id")
    for st in runs:
        rp = run_paths(cfg, st["run_id"])
        vm = rp.results / "val_metrics.json"
        mae = f"{read_json(vm)['raw']['mae']:.4f}" if vm.is_file() else "NOT_RUN"
        print(f"{st.get('experiment_id', '?'):<10} {st.get('train_status', '?'):<9} {st.get('test_status', '?'):<9} "
              f"{mae:>8}  {st['run_id']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the experiment matrix (train -> lock -> test).")
    parser.add_argument("--config", required=True)
    parser.add_argument("--suite", default="core", choices=[*SUITES, "all"],
                        help="core=E01-E05, extension=E06-E08, all=E01-E08, linear_head=E09-E11 (follow-up)")
    parser.add_argument("--stage", default="train", choices=["train", "lock", "test", "status"])
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Training seeds (default: config seed)")
    parser.add_argument("--only", nargs="+", default=None, help="Subset of experiment ids, e.g. E03 E05")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted runs from their last checkpoint")
    parser.add_argument("--max-steps", type=int, default=None, help="Cap optimizer steps (smoke only)")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument("--skip-benchmark", action="store_true")
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    if args.stage == "status":
        print_status(cfg)
        return 0
    seeds = args.seeds or [cfg["seed"]]
    if args.stage == "test":
        summary = stage_test(cfg, args.suite, args.device, args.skip_benchmark)
    else:
        runs = _selected(cfg, args.suite, args.only, seeds, args.max_steps)
        if args.stage == "lock":
            if args.only:
                raise ProtocolError("--only cannot be combined with --stage lock; lock the whole suite")
            stage_lock(cfg, args.suite, runs)
            print(f"Locked: {lock_path(cfg, args.suite)}")
            return 0
        summary = stage_train(cfg, runs, args.resume, args.max_steps, args.stop_on_error)
    print("\nSummary:")
    for s in summary:
        print(f"  {s['experiment_id']:<4} {s['result']:<40.40} {s['run_id']}")
    print(f"Results directory: {run_paths(cfg, 'x').results.parent}")
    return 0 if all(not str(s["result"]).startswith("FAILED") for s in summary) else 1


if __name__ == "__main__":
    raise SystemExit(main())
