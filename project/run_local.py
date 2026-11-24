"""Run the five-model comparison locally and save progress, inputs, and results."""

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(ROOT / ".runtime/huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "8")

from prompt_detection.common import environment, read_config, snapshot, timestamp
from prompt_detection.data import digest, write_json
from prompt_detection.findings import collect_findings, log_stage
from prompt_detection.reporting import build_report
from prompt_detection.workflow import evaluate, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["tfidf", "word2vec", "bert", "roberta", "deberta"],
                        choices=["tfidf", "word2vec", "bert", "roberta", "deberta"])
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--variants", type=Path)
    args = parser.parse_args()
    import torch
    torch.set_num_threads(8)
    if not torch.cuda.is_available():
        raise RuntimeError("The local comparison requires a working CUDA GPU.")
    prefix = "local"
    session = args.resume.resolve() if args.resume else ROOT / "findinf" / f"{prefix}_{timestamp()}"
    if not session.is_relative_to(ROOT / "findinf"):
        raise ValueError("Session must be inside project/findinf.")
    session.mkdir(parents=True, exist_ok=True)
    state_path = session / "status.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {
        "started_at_utc": timestamp(), "status": "running", "dataset": "slabs", "seed": 42,
        "gpu": torch.cuda.get_device_name(0), "environment": environment(),
        "data_snapshot": snapshot(), "models": {}, "events": [], "runs": [], "logs": [],
        "protocol": "Fixed configs and models declared before test evaluation; validation-only checkpoint selection.",
    }
    if state["data_snapshot"] != snapshot():
        raise ValueError("Prepared data changed since this session; do not mix datasets.")
    if state["dataset"] != "slabs":
        raise ValueError("Only S-Labs sessions are supported.")

    def save(phase, model=None):
        state.update(phase=phase, current_model=model, updated_at_utc=timestamp())
        write_json(state_path, state)
        write_json(ROOT / "findinf/run_status.json", {
            "status": state["status"], "phase": phase, "model": model, "gpu_verified": True,
            "gpu": state["gpu"], "full_experiments_started": True,
            "session": session.relative_to(ROOT).as_posix(),
            "completed_training": [key for key, value in state["models"].items() if value.get("run")],
        })

    if not (session / "source").exists():
        shutil.copytree(ROOT / "prompt_detection", session / "source/prompt_detection",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copytree(ROOT / "configs", session / "source/configs")
        shutil.copy2(__file__, session / "source/run_local.py")
        shutil.copy2(ROOT / "pyproject.toml", session / "source/pyproject.toml")
        shutil.copytree(ROOT / "data/processed", session / "inputs/processed")
        subprocess.run([sys.executable, "-m", "pip", "freeze"], check=True,
                       stdout=(session / "requirements_freeze.txt").open("w", encoding="utf-8"))
        write_json(session / "source_sha256.json", {
            path.relative_to(session / "source").as_posix(): digest(path.read_bytes())
            for path in (session / "source").rglob("*") if path.is_file()})
    save("training")
    print(f"Local session: {session}", flush=True)
    for name in args.models:
        previous = state["models"].get(name, {})
        if previous.get("run"):
            print(f"Reusing completed training: {name}", flush=True)
            continue
        config = ROOT / ("configs/deberta_local.toml" if name == "deberta" else "configs/transformers_local.toml")
        config = None if name in {"tfidf", "word2vec"} else config
        save("training", name)
        before = set((ROOT / "outputs/runs").glob("*/run.json"))
        started = time.monotonic()
        try:
            with log_stage(f"local_train_{name}") as log:
                state["logs"].append(log.relative_to(ROOT).as_posix())
                run = train(model_name=name, dataset="slabs", config_path=config, seed=42)
            state["models"][name] = {"run": str(run), "training_seconds": time.monotonic() - started,
                                      "status": "trained", "evaluations": {}}
        except Exception as error:
            traceback.print_exc()
            state["models"][name] = {"status": "training_failed", "error": f"{type(error).__name__}: {error}"}
            state["events"].append({"phase": "train", "model": name, "error": str(error), "at_utc": timestamp()})
        finally:
            new = set((ROOT / "outputs/runs").glob("*/run.json")) - before
            state["runs"] = sorted(set(state["runs"]) | {str(path.parent) for path in new})
            save("training", name)
            collect_findings(state["runs"])
            gc.collect()
            torch.cuda.empty_cache()

    for name in args.models:
        entry = state["models"].get(name, {})
        if not entry.get("run"):
            continue
        for split in ["test", "notinject"]:
            if entry["evaluations"].get(split):
                continue
            save("evaluation_" + split, name)
            try:
                with log_stage(f"local_evaluate_{name}_{split}") as log:
                    state["logs"].append(log.relative_to(ROOT).as_posix())
                    folder = evaluate(entry["run"], split=split, device="cuda")
                entry["evaluations"][split] = str(folder)
            except Exception as error:
                traceback.print_exc()
                state["events"].append({"phase": split, "model": name, "error": str(error), "at_utc": timestamp()})
            finally:
                save("evaluation_" + split, name)
                collect_findings(state["runs"])
                gc.collect()
                torch.cuda.empty_cache()
        if args.variants and not entry.get("robustness"):
            from prompt_detection.robustness import evaluate_robustness
            save("robustness", name)
            try:
                with log_stage(f"local_robustness_{name}") as log:
                    state["logs"].append(log.relative_to(ROOT).as_posix())
                    entry["robustness"] = str(evaluate_robustness(entry["run"], args.variants, device="cuda"))
            except Exception as error:
                traceback.print_exc()
                state["events"].append({"phase": "robustness", "model": name, "error": str(error), "at_utc": timestamp()})
            gc.collect()
            torch.cuda.empty_cache()

    state["reports"] = {}
    for split in ["validation", "test", "notinject"]:
        runs = [entry["run"] for entry in state["models"].values()
                if entry.get("run") and (split == "validation" or entry["evaluations"].get(split))]
        if runs:
            output = session / f"comparison_{split}_{timestamp()}.md"
            state["reports"][split] = str(build_report(runs, split=split, output=output))
    complete = all(state["models"].get(name, {}).get("evaluations", {}).get(split)
                   for name in args.models for split in ["test", "notinject"])
    state["status"] = "main_comparison_complete" if complete else "partial_failure"
    state["finished_at_utc"] = timestamp()
    save("finished")
    collect_findings(state["runs"])
    for relative in state["logs"]:
        source = ROOT / relative
        target = session / "logs" / source.name
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(source, target)
    print(f"Status: {state['status']}; evidence: {session}", flush=True)


if __name__ == "__main__":
    main()
