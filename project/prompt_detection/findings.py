"""Collect run results in findinf without copying the model weights."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
import json
from pathlib import Path
import shutil
import subprocess
import sys

from .common import environment, timestamp
from .data import ROOT, digest, write_json


class Tee:
    def __init__(self, terminal, log, channel="stdout"):
        self.terminal, self.log, self.channel = terminal, log, channel

    def write(self, text):
        # Third-party logging handlers may retain a stream from an earlier stage.
        if self.log.closed:
            current = getattr(sys, self.channel)
            return current.write(text) if current is not self else self.terminal.write(text)
        self.terminal.write(text)
        self.log.write(text)
        self.log.flush()
        return len(text)

    def flush(self):
        self.terminal.flush()
        if not self.log.closed:
            self.log.flush()

    def __getattr__(self, name):
        return getattr(self.terminal, name)


@contextmanager
def log_stage(name, root=ROOT):
    """Show progress in the terminal and save a log for each stage."""
    directory = root / "findinf/logs"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}_{timestamp()}.log"
    with path.open("w", encoding="utf-8") as log:
        with redirect_stdout(Tee(sys.stdout, log, "stdout")), redirect_stderr(Tee(sys.stderr, log, "stderr")):
            try:
                yield path
            except BaseException:
                import traceback
                traceback.print_exc(file=log)
                raise


def logged_command(command, name, root=ROOT):
    """Show command output in the terminal and save it in the stage log."""
    with log_stage(name, root):
        with subprocess.Popen(command, cwd=root, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                              errors="replace") as process:
            for line in process.stdout:
                print(line, end="", flush=True)
            code = process.wait()
        if code:
            raise subprocess.CalledProcessError(code, command)


def collect_findings(runs=(), root=ROOT):
    """Copy reports, predictions, audits, and metadata; retain original checkpoint locations."""
    root = Path(root).resolve()
    target = root / "findinf"
    target.mkdir(parents=True, exist_ok=True)
    copied = {}

    def copy(source, relative):
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        copied[relative.as_posix()] = digest(destination.read_bytes())

    for folder in ["reports", "configs", "data/robustness"]:
        for source in sorted((root / folder).rglob("*")):
            if source.is_file():
                copy(source, source.relative_to(root))
    for source in sorted((root / "data/processed").glob("*.json")):
        copy(source, source.relative_to(root))
    for source in sorted((root / "data/interim").glob("*.jsonl")):
        copy(source, source.relative_to(root))
    manifest = root / "data/raw/manifest.json"
    if manifest.exists():
        copy(manifest, manifest.relative_to(root))

    selected = []
    for run in map(Path, runs):
        run = run.resolve()
        if not run.is_relative_to(root / "outputs/runs"):
            raise ValueError("Findings must come from this project's outputs/runs folder.")
        metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
        selected.append({"run": run.relative_to(root).as_posix(), "model": metadata["model"],
                         "dataset": metadata["dataset"], "status": metadata["status"],
                         "checkpoint": (run / "artifact").relative_to(root).as_posix()})
        for source in sorted(run.rglob("*")):
            relative = source.relative_to(run)
            if source.is_file() and relative.parts[0] != "artifact":
                copy(source, Path("runs") / run.name / relative)

    write_json(target / "collection.json", {
        "collected_at_utc": timestamp(), "environment": environment(), "selected_runs": selected,
        "files_sha256": copied,
        "note": "Model weights remain in outputs/runs/*/artifact. Preserve those folders for later inference.",
    })
    print(f"Saved findings: {target} ({len(copied)} evidence files; {len(selected)} selected runs)")
    return target
