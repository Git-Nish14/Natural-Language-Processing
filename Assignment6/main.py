"""
Nish M Patel
ODU CS MS - 01276762
NLP Assignment 6 - Train both transformer models and compare encoder settings.
Run: python main.py --require-gpu
"""

import argparse
import csv
from pathlib import Path

import torch

import task1_encoder as encoder
import task2_decoder as decoder
from common import write_json


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the Module 6 transformers.")
    parser.add_argument("--require-gpu", action="store_true", help="Stop if CUDA is unavailable")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--tuning-epochs", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if args.epochs < 1 or args.tuning_epochs < 1:
        parser.error("Epoch counts must be positive")
    if args.require_gpu and not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required. Omit --require-gpu to train on a CPU.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    trials = [(1e-3, 64, 128), (5e-4, 64, 128), (1e-3, 128, 128), (1e-3, 64, 64)]
    results = []
    write_json(root / "run_status.json", {"status": "running"})
    for index, (lr, batch, length) in enumerate(trials, 1):
        encoder.LEARNING_RATE, encoder.BATCH_SIZE, encoder.MAX_LEN = lr, batch, length
        encoder.EPOCHS = args.tuning_epochs
        print(f"\nTrial {index}: learning rate={lr}, batch={batch}, length={length}", flush=True)
        run = encoder.main(str(root / f"trial_{index}"), evaluate_test=False,
                           require_gpu=args.require_gpu)
        results.append({"trial": index, "learning_rate": lr, "batch_size": batch,
                        "max_len": length, "best_val_accuracy": run["best_val_accuracy"],
                        "best_epoch": run["best_epoch"], "epochs_run": len(run["history"])})
        write_json(root / "tuning_results.json", results)
    with (root / "tuning_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    selected = max(results, key=lambda row: row["best_val_accuracy"])
    encoder.LEARNING_RATE = selected["learning_rate"]
    encoder.BATCH_SIZE = selected["batch_size"]
    encoder.MAX_LEN = selected["max_len"]
    encoder.EPOCHS = decoder.EPOCHS = args.epochs
    print(f"\nSelected trial {selected['trial']}. Training the final encoder.", flush=True)
    encoder.main(str(root / "encoder"), require_gpu=args.require_gpu)
    decoder.main(str(root / "decoder"), require_gpu=args.require_gpu)
    write_json(root / "run_status.json", {"status": "complete", "selected_trial": selected,
                                         "tuning_epochs": args.tuning_epochs})
    print(f"\nResults saved to {root}", flush=True)


if __name__ == "__main__":
    main()
