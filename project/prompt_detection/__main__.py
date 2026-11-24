"""Run commands from the project directory with python -m prompt_detection."""

import argparse

from .data import download, prepare


def main():
    parser = argparse.ArgumentParser(description="Prompt injection research workflow")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="Download the S-Labs and NotInject snapshots")
    commands.add_parser("prepare", help="Validate and deduplicate working data")
    commands.add_parser("profile", help="Summarize labels and text lengths")
    audit = commands.add_parser("audit-near", help="Flag cross-split text matches for review")
    review = commands.add_parser("apply-review", help="Apply reviewed exclusions/families and back up previous splits")
    review.add_argument("--decisions", required=True)
    training = commands.add_parser("train", help="Train a model and select using validation only")
    training.add_argument("--model", choices=["tfidf", "word2vec", "bert", "roberta", "deberta"], default="tfidf")
    training.add_argument("--config", help="Path to a TOML configuration")
    training.add_argument("--seed", type=int)
    evaluation = commands.add_parser("evaluate", help="Evaluate a saved model without retraining")
    evaluation.add_argument("--run", required=True)
    evaluation.add_argument("--split", choices=["test", "notinject"], default="test")
    evaluation.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    prediction = commands.add_parser("predict", help="Classify a text using a local saved model")
    prediction.add_argument("--run", required=True)
    prediction.add_argument("--text", required=True)
    prediction.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    variants = commands.add_parser("make-variants", help="Create pending robustness candidates for review")
    variants.add_argument("--output", required=True)
    variants.add_argument("--limit", type=int, default=50)
    variants.add_argument("--seed", type=int, default=42)
    robustness = commands.add_parser("robustness", help="Evaluate approved original/variant pairs")
    robustness.add_argument("--run", required=True)
    robustness.add_argument("--variants", required=True)
    robustness.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    robustness.add_argument("--seed", type=int, default=42)
    report = commands.add_parser("report", help="Generate a Markdown comparison from saved runs")
    report.add_argument("--runs", required=True, nargs="+")
    report.add_argument("--split", choices=["validation", "test", "notinject"], default="validation")
    report.add_argument("--output")
    args = parser.parse_args()
    if args.command == "download":
        download()
    elif args.command == "prepare":
        prepare()
    elif args.command == "profile":
        from .audit import profile
        profile()
    elif args.command == "audit-near":
        from .audit import audit_near
        audit_near()
    elif args.command == "apply-review":
        from .review import apply_review
        apply_review(args.decisions)
    elif args.command == "train":
        from .workflow import train
        train(args.model, config_path=args.config, seed=args.seed)
    elif args.command == "evaluate":
        from .workflow import evaluate
        evaluate(args.run, args.split, device=args.device)
    elif args.command == "predict":
        import json
        from .workflow import load_predictor
        if not args.text.strip():
            parser.error("--text must not be empty")
        metadata, predict = load_predictor(args.run, args.device)
        score = float(predict([args.text])[0])
        print(json.dumps({"probability_attack": score, "prediction": int(score >= metadata["threshold"]),
                          "threshold": metadata["threshold"]}, indent=2))
    elif args.command == "make-variants":
        from .robustness import create_candidates
        create_candidates(args.output, limit=args.limit, seed=args.seed)
    elif args.command == "robustness":
        from .robustness import evaluate_robustness
        evaluate_robustness(args.run, args.variants, device=args.device, seed=args.seed)
    elif args.command == "report":
        from .reporting import build_report
        build_report(args.runs, args.split, args.output)


if __name__ == "__main__":
    main()
