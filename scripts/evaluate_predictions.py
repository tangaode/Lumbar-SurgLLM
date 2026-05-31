from __future__ import annotations

import argparse
import json
from pathlib import Path

from lumbar_surgllm.evaluation import binary_metrics
from lumbar_surgllm.io import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Lumbar-SurgLLM JSONL predictions.")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--gold-field", default="gold_label")
    parser.add_argument("--prediction-field", default="predicted_surgery")
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.predictions)
    gold = [row.get(args.gold_field) for row in rows]
    predicted = [row.get(args.prediction_field) for row in rows]
    metrics = binary_metrics(gold, predicted)
    payload = json.dumps(metrics, ensure_ascii=True, indent=2)
    print(payload)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
