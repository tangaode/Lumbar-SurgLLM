from __future__ import annotations

import argparse
from pathlib import Path

from lumbar_surgllm.io import read_jsonl, write_jsonl
from lumbar_surgllm.modeling import load_model, predict_case


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Lumbar-SurgLLM forced-choice inference on a JSONL file.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--adapter", default="weights/lumbar-surgllm-lora")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--torch-dtype", choices=("auto", "bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--max-gpu-memory", default=None)
    parser.add_argument("--progress-every", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.input)
    model, tokenizer = load_model(
        args.base_model,
        args.adapter,
        load_in_4bit=args.load_in_4bit,
        torch_dtype=args.torch_dtype,
        max_memory=args.max_gpu_memory,
    )

    outputs = []
    for index, row in enumerate(rows, start=1):
        prediction = predict_case(row, model, tokenizer, max_length=args.max_length)
        prediction["input_index"] = index
        if "gold_label" in row:
            prediction["gold_label"] = row["gold_label"]
        outputs.append(prediction)
        if args.progress_every and index % args.progress_every == 0:
            print(f"processed={index}")

    write_jsonl(args.output, outputs)
    print(f"wrote={len(outputs)} output={args.output}")


if __name__ == "__main__":
    main()
