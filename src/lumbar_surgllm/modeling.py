"""Model loading and forced-choice inference."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .labels import VALID_LABELS
from .prompting import build_messages, candidate_response


def _tokenizer_kwargs(model_name_or_path: str) -> dict[str, Any]:
    if "mistral" in str(model_name_or_path).lower():
        return {"trust_remote_code": True}
    return {"trust_remote_code": True}


def load_model(
    base_model: str,
    adapter: str | None = None,
    *,
    load_in_4bit: bool = False,
    torch_dtype: str = "bfloat16",
    device_map: str = "auto",
    max_memory: str | None = None,
) -> tuple[Any, Any]:
    """Load the base model and optional PEFT adapter."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    quantization_config = None
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    dtype_map = {
        "auto": "auto",
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    model_kwargs: dict[str, Any] = {
        "device_map": device_map,
        "trust_remote_code": True,
        "torch_dtype": dtype_map[torch_dtype],
        "quantization_config": quantization_config,
    }
    if max_memory:
        model_kwargs["max_memory"] = {0: max_memory, "cpu": "64GiB"}

    tokenizer = AutoTokenizer.from_pretrained(base_model, **_tokenizer_kwargs(base_model))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(base_model, **model_kwargs)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(Path(adapter)))
    model.eval()
    return model, tokenizer


def render_chat(tokenizer: Any, messages: list[dict[str, str]], *, add_generation_prompt: bool) -> list[int]:
    """Render chat messages with a tokenizer template, falling back to plain text."""
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
        )
    except Exception:
        text = "\n".join(f"{item['role'].upper()}: {item['content']}" for item in messages)
        if add_generation_prompt:
            text += "\nASSISTANT:"
        return tokenizer(text, add_special_tokens=True)["input_ids"]


def _find_last_subsequence(values: list[int], pattern: list[int]) -> int:
    if not pattern or len(pattern) > len(values):
        return -1
    for start in range(len(values) - len(pattern), -1, -1):
        if values[start : start + len(pattern)] == pattern:
            return start
    return -1


def _choice_feature(
    tokenizer: Any,
    prompt_messages: list[dict[str, str]],
    assistant_text: str,
    max_length: int,
) -> tuple[list[int], int, bool]:
    full_messages = prompt_messages + [{"role": "assistant", "content": assistant_text}]
    prompt_ids = render_chat(tokenizer, prompt_messages, add_generation_prompt=True)
    full_ids = render_chat(tokenizer, full_messages, add_generation_prompt=False)

    label_start = min(len(prompt_ids), len(full_ids))
    if label_start >= len(full_ids):
        assistant_ids = tokenizer(assistant_text, add_special_tokens=False)["input_ids"]
        assistant_start = _find_last_subsequence(full_ids, assistant_ids)
        label_start = assistant_start if assistant_start >= 0 else max(0, len(full_ids) - len(assistant_ids))

    truncated = False
    if max_length and len(full_ids) > max_length:
        overflow = len(full_ids) - max_length
        full_ids = full_ids[overflow:]
        label_start = max(0, label_start - overflow)
        truncated = True
    if label_start >= len(full_ids):
        raise ValueError("No candidate tokens remain after prompt masking.")
    return full_ids, label_start, truncated


def score_candidate(
    model: Any,
    tokenizer: Any,
    prompt_messages: list[dict[str, str]],
    assistant_text: str,
    *,
    max_length: int = 2048,
) -> dict[str, float | int | bool]:
    """Score one candidate assistant response by mean token log probability."""
    import torch

    full_ids, label_start, truncated = _choice_feature(tokenizer, prompt_messages, assistant_text, max_length)
    input_ids = torch.tensor([full_ids], dtype=torch.long, device=model.device)
    with torch.inference_mode():
        logits = model(input_ids=input_ids).logits[0]

    target_positions = torch.arange(label_start, input_ids.shape[1], device=model.device)
    pred_positions = target_positions - 1
    valid = pred_positions >= 0
    pred_positions = pred_positions[valid]
    target_positions = target_positions[valid]
    target_ids = input_ids[0, target_positions]
    log_probs = torch.log_softmax(logits[pred_positions], dim=-1)
    token_log_probs = log_probs.gather(1, target_ids[:, None]).squeeze(1)
    total = float(token_log_probs.sum().detach().cpu())
    count = int(token_log_probs.numel())
    return {
        "sum_logprob": total,
        "mean_logprob": total / count if count else float("-inf"),
        "token_count": count,
        "truncated": truncated,
    }


def predict_case(
    case: dict[str, Any],
    model: Any,
    tokenizer: Any,
    *,
    max_length: int = 2048,
) -> dict[str, Any]:
    """Predict one case using forced-choice scoring."""
    messages = build_messages(case)
    scores: dict[str, float] = {}
    details: dict[str, dict[str, float | int | bool]] = {}
    for label in VALID_LABELS:
        score = score_candidate(model, tokenizer, messages, candidate_response(label), max_length=max_length)
        scores[label] = float(score["mean_logprob"])
        details[label] = score

    best_label = max(scores, key=scores.get)
    max_score = max(scores.values())
    exp_values = {label: math.exp(score - max_score) for label, score in scores.items()}
    denom = sum(exp_values.values())
    confidence = exp_values[best_label] / denom if denom else 0.0
    return {
        "case_id": case.get("case_id") or case.get("patient_id") or case.get("sample_id"),
        "predicted_surgery": best_label,
        "confidence": round(float(confidence), 4),
        "scores": {label: round(value, 6) for label, value in scores.items()},
        "score_details": details,
    }
