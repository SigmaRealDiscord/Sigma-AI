from __future__ import annotations

import os
from pathlib import Path

import torch

from sigma_model.config import SigmaConfig
from sigma_model.model import SigmaModel
from sigma_model.tokenizer import BOS, SigmaTokenizer

_model = None
_tokenizer = None
_vision_trained = False


def _load_model():
    global _model, _tokenizer, _vision_trained
    if _model is not None:
        return _model, _tokenizer
    checkpoint_path = Path(os.getenv("SIGMA_MODEL_CHECKPOINT", "artifacts/sigma-0.1b.pt"))
    if not checkpoint_path.is_file():
        raise RuntimeError("Sigma-0.1B has not been trained yet. No checkpoint was found.")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = SigmaConfig(**checkpoint["config"])
    model = SigmaModel(config)
    # Old text-only checkpoints remain usable; visual weights are never fabricated.
    model.load_state_dict(checkpoint["model"], strict=False)
    model.eval()
    _model = model
    _tokenizer = SigmaTokenizer()
    _vision_trained = bool(checkpoint.get("vision_trained", False))
    return _model, _tokenizer


def generate_text(
    messages: list[dict],
    system_prompt: str = "You are Sigma AI.",
    max_new_tokens: int = 240,
    image_pixels: list[torch.Tensor] | None = None,
) -> str:
    model, tokenizer = _load_model()
    if image_pixels and not _vision_trained:
        raise RuntimeError(
            "Sigma-0.1B Vision is not trained yet. Train a multimodal checkpoint before asking it to interpret images."
        )
    # Keep the system prompt (including backend search context) instead of
    # blindly truncating the left side of the combined prompt. The old code
    # sliced the final token list from the end, which often removed the entire
    # system prompt and therefore all web-search instructions/results.
    image_prefix_tokens = (
        len(image_pixels) * model.vision_encoder.patch_count if image_pixels else 0
    )
    max_input_tokens = model.config.max_seq_len - image_prefix_tokens - 1  # reserve BOS and image patches
    if max_input_tokens < 2:
        raise RuntimeError("The selected model context is too small for these images.")
    system_ids = tokenizer.encode("System: " + system_prompt, add_special_tokens=False)

    # Reserve most of the context for system instructions and search evidence.
    # If the system prompt itself is oversized, keep both its beginning
    # (instructions) and end (the appended web-search results).
    system_budget = max(1, int(max_input_tokens * 0.70))
    if len(system_ids) > system_budget:
        head_budget = int(system_budget * 0.60)
        tail_budget = system_budget - head_budget
        system_ids = system_ids[:head_budget] + system_ids[-tail_budget:]

    remaining = max(0, max_input_tokens - len(system_ids))
    message_segments = []
    for item in messages[-20:]:
        role = str(item.get("role", "user")).capitalize()
        content = item.get("content", "")
        if isinstance(content, list):
            content = " ".join(
                str(p.get("text", "")) for p in content
                if isinstance(p, dict) and p.get("type") == "text"
            )
        segment = tokenizer.encode("\\n" + role + ": " + str(content), add_special_tokens=False)
        message_segments.append(segment)

    # Keep the newest conversation turns first; if the latest turn is too
    # long, retain its ending rather than dropping the current user request.
    kept_segments = []
    for segment in reversed(message_segments):
        if remaining <= 0:
            break
        if len(segment) > remaining:
            segment = segment[-remaining:]
        kept_segments.append(segment)
        remaining -= len(segment)
    conversation_ids = []
    for segment in reversed(kept_segments):
        conversation_ids.extend(segment)

    assistant_ids = tokenizer.encode("\\nAssistant:", add_special_tokens=False)
    if len(assistant_ids) > max_input_tokens:
        assistant_ids = assistant_ids[-max_input_tokens:]
    total = system_ids + conversation_ids
    if len(total) + len(assistant_ids) > max_input_tokens:
        overflow = len(total) + len(assistant_ids) - max_input_tokens
        conversation_ids = conversation_ids[overflow:]
    ids = system_ids + conversation_ids + assistant_ids
    input_ids = torch.tensor([[BOS] + ids], dtype=torch.long)
    if input_ids.shape[1] + image_prefix_tokens > model.config.max_seq_len:
        raise RuntimeError("The selected model context is too small for these images.")
    image_batch = None
    if image_pixels:
        image_batch = torch.stack(image_pixels).unsqueeze(0)
    with torch.inference_mode():
        output = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            image_pixels=image_batch,
        )
    answer_ids = output[0, input_ids.shape[1]:].tolist()
    answer = tokenizer.decode(answer_ids).strip()
    if not answer:
        raise RuntimeError("Sigma-0.1B returned an empty response.")
    return answer
