from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch.optim import AdamW

from sigma_model.config import SigmaConfig
from sigma_model.model import SigmaModel
from sigma_model.tokenizer import PAD, SigmaTokenizer


def load_examples(manifest: Path, root: Path):
    rows = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        image_path = (root / item["image"]).resolve()
        caption = str(item["text"]).strip()
        if caption and image_path.is_file():
            rows.append((image_path, caption))
    if not rows:
        raise SystemExit("No valid image/text pairs found in the JSONL manifest.")
    return rows


def load_pixels(path: Path) -> torch.Tensor:
    with Image.open(path) as source:
        image = source.convert("RGB").resize((224, 224))
        pixels = torch.tensor(list(image.getdata()), dtype=torch.float32)
        pixels = pixels.view(224, 224, 3).permute(2, 0, 1).div_(255.0)
        return (pixels - 0.5) / 0.5


def main():
    parser = argparse.ArgumentParser(description="Train Sigma-0.1B vision with paired image/text examples.")
    parser.add_argument("--manifest", required=True, help="JSONL file with image and text fields.")
    parser.add_argument("--image-root", default=".")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--output", default="artifacts/sigma-0.1b-vision.pt")
    parser.add_argument("--init-checkpoint", default=None, help="Optional existing Sigma text checkpoint to continue training from.")
    args = parser.parse_args()

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = SigmaConfig(max_seq_len=args.seq_len + (224 // 16) ** 2)
    tokenizer = SigmaTokenizer()
    rows = load_examples(Path(args.manifest), Path(args.image_root))
    model = SigmaModel(config)
    if args.init_checkpoint:
        initial = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        initial_state = dict(initial["model"])
        current_state = model.state_dict()
        if "position_embedding.weight" in initial_state and initial_state["position_embedding.weight"].shape != current_state["position_embedding.weight"].shape:
            old_positions = initial_state["position_embedding.weight"]
            resized_positions = current_state["position_embedding.weight"].clone()
            shared_positions = min(old_positions.shape[0], resized_positions.shape[0])
            resized_positions[:shared_positions] = old_positions[:shared_positions]
            initial_state["position_embedding.weight"] = resized_positions
        model.load_state_dict(initial_state, strict=False)
        print("Initialized from existing Sigma checkpoint; new visual weights start from random initialization.")
    model = model.to(device)
    parameters = sum(p.numel() for p in model.parameters())
    print(f"Training Sigma-0.1B Vision | parameters={parameters:,} | device={device} | pairs={len(rows)}")
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    model.train()

    for step in range(1, args.steps + 1):
        selected = [rows[(step * args.batch_size + offset) % len(rows)] for offset in range(args.batch_size)]
        pixels = torch.stack([load_pixels(path) for path, _ in selected]).to(device)
        encoded = [tokenizer.encode(text, add_special_tokens=True)[:args.seq_len + 1] for _, text in selected]
        x_rows, y_rows = [], []
        for ids in encoded:
            ids = ids + [PAD] * (args.seq_len + 1 - len(ids))
            x_rows.append(ids[:-1])
            y_rows.append(ids[1:])
        x = torch.tensor(x_rows, dtype=torch.long, device=device)
        y = torch.tensor(y_rows, dtype=torch.long, device=device)
        y[y == PAD] = -100
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y, image_pixels=pixels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 10 == 0:
            print(f"step {step}/{args.steps} loss={loss.item():.4f}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "config": config.to_dict(),
        "model": model.cpu().state_dict(),
        "steps": args.steps,
        "parameters": parameters,
        "vision_trained": True,
        "training_manifest": Path(args.manifest).name,
    }, output)
    print(f"Saved multimodal checkpoint to {output}. Evaluate on held-out images before serving users.")


if __name__ == "__main__":
    main()
