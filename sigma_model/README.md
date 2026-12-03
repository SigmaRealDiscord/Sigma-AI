# Sigma-0.1B

Sigma-0.1B is an original decoder-only Transformer being developed from random initialization. It is a research prototype, not a trained production assistant.

## Text training

Place clean, permissioned `.txt` files under `data/train/`, then run:

```bash
pip install -r requirements-training.txt
python -m sigma_model.train --data data/train --steps 1000 --batch-size 2 --seq-len 512
```

## Vision architecture

The model now includes a native trainable patch-based RGB vision encoder. It converts 224x224 images into visual patch tokens that are prepended to the text sequence. The same Transformer learns to generate text while attending to those visual tokens. No external pretrained vision model is downloaded.

**Adding the encoder does not mean it already understands images.** The vision weights start randomly and must be trained on a large, diverse, legally usable image/text dataset. Until a checkpoint containing `vision_trained: true` is installed, the API deliberately rejects image interpretation instead of inventing descriptions.

Prepare a JSONL manifest with one image/text pair per line. For OCR training, include the exact visible text in the `text` field alongside a concise image description:

```json
{"image":"images/cat-001.jpg","text":"A cat sitting on a chair."}
{"image":"images/street-001.jpg","text":"A city street with shops and parked cars."}
```

Then train the multimodal model:

```bash
python -m sigma_model.train_multimodal --manifest data/vision/train.jsonl --image-root data/vision --steps 1000 --batch-size 1 --seq-len 256 --output artifacts/sigma-0.1b-vision.pt

# Optional: continue from an existing trained text checkpoint
python -m sigma_model.train_multimodal --manifest data/vision/train.jsonl --image-root data/vision --init-checkpoint artifacts/sigma-0.1b.pt --output artifacts/sigma-0.1b-vision.pt
```

The resulting checkpoint includes `vision_trained: true`. Evaluate it on held-out images and OCR benchmarks before deploying it. Training from scratch requires substantial GPU compute and high-quality image/caption pairs; a tiny sample is only a smoke test, not useful model training.

## Supported app uploads

- Images: PNG, JPEG, WEBP (up to 3 images per request).
- Documents: PDF, DOCX, XLSX.
- Text and source: TXT, Markdown, CSV, Python, JavaScript/TypeScript, Java/Kotlin, JSON, YAML, HTML, CSS, SQL, XML, shell and log files.
- Up to 5 files per request, 20 MB each. Uploaded bytes are processed in memory and are not stored as permanent file attachments. Extracted text is saved in chat history; image pixels are only available during the upload turn.

Scanned PDFs are not OCR'd by the document reader yet; upload the page as an image after the vision checkpoint is trained.

## Data and safety

Use only data you have permission to train on. Do not commit private user files, personal data, copyrighted corpora without rights, or model checkpoints to Git. Keep a source/license manifest and evaluate privacy, bias, hallucinations, and OCR accuracy before release.
