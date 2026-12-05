# Sigma-0.1B training status

## Current state

- Original decoder-only Transformer source code is in this repository.
- The model is initialized randomly when training starts.
- No trained checkpoint is committed or currently available to the application.
- The application must not be described as running on a trained Sigma model until a checkpoint has been produced, evaluated, and installed.

## Architecture

The current text configuration is approximately 100 million parameters:
- 12 decoder blocks
- 832 hidden dimensions
- 13 attention heads
- 3,328-dimensional feed-forward layers
- UTF-8 byte tokenizer (259 token IDs)

The optional vision encoder is also randomly initialized. It is not image-capable until trained separately on a properly licensed image/text dataset and evaluated.

## How training is run

The GitHub Actions workflow `.github/workflows/train-sigma-model.yml` is manually triggered and requires a self-hosted Linux x64 runner labelled `gpu` with a compatible NVIDIA CUDA setup.

Before starting the workflow, place clean, permissioned `.txt` training files on that runner under `/opt/sigma-ai-data/train`, or set the runner environment variable `SIGMA_TRAIN_DATA_DIR` to another directory. The workflow requires at least 1 MiB of text as a basic preflight check; this is not enough for useful model quality by itself.

The resulting checkpoint is uploaded as a GitHub Actions artifact. It is intentionally not committed to Git because model weights are large binary files. Download the artifact, evaluate it on held-out multilingual data, and install it as `artifacts/sigma-0.1b.pt` on the inference host before enabling it in the app.

## Data requirements

Maintain a separate dataset manifest recording each source, its license or permission, language, collection date, and preprocessing. Do not use private conversations, credentials, personal data, or unlicensed copyrighted material. Deduplicate and balance languages before training.

## Important limitation

A successful training run only proves that optimization completed. It does not prove that the model is a capable assistant. Evaluate language coverage, instruction following, factuality, safety, memorization, and performance before serving real users.
