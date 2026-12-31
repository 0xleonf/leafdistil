# Proposal

## Why

Project needs fair evidence for choosing MobileNet or MobileViT as a deployable student after distillation from DINOv2. Dataset is not selected yet, so experiment must accept a later Kaggle dataset without changing benchmark protocol.

## What Changes

- Add Kaggle-ready multi-class image-classification training workflow.
- Compare MobileNet and MobileViT students under identical data splits, preprocessing, optimization budget, and seeds.
- Benchmark two distillation variants for each student: logits-only and feature-plus-logits.
- Include non-distilled student and teacher reference runs where feasible.
- Record accuracy, macro metrics, calibration/loss, parameter count, checkpoint size, latency, and peak memory.
- Produce reproducible result tables, plots, checkpoints, and recommendation based on configurable deployment priorities.

## Capabilities

### New Capabilities

- `distillation-benchmark`: Reproducible DINOv2-to-mobile-model distillation experiments and comparable benchmark reporting.

### Modified Capabilities

- None.

## Impact

- Adds training and evaluation code, Kaggle notebook or entrypoint, configuration, metrics, and benchmark artifacts.
- Requires PyTorch, torchvision, a MobileViT implementation, and DINOv2-compatible teacher loading.
- Dataset adapter remains configurable until user supplies Kaggle dataset structure and label details.
