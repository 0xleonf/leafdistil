# Tasks

- [x] Add project dependency and configuration files for Kaggle/PyTorch runs.
- [x] Add dataset adapters for image-folder and manifest layouts with validation and deterministic splits.
- [x] Add DINOv2 teacher loader, freezing, and feature extraction.
- [x] Add DINOv2 target-task teacher training workflow and checkpoint contract.
- [x] Add MobileNet and MobileViT student factories with logits and feature outputs.
- [x] Add supervised, logits-only, and feature-plus-logits training paths.
- [x] Add seed control, mixed precision, checkpointing, and run metadata.
- [x] Add classification metrics, confusion matrix, loss reporting, and per-class results.
- [x] Add latency, throughput, parameter, and peak-memory benchmark.
- [x] Add aggregate comparison tables and raw result files.
- [x] Add exact fold-to-teacher mapping and split identity validation.
- [x] Add From Scratch, Logit KD, and Feature KD scenario matrix.
- [x] Add logit temperature sweep for T=8, T=12, and T=20.
- [x] Add paired statistical tests and significance decisions.
- [x] Add `comparison.csv` and `comparison.md` with aggregate, per-class, convergence, and resource results.
- [x] Add end-to-end Kaggle execution guide.
- [ ] Validate matrix parity, reproducibility, resume behavior, and failure-safe output handling.
- [x] Fill dataset-specific configuration after user supplies Kaggle dataset details.
