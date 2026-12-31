# Design

## Scope

Greenfield Kaggle-first PyTorch benchmark. Dataset adapter supports image folders and manifests; exact adapter fields remain configurable until dataset arrives.

## Experiment matrix

Use stratified 5-fold cross-validation, same student architecture family, input resolution, augmentation, splits, seed set, optimizer, epochs, early stopping, and checkpoint rule. Compare 224 and 448 resolutions. Use class-weighted loss or weighted sampling, never both by default. Run supervised baselines when budget permits. Run four KD cells: MobileNet and MobileViT crossed with logits-only and feature-plus-logits.

## Models

DINOv2 teacher supports frozen-backbone and final-two-block fine-tuning. Default fine-tuning rates are `1e-5` for backbone and `1e-3` for head. Students expose logits and one selected intermediate feature. Feature alignment uses a small projection only when dimensions differ. Exact MobileNet/MobileViT variants remain config values.

## Loss

`L = alpha * CE(student, label) + beta * T^2 * KL(student_logits/T, teacher_logits/T)`, with optional `+ gamma * feature_loss(normalize(project(student_feature)), normalize(teacher_feature))`. Record alpha, beta, gamma, temperature, feature layer, and normalization.

## Reporting

Store JSON/CSV metrics and plots per run, then aggregate mean and standard deviation across seeds. Recommendation separates quality winner, efficiency winner, and Pareto candidates; no single metric silently decides suitability.

## Kaggle operation

Notebook or CLI entrypoint detects accelerator, writes outputs under `/kaggle/working`, supports resume, and keeps dataset paths in config. Use mixed precision only when device supports it and record setting.

## Open decisions

Await dataset format, class count, image channels, intended device, latency target, DINOv2 checkpoint access, and preferred MobileNet/MobileViT variants before locking defaults.
