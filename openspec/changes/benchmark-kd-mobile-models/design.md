# Design

## Scope

Greenfield Kaggle-first PyTorch benchmark. Dataset adapter supports image folders and manifests; exact adapter fields remain configurable until dataset arrives.

## Experiment matrix

Use stratified 5-fold cross-validation, with exactly one teacher checkpoint assigned to each fold. Save `teacher_foldN.pt`, `splits.json`, and checkpoint path manifest under `/kaggle/working/leafdistil/teacher`. Distillation reads that same directory through `teacher_output_root`; no manual checkpoint move or Kaggle dataset upload is required inside one session. Compare six cells: MobileNet and MobileViT crossed with From Scratch, Logit KD, and Feature KD. Keep fold indices, preprocessing, seed, and training budget identical. Compare 224 and 448 resolutions. Use class-weighted loss or weighted sampling, never both by default. Sweep logit temperature 8, 12, and 20.

## Models

DINOv2 teacher supports frozen-backbone and final-two-block fine-tuning. Default fine-tuning rates are `1e-5` for backbone and `1e-3` for head. Students expose logits and the pre-classifier features produced by each timm model's own `forward_head`. Do not replace that head with manual global pooling. Feature KD uses a projection plus MSE or cosine alignment. Teacher stays eval/no-grad during KD. Exact MobileNet/MobileViT variants remain config values.

## Loss

`L = alpha * CE(student, label) + beta * T^2 * KL(student_logits/T, teacher_logits/T)`, with optional `+ gamma * feature_loss(normalize(project(student_feature)), normalize(teacher_feature))`. Record alpha, beta, gamma, temperature, feature layer, and normalization.

## Reporting

Store JSON/CSV metrics and plots per run, then generate `comparison.csv` and `comparison.md` with fold rows, aggregate mean/std, per-class F1, convergence, and resource metrics. Run paired t-test or Wilcoxon tests on identical fold scores. Recommendation separates quality winner, efficiency winner, and Pareto candidates; no single metric silently decides suitability.

## Kaggle operation

Kaggle guide is one notebook sequence: clone, install, `train_teacher.py`, then `compare.py`. Teacher artifacts and student reports stay under `/kaggle/working/leafdistil`. Do not document a checkpoint upload step for the same session.

## Open decisions

Await dataset format, class count, image channels, intended device, latency target, DINOv2 checkpoint access, and preferred MobileNet/MobileViT variants before locking defaults.
