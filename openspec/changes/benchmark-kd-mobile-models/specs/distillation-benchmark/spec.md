# Distillation Benchmark

## Purpose

Define fair comparison of MobileNet and MobileViT students distilled from DINOv2 for multi-class image classification.

## Requirements

### Requirement: Kaggle run guide
The Kaggle guide SHALL give one ordered same-session sequence: enable GPU and Internet, clone the repository, install dependencies, train the teacher, then run the student comparison. It SHALL state that teacher checkpoints stay in `/kaggle/working/leafdistil/teacher` and SHALL NOT instruct the user to upload or move `.pt` files for that session.

#### Scenario: First notebook run
- **WHEN** a user follows the guide from a new Kaggle notebook
- **THEN** the documented commands SHALL produce `comparison.csv` and `comparison.md` without manual checkpoint placement

### Requirement: Configurable Kaggle dataset input
System SHALL accept dataset root, train/validation/test split configuration, class mapping, image size, and loader settings through configuration rather than hard-coded dataset paths.

#### Scenario: Dataset supplied later
- **WHEN** user provides a Kaggle dataset with supported image-folder or manifest layout
- **THEN** system SHALL load it without changing model, distillation, or benchmark logic

### Requirement: Stratified cross-validation
System SHALL support stratified 5-fold cross-validation for teacher and student evaluation. Each fold SHALL preserve class proportions as far as sample counts allow, use disjoint validation samples, and record fold-level and aggregate mean/std metrics.

#### Scenario: Rare class evaluation
- **WHEN** the dataset contains a class with 18 images
- **THEN** every fold SHALL expose validation results for that class when mathematically possible, and aggregate macro-F1 SHALL include fold variability

### Requirement: Controlled experiment matrix
System SHALL run MobileNet and MobileViT students across From Scratch, Logit KD, and Feature KD using identical data, seed, augmentation, optimizer budget, stopping rule, and evaluation protocol.

#### Scenario: Complete comparison
- **WHEN** benchmark starts
- **THEN** it SHALL produce six student conditions: MobileNet/from_scratch, MobileNet/logit_kd, MobileNet/feature_kd, MobileViT/from_scratch, MobileViT/logit_kd, and MobileViT/feature_kd

### Requirement: Fold-isolated teacher assignment
System SHALL require exactly five teacher checkpoints, one per validation fold. Teacher training SHALL save `teacher_foldN.pt` and fold indices under `/kaggle/working/leafdistil/teacher`. Student fold N SHALL load only that saved `teacher_foldN.pt` from the same directory by default, and SHALL reject missing, duplicated, or mismatched fold assignments.

#### Scenario: Leakage prevention
- **WHEN** student training runs fold N with Logit KD or Feature KD
- **THEN** it SHALL load `teacher_foldN.pt` only and SHALL not load checkpoints from other folds

### Requirement: Split identity
Teacher and student workflows SHALL use identical fold indices, random seed, class mapping, and preprocessing for each fold. Fold metadata SHALL include dataset identifier, subset, split, seed, train indices, validation indices, and checksum or equivalent identity.

#### Scenario: Split mismatch
- **WHEN** student fold metadata differs from teacher fold metadata
- **THEN** system SHALL stop before training with an actionable mismatch error

### Requirement: DINOv2 teacher
System SHALL support a DINOv2 teacher trained for the target multi-class dataset, and SHALL expose pretrained model identifier, teacher checkpoint, feature layer, preprocessing, output dimension, and freeze policy in configuration.

#### Scenario: Teacher checkpoint does not exist
- **WHEN** no target-task teacher checkpoint is configured
- **THEN** system SHALL provide a teacher-training workflow that loads pretrained DINOv2, adds a classifier for the dataset class count, trains on the training split, evaluates on the held-out split, and saves the best checkpoint

#### Scenario: Teacher checkpoint exists
- **WHEN** a valid target-task teacher checkpoint is configured
- **THEN** system SHALL load it once and reuse it unchanged across every student and distillation condition

### Requirement: Teacher training
Teacher-training workflow SHALL use the same dataset split, class mapping, image size, normalization, seed, and evaluation metrics as student experiments. It SHALL support frozen-backbone classifier training and record teacher validation accuracy, macro-F1, per-class metrics, checkpoint path, model identifier, and class mapping.

Teacher-training workflow SHALL support fine-tuning the final two DINOv2 transformer blocks with a separate backbone learning rate of `1e-5` and classifier learning rate of `1e-3`, while retaining frozen-backbone training as a baseline.

#### Scenario: Frozen teacher baseline
- **WHEN** teacher training starts with freeze policy `backbone`
- **THEN** DINOv2 backbone parameters SHALL receive no gradients and only the target classifier SHALL update

#### Scenario: Partial fine-tuning
- **WHEN** freeze policy `last_two_blocks` is selected
- **THEN** only the final two DINOv2 blocks and classifier SHALL receive gradients, with separate configured learning rates

#### Scenario: Teacher quality gate
- **WHEN** teacher training completes
- **THEN** system SHALL report teacher metrics before student distillation and SHALL prevent accidental use of an absent or incompatible checkpoint

#### Scenario: Teacher inference
- **WHEN** training batch is processed
- **THEN** teacher parameters SHALL receive no gradients and teacher outputs SHALL be used only for configured distillation targets

### Requirement: Teacher checkpoint contract
Saved teacher checkpoint SHALL contain model state, pretrained model identifier, class names and ordering, input preprocessing, feature dimension, training configuration, seed, and validation metrics. Student workflow SHALL validate class count and class ordering before loading it. Student loading SHALL accept backbone weights saved under either `backbone.` or `net.` without retraining.

#### Scenario: Incompatible checkpoint
- **WHEN** checkpoint class mapping differs from dataset class mapping
- **THEN** system SHALL fail before training with an actionable compatibility error

### Requirement: Distillation losses
Student logits SHALL come from the architecture's own classification head, and student features used for Feature KD SHALL be that head's input. Logit KD SHALL combine supervised cross-entropy with temperature-scaled softened teacher/student logits. Feature KD SHALL align projected teacher CLS features and student final features using configurable MSE or cosine loss, with supervised cross-entropy and the single configured positive logit temperature. Logit KD temperature SHALL support values 8, 12, and 20. Feature KD SHALL NOT receive a null temperature.

#### Scenario: Variant selection
- **WHEN** user selects logits-only
- **THEN** no feature alignment loss SHALL affect optimization
- **WHEN** user selects feature-plus-logits
- **THEN** feature loss weight, layer, projection, and normalization SHALL be recorded in run metadata

#### Scenario: High-temperature logit KD
- **WHEN** temperature sweep is enabled
- **THEN** system SHALL run and report T=8, T=12, and T=20 without changing fold assignments or student training budgets

### Requirement: Teacher inference safety
For every KD batch, teacher SHALL be in evaluation mode, teacher parameters SHALL be frozen, and teacher forward passes SHALL execute inside `torch.no_grad()`.

#### Scenario: KD training batch
- **WHEN** student processes a KD batch
- **THEN** teacher SHALL produce targets without gradients or optimizer updates

### Requirement: Imbalance handling
Training SHALL support class-weighted cross-entropy and weighted sampling as configurable alternatives. Evaluation SHALL retain unweighted accuracy and macro-F1.

#### Scenario: Rare purple-blotch class
- **WHEN** weighted training is enabled
- **THEN** rare-class samples SHALL receive higher training probability or loss weight without changing validation/test distribution

### Requirement: Training augmentation
Training transforms SHALL support horizontal and vertical flips, small rotations, brightness/contrast or equivalent lighting changes, and light random cropping. Validation transforms SHALL exclude random augmentation.

#### Scenario: Symptom preservation
- **WHEN** random crop is enabled
- **THEN** crop scale SHALL remain configurable and conservative enough to avoid routinely removing disease symptoms

### Requirement: Training budget and stopping
Teacher and student workflows SHALL default to 30 epochs and support early stopping when validation macro-F1 fails to improve for 5–7 epochs. Best checkpoints SHALL be selected by validation macro-F1.

#### Scenario: No improvement
- **WHEN** macro-F1 does not improve for configured patience
- **THEN** training SHALL stop and retain the best checkpoint and epoch metadata

### Requirement: Student logging and checkpoints
Every fold and scenario SHALL record train/validation loss, accuracy, macro-F1, per-class F1, epoch, learning rate, and best epoch. System SHALL save best student checkpoint selected by validation macro-F1.

### Requirement: Comparable report artifact
System SHALL generate one machine-readable and one human-readable comparison report containing one row per model, scenario, fold, and KD temperature. Report SHALL include mean ± standard deviation for macro-F1 and accuracy, per-class F1 summaries, best epoch, convergence metrics, parameters, latency, and memory.

#### Scenario: No log inspection
- **WHEN** all folds finish
- **THEN** user SHALL identify every MobileNet/MobileViT scenario and aggregate result from `comparison.csv` and `comparison.md` without reading training logs

### Requirement: Statistical comparison
System SHALL perform paired statistical tests across the same five folds for Scratch versus each KD method and Logit KD versus Feature KD, using paired t-test or Wilcoxon signed-rank test. Report SHALL include test name, metric, sample count, statistic, p-value, and significance decision at alpha 0.05.

#### Scenario: Significance result
- **WHEN** five paired fold scores exist
- **THEN** report SHALL include p-values and SHALL not label gains statistically significant when p-value is at least 0.05

### Requirement: Resolution comparison
System SHALL support 224×224 and 448×448 input resolutions as separate reproducible benchmark configurations, recording resolution and resource metrics for every run.

#### Scenario: Small symptoms
- **WHEN** 448×448 is selected
- **THEN** model preprocessing, memory, latency, and throughput measurements SHALL use 448×448 consistently

### Requirement: Fair evaluation
System SHALL evaluate every run on identical held-out data and report accuracy, macro-F1, per-class metrics, confusion matrix, cross-entropy, and parameter count.

#### Scenario: Imbalanced classes
- **WHEN** class frequencies differ
- **THEN** macro-F1 and per-class metrics SHALL remain available beside accuracy

### Requirement: Deployment benchmarking
System SHALL measure checkpoint size, trainable parameters, inference latency, throughput, and peak memory using documented device, batch size, warmup, and repetition settings.

#### Scenario: Model selection
- **WHEN** all configured runs finish
- **THEN** report SHALL rank candidates using accuracy-quality and deployment metrics without hiding raw measurements

### Requirement: Reproducibility and failure safety
System SHALL save configuration, seed, environment summary, class mapping, best checkpoint, final checkpoint, metrics, and plots per run; failed runs SHALL report actionable errors without overwriting completed runs.

#### Scenario: Resume
- **WHEN** Kaggle session stops after checkpoint save
- **THEN** run SHALL support resume from its recorded checkpoint and preserve prior metrics
