# Distillation Benchmark

## Purpose

Define fair comparison of MobileNet and MobileViT students distilled from DINOv2 for multi-class image classification.

## Requirements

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
System SHALL run MobileNet and MobileViT students across logits-only and feature-plus-logits distillation using identical data, seed, augmentation, optimizer budget, stopping rule, and evaluation protocol.

#### Scenario: Complete comparison
- **WHEN** benchmark starts
- **THEN** it SHALL produce four student conditions: MobileNet/logits, MobileNet/feature-plus-logits, MobileViT/logits, and MobileViT/feature-plus-logits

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
Saved teacher checkpoint SHALL contain model state, pretrained model identifier, class names and ordering, input preprocessing, feature dimension, training configuration, seed, and validation metrics. Student workflow SHALL validate class count and class ordering before loading it.

#### Scenario: Incompatible checkpoint
- **WHEN** checkpoint class mapping differs from dataset class mapping
- **THEN** system SHALL fail before training with an actionable compatibility error

### Requirement: Distillation losses
Logits-only SHALL combine supervised cross-entropy with temperature-scaled softened teacher/student logits. Feature-plus-logits SHALL add a configured feature alignment loss after projection when feature dimensions differ.

#### Scenario: Variant selection
- **WHEN** user selects logits-only
- **THEN** no feature alignment loss SHALL affect optimization
- **WHEN** user selects feature-plus-logits
- **THEN** feature loss weight, layer, projection, and normalization SHALL be recorded in run metadata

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
