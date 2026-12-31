# Distillation Benchmark

## Purpose

Define fair comparison of MobileNet and MobileViT students distilled from DINOv2 for multi-class image classification.

## Requirements

### Requirement: Configurable Kaggle dataset input
System SHALL accept dataset root, train/validation/test split configuration, class mapping, image size, and loader settings through configuration rather than hard-coded dataset paths.

#### Scenario: Dataset supplied later
- **WHEN** user provides a Kaggle dataset with supported image-folder or manifest layout
- **THEN** system SHALL load it without changing model, distillation, or benchmark logic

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

#### Scenario: Frozen teacher baseline
- **WHEN** teacher training starts with freeze policy `backbone`
- **THEN** DINOv2 backbone parameters SHALL receive no gradients and only the target classifier SHALL update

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
