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
System SHALL support a frozen DINOv2 teacher and SHALL expose teacher checkpoint/model identifier, feature layer, preprocessing, and output dimension in configuration.

#### Scenario: Teacher inference
- **WHEN** training batch is processed
- **THEN** teacher parameters SHALL receive no gradients and teacher outputs SHALL be used only for configured distillation targets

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
