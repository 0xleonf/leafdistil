# Kaggle run

1. Enable Kaggle Internet. Dataset is configured as `raw` subset from Hugging Face.
2. Install dependencies:

```python
!pip install -q -r /kaggle/working/leafdistil/kaggle/requirements.txt
```

3. Run:

```python
!python /kaggle/working/leafdistil/kaggle/train.py --config /kaggle/working/leafdistil/kaggle/config.json
```

## Teacher workflow

Train DINOv2 once before student distillation:

```python
!python /kaggle/working/leafdistil/kaggle/train_teacher.py --config /kaggle/working/leafdistil/kaggle/config.json
```

This fine-tunes the final two DINOv2 blocks with class-weighted loss, stratified
5-fold validation, augmentation, 30-epoch maximum training, and early stopping.
It saves:

```text
/kaggle/working/leafdistil/teacher/teacher.pt
```

Fold metrics are saved in `teacher_cv.json`. Config supports `224` and `448`
resolution experiments by changing `image_size`.

Upload `teacher.pt` as a Kaggle dataset. Set `teacher_checkpoint` to its mounted
path, then run `train.py`. Reuse this teacher checkpoint across every student
and distillation method.

For a GitHub clone, replace paths with repository paths. Expected default layout:
`dataset/class_name/image.jpg`. For CSV input, CSV needs `path,label` columns.

Current dataset: `rajutester233/COLD_onion_leaf_disease_classification`.
It contains 815 raw images and 4 classes. `raw` is intentional: do not mix
`augmented` rows into validation, because near-duplicate augmentation can leak
information across splits.

Outputs: `benchmark.csv`, `benchmark.json`, and per-run `best.pt` plus `metrics.json`.
