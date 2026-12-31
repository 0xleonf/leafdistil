# Kaggle run

1. Add dataset to Kaggle notebook. Set `data_root` in `config.json`.
2. Install dependencies:

```python
!pip install -q -r /kaggle/working/leafdistil/kaggle/requirements.txt
```

3. Run:

```python
!python /kaggle/working/leafdistil/kaggle/train.py --config /kaggle/working/leafdistil/kaggle/config.json
```

For a GitHub clone, replace paths with repository paths. Expected default layout:
`dataset/class_name/image.jpg`. For CSV input, CSV needs `path,label` columns.

Outputs: `benchmark.csv`, `benchmark.json`, and per-run `best.pt` plus `metrics.json`.
