# Kaggle run

Use one notebook. Enable **GPU** and **Internet**. Teacher checkpoints stay in `/kaggle/working`. Do not upload or move `.pt` files.

Dataset: `rajutester233/COLD_onion_leaf_disease_classification`, subset `raw`, 815 images, 4 classes. Do not use `augmented`.

## 1. Clone

```python
!git clone https://github.com/0xleonf/leafdistil.git /kaggle/working/leafdistil
%cd /kaggle/working/leafdistil
```

## 2. Install

```python
!pip install -q -r kaggle/requirements.txt
```

## 3. Train teacher

```python
!python kaggle/train_teacher.py --config kaggle/config.json
```

Writes:

```text
/kaggle/working/leafdistil/teacher/teacher_fold0.pt
/kaggle/working/leafdistil/teacher/teacher_fold1.pt
/kaggle/working/leafdistil/teacher/teacher_fold2.pt
/kaggle/working/leafdistil/teacher/teacher_fold3.pt
/kaggle/working/leafdistil/teacher/teacher_fold4.pt
/kaggle/working/leafdistil/teacher/splits.json
/kaggle/working/leafdistil/teacher/teacher_cv.json
```

Check files before students:

```python
from pathlib import Path
print(sorted(p.name for p in Path("/kaggle/working/leafdistil/teacher").glob("*")))
```

## 4. Compare students

```python
!python kaggle/compare.py --config kaggle/config.json
```

Compares MobileNet and MobileViT across From Scratch, Logit KD (`T=8,12,20`), and Feature KD. Fold N uses only `teacher_foldN.pt`.

## 5. Read results

```python
import pandas as pd
pd.read_csv("/kaggle/working/leafdistil/comparison.csv")
```

Human summary:

```text
/kaggle/working/leafdistil/comparison.md
```

## If the notebook restarts

`/kaggle/working` is cleared. Clone, install, and train the teacher again before `compare.py`.
