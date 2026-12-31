"""Train DINOv2 teacher classifier on COLD raw subset.

Run after enabling Kaggle Internet:
  python train_teacher.py --config config.json
"""
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from datasets import load_dataset
from transformers import AutoModel
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False

class HFDataset(Dataset):
    def __init__(self, rows, transform): self.rows, self.transform = rows, transform
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        row=self.rows[i]; return self.transform(row["image"].convert("RGB")), int(row["label"])

class DinoTeacher(nn.Module):
    def __init__(self, name, classes, policy):
        super().__init__(); self.backbone=AutoModel.from_pretrained(name)
        self.head=nn.Linear(self.backbone.config.hidden_size, classes)
        for p in self.backbone.parameters(): p.requires_grad=False
        if policy == "last_two_blocks":
            for block in self.backbone.encoder.layer[-2:]:
                for p in block.parameters(): p.requires_grad=True
    def forward(self, x):
        f=self.backbone(pixel_values=x).last_hidden_state[:,0]
        return self.head(f)

def main(cfg):
    seed_all(cfg["seed"]); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds=load_dataset(cfg["dataset_id"],cfg.get("dataset_config","raw"),split=cfg.get("dataset_split","train"))
    classes=ds.features["label"].names; labels=np.array(ds["label"]); indices=np.arange(len(ds))
    out=Path(cfg["teacher_output_root"]); out.mkdir(parents=True,exist_ok=True)
    tf=transforms.Compose([transforms.Resize((cfg["image_size"],cfg["image_size"])),transforms.RandomHorizontalFlip(),transforms.RandomVerticalFlip(),transforms.RandomRotation(12),transforms.ColorJitter(.15,.15,.15,.05),transforms.RandomResizedCrop(cfg["image_size"],scale=(.85,1.0)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    ev=transforms.Compose([transforms.Resize((cfg["image_size"],cfg["image_size"])),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    splitter=StratifiedKFold(n_splits=cfg["folds"],shuffle=True,random_state=cfg["seed"]); fold_results=[]; splits=[]
    for fold,(tr,va) in enumerate(splitter.split(indices,labels)):
      train=DataLoader(HFDataset(ds.select(tr.tolist()),tf),batch_size=cfg["teacher_batch_size"],shuffle=True,num_workers=cfg["workers"],pin_memory=True)
      valid=DataLoader(HFDataset(ds.select(va.tolist()),ev),batch_size=cfg["teacher_batch_size"],shuffle=False,num_workers=cfg["workers"],pin_memory=True)
      model=DinoTeacher(cfg["teacher_name"],len(classes),cfg.get("teacher_freeze_policy","backbone")).to(device)
      counts=np.bincount(labels[tr],minlength=len(classes)); weights=torch.tensor(len(tr)/(len(classes)*np.maximum(counts,1)),dtype=torch.float32,device=device)
      opt=torch.optim.AdamW([{"params":[p for p in model.backbone.parameters() if p.requires_grad],"lr":cfg["teacher_backbone_lr"]},{"params":model.head.parameters(),"lr":cfg["teacher_head_lr"]}],weight_decay=cfg["weight_decay"])
      best=-1; stale=0
      for epoch in range(cfg["teacher_epochs"]):
        model.train()
        for x,y in train:
            opt.zero_grad(set_to_none=True); loss=nn.functional.cross_entropy(model(x.to(device)),y.to(device),weight=weights if cfg.get("class_weighted_loss") else None); loss.backward(); opt.step()
        model.eval(); ys=[]; ps=[]
        with torch.no_grad():
            for x,y in valid: ps.extend(model(x.to(device)).argmax(1).cpu().tolist()); ys.extend(y.tolist())
        acc=accuracy_score(ys,ps); f1=f1_score(ys,ps,average="macro",zero_division=0); print(f"fold={fold} epoch={epoch+1} accuracy={acc:.4f} macro_f1={f1:.4f}")
        if f1>best:
            best=f1; stale=0; torch.save({"teacher":model.state_dict(),"classes":classes,"config":cfg,"fold":fold,"val_accuracy":acc,"val_macro_f1":f1},out/f"teacher_fold{fold}.pt")
        else: stale+=1
        if stale>=cfg["patience"]: break
      fold_results.append({"fold":fold,"accuracy":acc,"macro_f1":best,"checkpoint":str(out/f"teacher_fold{fold}.pt")}); splits.append({"fold":fold,"train":tr.tolist(),"valid":va.tolist()})
    out=Path(cfg["teacher_output_root"]); out.mkdir(parents=True,exist_ok=True); json.dump(fold_results,open(out/"teacher_cv.json","w"),indent=2); json.dump(splits,open(out/"splits.json","w")); json.dump({str(i):str(out/f"teacher_fold{i}.pt") for i in range(cfg["folds"])},open(out/"folds.json","w"),indent=2)
    best=max(fold_results,key=lambda x:x["macro_f1"]); import shutil; shutil.copy(out/f"teacher_fold{best['fold']}.pt",out/"teacher.pt"); print(f"saved {out/'teacher.pt'}")

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--config",default="config.json"); a=p.parse_args(); main(json.load(open(a.config)))
