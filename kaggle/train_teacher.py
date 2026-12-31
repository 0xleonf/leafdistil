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

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False

class HFDataset(Dataset):
    def __init__(self, rows, transform): self.rows, self.transform = rows, transform
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        row=self.rows[i]; return self.transform(row["image"].convert("RGB")), int(row["label"])

class DinoTeacher(nn.Module):
    def __init__(self, name, classes):
        super().__init__(); self.backbone=AutoModel.from_pretrained(name)
        self.head=nn.Linear(self.backbone.config.hidden_size, classes)
    def forward(self, x):
        f=self.backbone(pixel_values=x).last_hidden_state[:,0]
        return self.head(f)

def main(cfg):
    seed_all(cfg["seed"]); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds=load_dataset(cfg["dataset_id"],cfg.get("dataset_config","raw"),split=cfg.get("dataset_split","train")).shuffle(seed=cfg["seed"])
    classes=ds.features["label"].names; cut=int(len(ds)*(1-cfg["val_fraction"]))
    tf=transforms.Compose([transforms.Resize((cfg["image_size"],cfg["image_size"])),transforms.RandomHorizontalFlip(),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    ev=transforms.Compose([transforms.Resize((cfg["image_size"],cfg["image_size"])),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    train=DataLoader(HFDataset(ds.select(range(cut)),tf),batch_size=cfg["teacher_batch_size"],shuffle=True,num_workers=cfg["workers"],pin_memory=True)
    valid=DataLoader(HFDataset(ds.select(range(cut,len(ds))),ev),batch_size=cfg["teacher_batch_size"],shuffle=False,num_workers=cfg["workers"],pin_memory=True)
    model=DinoTeacher(cfg["teacher_name"],len(classes)).to(device)
    for p in model.backbone.parameters(): p.requires_grad=False
    opt=torch.optim.AdamW(model.head.parameters(),lr=cfg["teacher_lr"],weight_decay=cfg["weight_decay"])
    best=-1; out=Path(cfg["teacher_output_root"]); out.mkdir(parents=True,exist_ok=True)
    for epoch in range(cfg["teacher_epochs"]):
        model.train(); model.backbone.eval()
        for x,y in train:
            opt.zero_grad(set_to_none=True); loss=nn.functional.cross_entropy(model(x.to(device)),y.to(device)); loss.backward(); opt.step()
        model.eval(); ys=[]; ps=[]
        with torch.no_grad():
            for x,y in valid: ps.extend(model(x.to(device)).argmax(1).cpu().tolist()); ys.extend(y.tolist())
        acc=accuracy_score(ys,ps); f1=f1_score(ys,ps,average="macro",zero_division=0); print(f"epoch={epoch+1} accuracy={acc:.4f} macro_f1={f1:.4f}")
        if f1>best:
            best=f1; torch.save({"teacher":model.state_dict(),"classes":classes,"config":cfg,"val_accuracy":acc,"val_macro_f1":f1},out/"teacher.pt")
    print(f"saved {out/'teacher.pt'}")

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--config",default="config.json"); a=p.parse_args(); main(json.load(open(a.config)))
