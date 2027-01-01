"""Kaggle entrypoint. Run: python train.py --config config.json

Expected data layout: data_root/{class_a,class_b,...}/*.jpg
Manifest support: set data_root to CSV with columns path,label.
"""
import argparse, copy, json, os, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
import timm
from datasets import load_dataset
from transformers import AutoImageProcessor, AutoModel
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

class ManifestDataset(Dataset):
    def __init__(self, csv, root, transform):
        from PIL import Image
        self.df = pd.read_csv(csv); self.root = Path(root); self.transform = transform; self.Image = Image
        labels = sorted(self.df.label.unique()); self.class_to_idx = {x:i for i,x in enumerate(labels)}
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]; image = self.Image.open(self.root / str(r.path)).convert("RGB")
        return self.transform(image), self.class_to_idx[r.label]

class HFDataset(Dataset):
    def __init__(self, rows, transform, labels):
        self.rows, self.transform, self.labels = rows, transform, labels
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        row = self.rows[i]; image = row["image"].convert("RGB")
        return self.transform(image), int(row["label"] if isinstance(row["label"], (int, np.integer)) else self.labels[row["label"]])

def loaders(cfg, seed):
    root = Path(cfg["data_root"]); size = cfg["image_size"]
    train_tf = transforms.Compose([transforms.Resize((size,size)), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    eval_tf = transforms.Compose([transforms.Resize((size,size)), transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    if cfg.get("dataset_source") == "huggingface":
        ds = load_dataset(cfg["dataset_id"], cfg.get("dataset_config"), split=cfg.get("dataset_split", "train"))
        label_feature = ds.features["label"]
        classes = list(label_feature.names) if hasattr(label_feature, "names") else sorted(set(ds["label"]))
        ds = ds.shuffle(seed=seed); cut = int(len(ds) * (1-cfg["val_fraction"]))
        train = HFDataset(ds.select(range(cut)), train_tf, classes)
        valid = HFDataset(ds.select(range(cut, len(ds))), eval_tf, classes)
    elif root.is_file():
        base = ManifestDataset(root, root.parent, train_tf); ev = ManifestDataset(root, root.parent, eval_tf)
        n = len(base); g = torch.Generator().manual_seed(seed); indices = torch.randperm(n, generator=g).tolist()
        cut = int(n * (1-cfg["val_fraction"])); tr, va = indices[:cut], indices[cut:]
        train, valid = Subset(base,tr), Subset(ev,va); classes = list(base.class_to_idx)
    else:
        base = datasets.ImageFolder(root, train_tf); ev = datasets.ImageFolder(root, eval_tf); n=len(base)
        g=torch.Generator().manual_seed(seed); indices=torch.randperm(n,generator=g).tolist(); cut=int(n*(1-cfg["val_fraction"]))
        train, valid = Subset(base,indices[:cut]), Subset(ev,indices[cut:]); classes=base.classes
    kw=dict(batch_size=cfg["batch_size"], num_workers=cfg["workers"], pin_memory=torch.cuda.is_available())
    return DataLoader(train,shuffle=True,**kw), DataLoader(valid,shuffle=False,**kw), classes

class Teacher(nn.Module):
    def __init__(self, name, n_classes, image_size, checkpoint=""):
        super().__init__(); self.processor=AutoImageProcessor.from_pretrained(name); self.net=AutoModel.from_pretrained(name)
        dim=self.net.config.hidden_size; self.head=nn.Linear(dim,n_classes); self.feature_dim=dim; self.image_size=image_size
        if checkpoint:
            state=torch.load(checkpoint,map_location="cpu"); weights=state["teacher"] if isinstance(state, dict) and "teacher" in state else state
            weights={(k.replace("backbone.","net.",1) if k.startswith("backbone.") else k):v for k,v in weights.items()}
            self.load_state_dict(weights)
        elif n_classes:
            raise ValueError("Set teacher_checkpoint to a DINOv2 classifier checkpoint; random teacher logits are invalid.")
        for p in self.net.parameters(): p.requires_grad=False
    def forward(self,x):
        # DINOv2 accepts normalized tensors; processor is intentionally bypassed for batch speed.
        y=self.net(pixel_values=x); f=y.last_hidden_state[:,0]; return self.head(f), f

class Student(nn.Module):
    def __init__(self,name,n_classes):
        super().__init__(); self.net=timm.create_model(name,pretrained=True,num_classes=n_classes)
        self.feature_dim=self.net.get_classifier().in_features
    def forward(self,x):
        pre=self.net.forward_head(self.net.forward_features(x), pre_logits=True)
        if pre.ndim>2: pre=pre.flatten(1)
        return self.net.get_classifier()(pre), pre

def kd_loss(sl,tl,y,sf,tf,method,cfg,proj):
    ce=nn.functional.cross_entropy(sl,y); T=cfg["temperature"]
    kd=nn.functional.kl_div(nn.functional.log_softmax(sl/T,1),nn.functional.softmax(tl/T,1),reduction="batchmean")*T*T
    loss=cfg["alpha_ce"]*ce+cfg["beta_kd"]*kd
    if method=="feature_logits": loss += cfg["gamma_feature"]*nn.functional.mse_loss(nn.functional.normalize(proj(sf),dim=1),nn.functional.normalize(tf,dim=1))
    return loss

@torch.no_grad()
def evaluate(model, loader, device, classes):
    model.eval(); ys=[]; ps=[]; total=0.; count=0
    for x,y in loader:
        out,_=model(x.to(device)); total += nn.functional.cross_entropy(out,y.to(device),reduction="sum").item(); count += len(y); ys += y.tolist(); ps += out.argmax(1).cpu().tolist()
    return {"loss":total/count,"accuracy":accuracy_score(ys,ps),"macro_f1":f1_score(ys,ps,average="macro",zero_division=0),"confusion_matrix":confusion_matrix(ys,ps).tolist(),"per_class":classification_report(ys,ps,target_names=classes,output_dict=True,zero_division=0)}

def benchmark(model, size, cfg, device):
    model.eval(); x=torch.randn(cfg["latency_batch_size"],3,size,size,device=device)
    for _ in range(cfg["latency_warmup"]): model(x)
    if device.type=="cuda": torch.cuda.synchronize()
    t=time.perf_counter()
    for _ in range(cfg["latency_repeats"]): model(x)
    if device.type=="cuda": torch.cuda.synchronize()
    return {"latency_ms":(time.perf_counter()-t)*1000/cfg["latency_repeats"],"parameters":sum(p.numel() for p in model.parameters()),"peak_memory_mb":torch.cuda.max_memory_allocated()/2**20 if device.type=="cuda" else 0}

def main(cfg):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); out=Path(cfg["output_root"]); out.mkdir(parents=True,exist_ok=True)
    all_results=[]
    for seed in cfg["seeds"]:
        seed_all(seed); train,valid,classes=loaders(cfg,seed); teacher=Teacher(cfg["teacher_name"],len(classes),cfg["image_size"],cfg.get("teacher_checkpoint","")).to(device).eval()
        for student_name in cfg["students"]:
            for method in cfg["methods"]:
                run=out/f"{student_name}_{method}_seed{seed}"; run.mkdir(exist_ok=True)
                model=Student(student_name,len(classes)).to(device); proj=nn.Linear(model.feature_dim,teacher.feature_dim).to(device)
                opt=torch.optim.AdamW(list(model.parameters())+list(proj.parameters()),lr=cfg["lr"],weight_decay=cfg["weight_decay"]); scaler=torch.amp.GradScaler("cuda",enabled=cfg["amp"] and device.type=="cuda"); best=None
                for epoch in range(cfg["epochs"]):
                    model.train()
                    for x,y in train:
                        x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True)
                        with torch.no_grad(): tl,tf=teacher(x)
                        with torch.autocast(device_type=device.type,enabled=cfg["amp"] and device.type=="cuda"): sl,sf=model(x); loss=kd_loss(sl,tl,y,sf,tf,method,cfg,proj)
                        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                    metrics=evaluate(model,valid,device,classes); metrics["epoch"]=epoch
                    if best is None or metrics["macro_f1"]>best["macro_f1"]: best=metrics; torch.save({"model":model.state_dict(),"projection":proj.state_dict(),"config":cfg},run/"best.pt")
                result={"student":student_name,"method":method,"seed":seed,**best,**benchmark(model,cfg["image_size"],cfg,device)}; all_results.append(result); json.dump(result,open(run/"metrics.json","w"),indent=2)
    pd.DataFrame(all_results).to_csv(out/"benchmark.csv",index=False); json.dump(all_results,open(out/"benchmark.json","w"),indent=2)

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="config.json"); args=ap.parse_args(); main(json.load(open(args.config)))
