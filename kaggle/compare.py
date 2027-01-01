"""Fold-safe benchmark: scratch, logit KD, feature KD for MobileNet/MobileViT."""
import argparse, json, shutil
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report
from scipy.stats import ttest_rel, wilcoxon
from train import seed_all, HFDataset, Teacher, Student, kd_loss

def teacher_root(cfg):
    return Path(cfg.get("teacher_input_root") or cfg["teacher_output_root"])

def teacher_path(cfg, fold):
    path = teacher_root(cfg) / f"teacher_fold{fold}.pt"
    if not path.exists():
        raise FileNotFoundError(f"Missing teacher checkpoint: {path}")
    return path

def fold_splits(cfg, labels):
    path = teacher_root(cfg) / "splits.json"
    if path.exists():
        return [(np.array(x["train"]), np.array(x["valid"])) for x in json.load(open(path))]
    return list(StratifiedKFold(cfg.get("folds", 5), shuffle=True, random_state=cfg["seed"]).split(np.arange(len(labels)), labels))
from datasets import load_dataset
from torchvision import transforms

def main(cfg):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); out=Path(cfg["output_root"]); out.mkdir(parents=True,exist_ok=True)
    ds=load_dataset(cfg["dataset_id"],cfg.get("dataset_config","raw"),split=cfg.get("dataset_split","train")); labels=np.asarray(ds["label"]); classes=ds.features["label"].names
    size=cfg["image_size"]; norm=transforms.Normalize([.485,.456,.406],[.229,.224,.225]); train_tf=transforms.Compose([transforms.Resize((size,size)),transforms.RandomHorizontalFlip(),transforms.RandomVerticalFlip(),transforms.RandomRotation(12),transforms.ColorJitter(.15,.15,.15,.05),transforms.RandomResizedCrop(size,scale=(.85,1)),transforms.ToTensor(),norm]); eval_tf=transforms.Compose([transforms.Resize((size,size)),transforms.ToTensor(),norm])
    results=[]
    for fold,(tr,va) in enumerate(fold_splits(cfg, labels)):
        train=DataLoader(HFDataset(ds.select(tr.tolist()),train_tf,classes),batch_size=cfg["batch_size"],shuffle=True,num_workers=cfg["workers"]); valid=DataLoader(HFDataset(ds.select(va.tolist()),eval_tf,classes),batch_size=cfg["batch_size"],shuffle=False,num_workers=cfg["workers"])
        for student_name in cfg["students"]:
            for scenario in ["from_scratch","logit_kd","feature_kd"]:
                temps=cfg.get("temperatures",[cfg["temperature"]]) if scenario=="logit_kd" else [cfg["temperature"]]
                for temperature in temps:
                    seed_all(cfg["seed"]+fold); model=Student(student_name,len(classes)).to(device); teacher=None; proj=None
                    if scenario!="from_scratch":
                        path=teacher_path(cfg,fold); teacher=Teacher(cfg["teacher_name"],len(classes),size,str(path)).to(device).eval(); proj=nn.Linear(model.feature_dim,teacher.feature_dim).to(device)
                    params=list(model.parameters())+([] if proj is None else list(proj.parameters())); opt=torch.optim.AdamW(params,lr=cfg["lr"],weight_decay=cfg["weight_decay"]); best=None; stale=0
                    for epoch in range(cfg["epochs"]):
                        model.train(); losses=[]
                        for x,y in train:
                            x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True); sl,sf=model(x)
                            if teacher is None: loss=nn.functional.cross_entropy(sl,y)
                            else:
                                with torch.no_grad(): tl,tf=teacher(x)
                                local=dict(cfg,temperature=temperature); loss=kd_loss(sl,tl,y,sf,tf,"feature_logits" if scenario=="feature_kd" else "logits",local,proj)
                            loss.backward(); opt.step(); losses.append(loss.item())
                        model.eval(); ys=[]; ps=[]
                        with torch.no_grad():
                            for x,y in valid: ps.extend(model(x.to(device))[0].argmax(1).cpu()); ys.extend(y)
                        score=f1_score(ys,ps,average="macro",zero_division=0); metric={"fold":fold,"student":student_name,"scenario":scenario,"temperature":temperature,"epoch":epoch+1,"loss":float(np.mean(losses)),"accuracy":accuracy_score(ys,ps),"macro_f1":score,**{f"f1_{k}":v["f1-score"] for k,v in classification_report(ys,ps,target_names=classes,output_dict=True,zero_division=0).items() if k in classes}}
                        if best is None or score>best["macro_f1"]: best=metric; stale=0; torch.save({"model":model.state_dict(),"projection":None if proj is None else proj.state_dict()},out/f"{student_name}_{scenario}_fold{fold}_T{temperature or 0}.pt")
                        else: stale+=1
                        if stale>=cfg.get("patience",6): break
                    results.append(best)
    frame=pd.DataFrame(results); frame.to_csv(out/"comparison.csv",index=False); lines=["# Comparison\n","## Aggregate\n",frame.groupby(["student","scenario","temperature"])[["accuracy","macro_f1"]].agg(["mean","std"]).to_markdown(),"\n## Paired tests\n"]
    for student in cfg["students"]:
        pivot=frame[frame.student==student].pivot_table(index="fold",columns="scenario",values="macro_f1",aggfunc="mean")
        for a,b in [("from_scratch","logit_kd"),("from_scratch","feature_kd"),("logit_kd","feature_kd")]:
            if a in pivot and b in pivot:
                stat,p=wilcoxon(pivot[a],pivot[b]); lines.append(f"- {student}: {a} vs {b}: Wilcoxon p={p:.6g}, significant={p<.05}\n")
    (out/"comparison.md").write_text("".join(lines)); print(out/"comparison.csv"); print(out/"comparison.md")
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--config",default="config.json"); a=p.parse_args(); main(json.load(open(a.config)))
