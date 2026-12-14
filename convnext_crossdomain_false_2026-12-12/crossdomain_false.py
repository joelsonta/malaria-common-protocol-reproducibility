#!/usr/bin/env python3
"""Frozen-checkpoint cross-domain evaluation and paired analysis; no training."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "convnext_common_midbudgets_2026-12-02"
RELEASE = ROOT / "malaria_ssl_budget_matched_reproducibility-v1.0.0"
RESNET = ROOT / "resnet18_fixmatch_sham_v1.0.0"
PROTOCOL = SOURCE / "PROTOCOL_2026-12-02.md"
PROTOCOL_SHA = "d007cc0bcdb7ce06127dd34cd84c85b4194d47deab198c11445aae52607d6c3d"
OUT = HERE / "results"
SEEDS = (42, 2024, 123, 314, 7)
DATASETS = ("iml", "nih", "bbbc041", "plasmocount")
BUDGETS = (3, 5, 7)
ARMS = ("fixmatch", "sham")
METRICS = ("auc", "ap", "f1_zeroshot", "f1_recal")
SPECIES = {"iml":"vivax", "bbbc041":"vivax", "nih":"falciparum", "plasmocount":"falciparum"}
FIELDS = ("image_id","image_relpath","source_image_id","target_dataset","target_split","label",
          "prob_infected","source_dataset","target","budget_pct","seed","regime",
          "checkpoint_sha256","source_threshold","source_validation_id",
          "source_validation_ids_sha256","source_validation_split_sha256",
          "source_validation_prediction_sha256","protocol_sha256","code_sha256")


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=path.parent,
                                     prefix=path.name+".",suffix=".part",delete=False) as f:
        json.dump(value,f,indent=2,ensure_ascii=False);f.write("\n");tmp=Path(f.name)
    try:os.replace(tmp,path)
    finally:tmp.unlink(missing_ok=True)


def atomic_csv_gz(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="wb",dir=path.parent,
                                     prefix=path.name+".",suffix=".part",delete=False) as f:
        tmp=Path(f.name)
    try:
        with gzip.open(tmp,"wt",encoding="utf-8",newline="",compresslevel=6) as f:
            writer=csv.DictWriter(f,fieldnames=FIELDS);writer.writeheader();writer.writerows(rows)
        os.replace(tmp,path)
    finally:tmp.unlink(missing_ok=True)


def source_image_id(row: dict) -> str:
    value=row.get("source_image")
    if value and str(value).lower()!="nan":return str(value)
    match=re.fullmatch(r"(.+)_cell_\d+_(?:healthy|infected)\.jpg",str(row["filename"]))
    if match:return match.group(1)
    raise ValueError(f"Missing source-image identifier: {row['filename']}")


def threshold_f1max(labels: np.ndarray, probs: np.ndarray) -> float:
    prec,rec,thr=precision_recall_curve(labels,probs)
    if not len(thr):return 0.5
    f=np.divide(2*prec[:-1]*rec[:-1],prec[:-1]+rec[:-1],
                out=np.zeros(len(thr)),where=(prec[:-1]+rec[:-1])>0)
    return float(thr[np.argmax(f)])


def split_contract(seed: int, dataset: str) -> dict:
    import pandas as pd
    gz=RELEASE/"data"/"splits"/f"seed{seed}"/dataset/"annotations.csv.gz"
    with gzip.open(gz,"rb") as f:raw=f.read()
    staged=RESNET/"workspaces"/f"seed{seed}"/"data_processed"/dataset/"annotations.csv"
    if staged.read_bytes()!=raw:
        raise ValueError(f"Staged split differs from v1.0.0: {seed}/{dataset}")
    frame=pd.read_csv(staged)
    out={split:frame[(frame["split"]==split)&(frame["label"].isin([0,1]))].copy()
         for split in ("val","test")}
    for split in ("val","test"):
        part=out[split]
        if len(part)==0 or part["filename"].isna().any() or part["filename"].duplicated().any():
            raise ValueError(f"Missing/duplicate target IDs: seed{seed}/{dataset}/{split}")
        out[split+"_ids"]={f"{dataset}:{name}" for name in part["filename"]}
    if out["val_ids"] & out["test_ids"]:
        raise ValueError(f"Validation/test image overlap: {seed}/{dataset}")
    out["split_sha256"]=hashlib.sha256(raw).hexdigest()
    out["val_ids_sha256"]=hashlib.sha256("\n".join(out["val"]["filename"]).encode()).hexdigest()
    return out


def pair_dir(seed: int, source: str, budget: int) -> Path:
    return SOURCE/"pairs"/f"seed{seed}"/f"{source}_{budget}pct"


def score_path(seed: int, source: str, target: str, budget: int, arm: str) -> Path:
    return OUT/"scores"/f"seed{seed}"/arm/f"{source}_to_{target}_{budget}pct.csv.gz"


def existing_score_valid(path: Path, info: dict, target_contract: dict, code_sha: str) -> bool:
    meta_path=path.with_suffix(".json")
    if not path.is_file() or not meta_path.is_file():return False
    try:
        meta=json.loads(meta_path.read_text())
        if meta["checkpoint_sha256"]!=info["checkpoint_sha256"] \
           or meta["source_threshold"]!=info["threshold"] \
           or meta["source_validation_prediction_sha256"]!=info["source_validation_prediction_sha256"] \
           or meta["target_split_sha256"]!=target_contract["split_sha256"] \
           or meta["protocol_sha256"]!=PROTOCOL_SHA or meta["code_sha256"]!=code_sha \
           or meta["tta_views"]!=11 or meta.get("cudnn_benchmark") is not False:
            return False
        with gzip.open(path,"rt",encoding="utf-8",newline="") as f:
            reader=csv.DictReader(f)
            if tuple(reader.fieldnames or ())!=FIELDS:return False
            rows=list(reader)
        expected={(split,f"{meta['target']}:{r['filename']}"):int(r["label"])
                  for split in ("val","test") for r in target_contract[split].to_dict("records")}
        found={(r["target_split"],r["image_id"]):int(r["label"]) for r in rows}
        return len(found)==len(rows) and found==expected and all(
            r["checkpoint_sha256"]==info["checkpoint_sha256"] and math.isfinite(float(r["prob_infected"]))
            and 0<=float(r["prob_infected"])<=1 for r in rows)
    except Exception:return False


def source_info(seed: int, source: str, budget: int, arm: str, contract: dict) -> dict:
    run=pair_dir(seed,source,budget)/"runs"/arm
    summary=json.loads((run/"run_summary.json").read_text())
    checkpoint=run/"best_model.pt"
    checkpoint_sha=sha(checkpoint)
    if summary["checkpoint_sha256"]!=checkpoint_sha or summary["protocol_sha256"]!=PROTOCOL_SHA \
       or summary["phase1_actual_adam_steps"]!=5*math.ceil(summary["n_labeled"]/16) \
       or summary["phase2_actual_adam_steps"]!=20*math.ceil(summary["n_unlabeled"]/32) \
       or not summary["all_losses_finite"]:
        raise ValueError(f"Source run failed frozen-protocol audit: {run}")
    predictions=run/"predictions.csv.gz"
    with gzip.open(predictions,"rt",encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f))
    val=[r for r in rows if r["split"]=="val"]
    expected={f"{source}:{name}":int(label) for name,label in
              zip(contract["val"]["filename"],contract["val"]["label"])}
    if len(val)!=len(expected) or len({r["image_id"] for r in val})!=len(val) \
       or {r["image_id"]:int(r["label"]) for r in val}!=expected:
        raise ValueError(f"Source validation IDs/labels differ: {run}")
    if any(r["checkpoint_sha256"]!=checkpoint_sha or r["protocol_sha256"]!=PROTOCOL_SHA for r in val):
        raise ValueError(f"Source validation checkpoint/protocol identity differs: {run}")
    labels=np.asarray([int(r["label"]) for r in val])
    probs=np.asarray([float(r["prob_infected"]) for r in val])
    threshold=threshold_f1max(labels,probs)
    if threshold!=summary["source_validation_f1max_threshold"]:
        raise ValueError(f"Source F1 threshold differs: {run}")
    return {"checkpoint":checkpoint,"checkpoint_sha256":checkpoint_sha,
            "threshold":threshold,"source_validation_id":f"seed{seed}/{source}/val",
            "source_validation_ids_sha256":contract["val_ids_sha256"],
            "source_validation_split_sha256":contract["split_sha256"],
            "source_validation_prediction_sha256":sha(predictions)}


def check_all_pairs() -> None:
    if sha(PROTOCOL)!=PROTOCOL_SHA:raise ValueError("Frozen dated protocol changed")
    with (SOURCE/"progress.tsv").open(newline="") as f:
        rows=list(csv.DictReader(f,delimiter="\t"))
    expected={(seed,d,b) for seed in SEEDS for d in DATASETS for b in BUDGETS}
    observed={(int(r["seed"]),r["dataset"],int(r["budget_pct"])) for r in rows}
    if len(rows)!=60 or observed!=expected or any(r["status"]!="PASS" for r in rows):
        raise ValueError("All 60 pairs must be verified before cross-domain evaluation")
    for seed,d,b in expected:
        p=pair_dir(seed,d,b)/"verification.json"
        if json.loads(p.read_text())["status"]!="PASS":
            raise ValueError(f"Pair verification failed: {p}")


def run_seed(seed: int) -> None:
    import torch
    from torch.utils.data import DataLoader,Dataset
    training=RELEASE/"code"/"frozen"/f"malaria_seed{seed}"/"training"
    sys.path.insert(0,str(training))
    import train_baseline as tb
    import train_v2b as v
    if not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    torch.backends.cudnn.benchmark=False  # re-evaluation requested for cross-architecture alignment
    _,eval_tf=tb.build_transforms()
    contracts={d:split_contract(seed,d) for d in DATASETS}

    class NamedEvalDataset(Dataset):
        def __init__(self,frame,image_dir):
            self.records=frame.reset_index(drop=True).to_dict("records")
            self.base=v.EvalDataset(frame,image_dir,eval_tf)
        def __len__(self):return len(self.records)
        def __getitem__(self,index):
            image,label=self.base[index];ref=self.records[index]
            return image,label,ref["filename"],source_image_id(ref)

    @torch.no_grad()
    def infer(model,loader):
        rows=[]
        model.eval()
        for images,labels,names,origins in loader:
            images=images.to(tb.DEVICE)
            acc=torch.zeros(images.size(0),device=tb.DEVICE)
            views=v.tta_views(images)
            if len(views)!=11:raise ValueError("Frozen TTA view count changed")
            for view in views:
                acc+=torch.softmax(model(view),dim=1)[:,1]
            acc/=len(views)
            rows.extend((name,origin,int(label),float(prob)) for name,origin,label,prob
                        in zip(names,origins,labels.numpy(),acc.cpu().numpy()))
        return rows

    loaders={}
    for target in DATASETS:
        image_dir=RESNET/"workspaces"/f"seed{seed}"/"data_processed"/target/"images"
        for split in ("val","test"):
            frame=contracts[target][split]
            if any(not (image_dir/name).is_file() for name in frame["filename"]):
                raise FileNotFoundError(f"Target image missing: seed{seed}/{target}/{split}")
            loaders[target,split]=DataLoader(NamedEvalDataset(frame,image_dir),batch_size=64,
                                             shuffle=False,num_workers=0,pin_memory=True)
    code_sha=sha(Path(__file__))
    for budget in BUDGETS:
        for source in DATASETS:
            for arm in ARMS:
                info=source_info(seed,source,budget,arm,contracts[source])
                model=tb.build_model()
                model.load_state_dict(torch.load(info["checkpoint"],map_location=tb.DEVICE,weights_only=True),strict=True)
                model.eval()
                for target in DATASETS:
                    if target==source:continue
                    path=score_path(seed,source,target,budget,arm)
                    if path.with_suffix(".json").exists() and not path.exists():
                        raise FileExistsError(f"Orphan score metadata; inspect before continuing: {path}")
                    if path.exists():
                        if existing_score_valid(path,info,contracts[target],code_sha):
                            print(f"SKIP verified {path}",flush=True)
                            continue
                        raise FileExistsError(f"Invalid existing score; refusing replacement: {path}")
                    rows=[]
                    for split in ("val","test"):
                        predicted=infer(model,loaders[target,split])
                        expected={r["filename"]:r for r in contracts[target][split].to_dict("records")}
                        seen=set()
                        for filename,origin,label,prob in predicted:
                            if filename not in expected or filename in seen:
                                raise ValueError(f"Unexpected/duplicate image: {seed}/{source}->{target}/{filename}")
                            seen.add(filename);ref=expected[filename]
                            if int(ref["label"])!=label or source_image_id(ref)!=origin or not math.isfinite(prob) \
                               or not 0<=prob<=1:
                                raise ValueError(f"Frozen label/probability mismatch: {filename}")
                            rows.append({"image_id":f"{target}:{filename}",
                                         "image_relpath":f"data_processed/{target}/images/{filename}",
                                         "source_image_id":origin,"target_dataset":target,
                                         "target_split":split,"label":label,
                                         "prob_infected":format(prob,".17g"),"source_dataset":source,
                                         "target":target,"budget_pct":budget,"seed":seed,"regime":arm,
                                         "checkpoint_sha256":info["checkpoint_sha256"],
                                         "source_threshold":format(info["threshold"],".17g"),
                                         "source_validation_id":info["source_validation_id"],
                                         "source_validation_ids_sha256":info["source_validation_ids_sha256"],
                                         "source_validation_split_sha256":info["source_validation_split_sha256"],
                                         "source_validation_prediction_sha256":info["source_validation_prediction_sha256"],
                                         "protocol_sha256":PROTOCOL_SHA,"code_sha256":code_sha})
                        if seen!=set(expected):raise ValueError(f"Missing target image IDs: {seed}/{source}->{target}/{split}")
                    atomic_csv_gz(path,rows)
                    atomic_json(path.with_suffix(".json"),{
                        "seed":seed,"source":source,"target":target,"budget_pct":budget,"arm":arm,
                        "n_val":len(contracts[target]["val"]),"n_test":len(contracts[target]["test"]),
                        "checkpoint_sha256":info["checkpoint_sha256"],"source_threshold":info["threshold"],
                        "source_validation_id":info["source_validation_id"],
                        "source_validation_ids_sha256":info["source_validation_ids_sha256"],
                        "source_validation_split_sha256":info["source_validation_split_sha256"],
                        "source_validation_prediction_sha256":info["source_validation_prediction_sha256"],
                        "target_split_sha256":contracts[target]["split_sha256"],
                        "preprocessing":{"RGB":True,"resize":[224,224],"normalize_mean":[0.485,0.456,0.406],
                                         "normalize_std":[0.229,0.224,0.225]},
                        "tta_views":11,"tta_aggregation":"mean softmax[:,1]", "cudnn_benchmark":False,
                        "protocol_sha256":PROTOCOL_SHA,"code_sha256":code_sha})
                    print(f"DONE seed{seed} {source}->{target} {budget}% {arm}: {len(rows)} rows",flush=True)
                del model
                torch.cuda.empty_cache()


def metric_values(test: list[dict], val: list[dict], source_threshold: float) -> dict:
    test=sorted(test,key=lambda r:r["image_id"]);val=sorted(val,key=lambda r:r["image_id"])
    yt=np.asarray([int(r["label"]) for r in test]);pt=np.asarray([float(r["prob_infected"]) for r in test])
    yv=np.asarray([int(r["label"]) for r in val]);pv=np.asarray([float(r["prob_infected"]) for r in val])
    target_threshold=threshold_f1max(yv,pv)
    return {"auc":float(roc_auc_score(yt,pt)),"ap":float(average_precision_score(yt,pt)),
            "f1_zeroshot":float(f1_score(yt,pt>=source_threshold,zero_division=0)),
            "f1_recal":float(f1_score(yt,pt>=target_threshold,zero_division=0))}


def summary(values: list[float]) -> dict:
    if len(values)!=5 or not all(math.isfinite(v) for v in values):
        raise ValueError("Exactly five finite seed effects required")
    mean=statistics.mean(values);sd=statistics.stdev(values);half=2.776*sd/math.sqrt(5)
    p=float(2*stats.t.sf(abs(mean)/(sd/math.sqrt(5)),4)) if sd else (1.0 if mean==0 else 0.0)
    return {"n_seeds":5,"mean":mean,"ci_low":mean-half,"ci_high":mean+half,"sd":sd,"p_raw":p}


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def analyse() -> None:
    check_all_pairs()
    contracts={(seed,d):split_contract(seed,d) for seed in SEEDS for d in DATASETS}
    expected={score_path(seed,s,t,b,arm) for seed in SEEDS for s in DATASETS for t in DATASETS
              if s!=t for b in BUDGETS for arm in ARMS}
    actual=set((OUT/"scores").rglob("*.csv.gz"))
    if actual!=expected:
        raise ValueError(f"Expected 360 score files; missing={len(expected-actual)}, extra={len(actual-expected)}")
    deltas={};paired=[]
    for seed in SEEDS:
        for budget in BUDGETS:
            for source in DATASETS:
                for target in DATASETS:
                    if target==source:continue
                    arms={}
                    for arm in ARMS:
                        path=score_path(seed,source,target,budget,arm)
                        with gzip.open(path,"rt",encoding="utf-8",newline="") as f:
                            reader=csv.DictReader(f)
                            if tuple(reader.fieldnames or ())!=FIELDS:
                                raise ValueError(f"Unexpected score columns: {path}")
                            rows=list(reader)
                        meta=json.loads(path.with_suffix(".json").read_text())
                        src=source_info(seed,source,budget,arm,contracts[seed,source])
                        if meta["checkpoint_sha256"]!=src["checkpoint_sha256"] or meta["source_threshold"]!=src["threshold"]:
                            raise ValueError(f"Checkpoint/source threshold changed: {path}")
                        by_split={}
                        for split in ("val","test"):
                            part=[r for r in rows if r["target_split"]==split]
                            ref={f"{target}:{r['filename']}":r for r in contracts[seed,target][split].to_dict("records")}
                            found={r["image_id"]:r for r in part}
                            if len(found)!=len(part) or set(found)!=set(ref):
                                raise ValueError(f"Missing/duplicate target image IDs: {path}/{split}")
                            for image_id,row in found.items():
                                frozen=ref[image_id]
                                if row["image_relpath"]!=f"data_processed/{target}/images/{frozen['filename']}" \
                                   or row["source_image_id"]!=source_image_id(frozen) \
                                   or int(row["label"])!=int(frozen["label"]) \
                                   or row["checkpoint_sha256"]!=src["checkpoint_sha256"] \
                                   or float(row["source_threshold"])!=src["threshold"] \
                                   or row["source_validation_ids_sha256"]!=src["source_validation_ids_sha256"] \
                                   or row["protocol_sha256"]!=PROTOCOL_SHA:
                                    raise ValueError(f"Frozen image/provenance mismatch: {path}/{image_id}")
                            by_split[split]=found
                        arms[arm]={"by_split":by_split,"metrics":metric_values(list(by_split["test"].values()),
                                          list(by_split["val"].values()),src["threshold"])}
                    for split in ("val","test"):
                        fm,sh=arms["fixmatch"]["by_split"][split],arms["sham"]["by_split"][split]
                        if set(fm)!=set(sh) or any(fm[k]["label"]!=sh[k]["label"] for k in fm):
                            raise ValueError(f"Arms not paired by target image ID: seed{seed} {source}->{target} {budget}%")
                    for metric in METRICS:
                        a=arms["fixmatch"]["metrics"][metric];b=arms["sham"]["metrics"][metric]
                        effect=a-b;deltas[seed,source,target,budget,metric]=effect
                        paired.append({"seed":seed,"source":source,"target":target,"budget_pct":budget,
                                       "metric":metric,"fixmatch":a,"sham":b,"delta":effect,
                                       "n_test":len(arms["fixmatch"]["by_split"]["test"])})
    directions=[];global_rows=[];seed_means={}
    for budget in BUDGETS:
        for metric in METRICS:
            for source in DATASETS:
                for target in DATASETS:
                    if source==target:continue
                    values=[deltas[seed,source,target,budget,metric] for seed in SEEDS]
                    directions.append({"source":source,"target":target,"budget_pct":budget,
                                       "species_group":"same" if SPECIES[source]==SPECIES[target] else "different",
                                       "metric":metric,**summary(values)})
            means=[statistics.mean(deltas[seed,s,t,budget,metric] for s in DATASETS for t in DATASETS if s!=t)
                   for seed in SEEDS]
            seed_means[budget,metric]=means
            global_rows.append({"kind":"global","budget_pct":budget,"metric":metric,**summary(means)})
    family=[r for r in global_rows if r["metric"] in ("auc","ap")]
    if len(family)!=6:raise ValueError("Frozen Holm family must have six tests")
    running=0.0
    for i,row in enumerate(sorted(family,key=lambda r:r["p_raw"])):
        running=max(running,min(1.0,(6-i)*row["p_raw"]));row["p_holm"]=running
        row["holm_significant"]=running<=0.05
    for row in global_rows:
        if "p_holm" not in row:row["p_holm"]="";row["holm_significant"]="outside_family"
    OUT.mkdir(parents=True,exist_ok=True)
    write_csv(OUT/"paired_seed_metrics.csv",paired)
    write_csv(OUT/"direction_effects.csv",directions)
    write_csv(OUT/"global_effects.csv",global_rows)
    lines=["# ConvNeXt-Tiny FixMatch − sham : protocole commun ResNet", "",
           "60 paires vérifiées ; 360 évaluations inter-domaines, 12 directions, 3 budgets, 5 seeds, 2 bras.",
           "Splits, identifiants cibles, seuils source et SHA-256 des checkpoints revérifiés.",
           "Les six tests Holm et les IC suivent l’extension figée du 2 décembre 2026.", "",
           "| Budget | Mesure | Effet moyen [IC 95 %] | p Holm |", "| --- | --- | ---: | ---: |"]
    for row in global_rows:
        ph=f"{row['p_holm']:.6g}" if isinstance(row["p_holm"],float) else "hors famille"
        lines.append(f"| {row['budget_pct']} | {row['metric']} | {row['mean']:+.6f} "
                     f"[{row['ci_low']:+.6f} ; {row['ci_high']:+.6f}] | {ph} |")
    lines.extend(["", "Résultats par direction : `direction_effects.csv`. "
                  "Une absence de significativité ne démontre pas un effet nul.", ""])
    (OUT/"report.md").write_text("\n".join(lines),encoding="utf-8")
    atomic_json(OUT/"analysis_complete.json",{"score_files":360,"paired_cells":180,
                "directions":12,"budgets":3,"seeds":5,"missing":0,"protocol_sha256":PROTOCOL_SHA})
    print("Verified 360 score files and 180 paired cells; analysis complete",flush=True)


def manifest() -> None:
    files=sorted(p for p in HERE.rglob("*") if p.is_file() and p.name!="SHA256SUMS"
                 and "pairs/seed42/iml_1pct" not in str(p.relative_to(HERE)))
    with (HERE/"SHA256SUMS").open("w",encoding="utf-8") as f:
        for p in files:f.write(f"{sha(p)}  {p.relative_to(HERE)}\n")
    print(f"Manifest: {len(files)} files",flush=True)


def main() -> None:
    if len(sys.argv)<2:raise SystemExit("Usage: crossdomain_mid.py check|run|run-seed SEED|analyse|manifest")
    action=sys.argv[1]
    if action=="check":
        if len(sys.argv)!=2:raise SystemExit("No extra arguments allowed")
        check_all_pairs()
        for seed in SEEDS:
            contracts={d:split_contract(seed,d) for d in DATASETS}
            for source in DATASETS:
                for budget in BUDGETS:
                    for arm in ARMS:source_info(seed,source,budget,arm,contracts[source])
        print("PASS: 60 pairs, 120 checkpoints, frozen splits and source thresholds",flush=True)
    elif action=="run":
        check_all_pairs()
        if len(sys.argv)!=2:raise SystemExit("No extra arguments allowed")
        for seed in SEEDS:
            env=os.environ.copy();env["PYTHONDONTWRITEBYTECODE"]="1"
            subprocess.run([sys.executable,str(Path(__file__)),"run-seed",str(seed)],check=True,env=env)
    elif action=="run-seed":
        if len(sys.argv)!=3 or int(sys.argv[2]) not in SEEDS:raise SystemExit("Invalid seed")
        run_seed(int(sys.argv[2]))
    elif action=="analyse":
        if len(sys.argv)!=2:raise SystemExit("No extra arguments allowed")
        analyse()
    elif action=="manifest":manifest()
    else:raise SystemExit("Unknown command")


if __name__=="__main__":main()
