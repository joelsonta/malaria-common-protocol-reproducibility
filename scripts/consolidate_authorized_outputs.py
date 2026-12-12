#!/usr/bin/env python3
"""Validate authorized predictions and rebuild consolidated transfer analyses.

This script reads only raw_predictions/{resnet18_1_10_false,
resnet18_3_5_7_false,convnext_1_10,convnext_3_5_7,supervised_100} and the
pinned v1.0.0 split files. It performs no model inference.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw_predictions"
RELEASE = ROOT / "malaria_ssl_budget_matched_reproducibility-v1.0.0"
OUT_DEFAULT = ROOT / "results/consolidated_v1_2"
SEEDS = (42, 2024, 123, 314, 7)
DATASETS = ("iml", "nih", "bbbc041", "plasmocount")
ARMS = ("fixmatch", "sham")
SSL_BUDGETS = (1, 3, 5, 7, 10)
METRICS = ("auc", "ap", "f1_zeroshot", "f1_recal")
PROTOCOL_SHA = "ff3d9b0c2c1d4ea2f735bea3252a0d2bb14dd289e08ff29675429457c2d73c34"


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_split(seed: int, dataset: str) -> tuple[str, dict[str, dict[str, int]]]:
    path = RELEASE / "data/splits" / f"seed{seed}" / dataset / "annotations.csv.gz"
    require(path.is_file(), f"Missing frozen split: {path}")
    raw = gzip.decompress(path.read_bytes())
    split_sha = sha_bytes(raw)
    result: dict[str, dict[str, int]] = {"train": {}, "val": {}, "test": {}}
    for row in csv.DictReader(raw.decode("utf-8-sig").splitlines()):
        if row.get("label") not in ("0", "1"):
            continue
        part = row.get("split")
        if part not in result:
            continue
        image_id = f"{dataset}:{row['filename']}"
        require(image_id not in result[part], f"Duplicate frozen ID {seed}/{dataset}/{part}/{image_id}")
        result[part][image_id] = int(row["label"])
    return split_sha, result


def metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    require(len(y) == len(p) and len(y) > 0, "Empty or length-mismatched labels/probabilities")
    require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "Invalid probability")
    require(set(np.unique(y).tolist()) == {0, 1}, "Metric split must contain both binary labels")
    return {
        "auc": float(roc_auc_score(y, p)),
        "ap": float(average_precision_score(y, p)),
        "f1_zeroshot": float(f1_score(y, p >= threshold, zero_division=0)),
    }


def f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    # Deterministic maximum F1 threshold; first maximum matches the frozen tooling.
    from sklearn.metrics import precision_recall_curve
    precision, recall, thresholds = precision_recall_curve(y, p)
    if not len(thresholds):
        return 0.5
    denom = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denom,
                   out=np.zeros_like(thresholds), where=denom > 0)
    return float(thresholds[int(np.argmax(f1))])


def check_ids_labels(ids, labels, expected: dict[str, int], what: str) -> None:
    ids = [str(x) for x in ids]
    y = np.asarray(labels, dtype=int)
    require(len(ids) == len(set(ids)), f"Duplicate IDs: {what}")
    require(set(ids) == set(expected),
            f"ID set mismatch {what}: missing={len(set(expected)-set(ids))}, extra={len(set(ids)-set(expected))}")
    got = dict(zip(ids, y.tolist()))
    wrong = [k for k in expected if got[k] != expected[k]]
    require(not wrong, f"Label mismatch for {what}: {wrong[:3]}")


def ids_sha256(ids) -> str:
    payload="\n".join(sorted(str(x) for x in ids))+"\n"
    return sha_bytes(payload.encode("utf-8"))


def source_validation_ids_sha256(source_val_map: dict[str,int]) -> str:
    # Matches the dated ConvNeXt evaluator's SHA over source split CSV order, without a trailing newline.
    names=[image_id.split(":",1)[1] for image_id in source_val_map]
    return sha_bytes("\n".join(names).encode("utf-8"))


def npz_scalar(z, key):
    x = z[key]
    return x.item() if x.ndim == 0 else x


def read_resnet_manifest(path: Path, mid: bool) -> dict[tuple, dict]:
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig", newline="")))
    out = {}
    for row in rows:
        k = (int(row["seed"]), row["source"], int(row["budget_pct"]), row["arm"])
        require(k not in out, f"Duplicate checkpoint manifest key {path}: {k}")
        if not mid and row["source"] == "nih":
            require("resnet18_nih_weighted_rerun_outputs" in row["path"],
                    f"NIH 1/10 checkpoint is not from corrected weighted rerun: {k}")
        if mid and row["source"] == "nih":
            require(row.get("checkpoint_origin") == "corrected_nih_weighted"
                    and row.get("weighted_sampler_verified", "").lower() == "true",
                    f"NIH checkpoint is not verified weighted: {k}")
        out[k] = row
    expected_budgets = (3, 5, 7) if mid else (1, 10)
    expected = {(s, d, b, a) for s in SEEDS for d in DATASETS for b in expected_budgets for a in ARMS}
    require(set(out) == expected, f"Manifest coverage mismatch {path}: missing={len(expected-set(out))}, extra={len(set(out)-expected)}")
    return out


def load_resnet_rows(rawdir: Path, budgets: tuple[int, ...], mid: bool,
                     splits, split_hashes) -> list[dict]:
    manifest = read_resnet_manifest(rawdir / "checkpoint_manifest.csv", mid)
    expected = {(s, src, dst, b, arm) for s in SEEDS for src in DATASETS for dst in DATASETS
                if src != dst for b in budgets for arm in ARMS}
    files = {p for p in (rawdir / "scores").rglob("*.npz")}
    expected_paths = {rawdir / "scores" / f"seed{s}" / arm / f"{src}_to_{dst}_{b}pct.npz"
                      for s, src, dst, b, arm in expected}
    require(files == expected_paths, f"ResNet NPZ count/path mismatch {rawdir}: expected 240/360; missing={len(expected_paths-files)}, extra={len(files-expected_paths)}")
    rows = []
    threshold_by_ckpt = {}
    for key in sorted(expected):
        seed, src, dst, budget, arm = key
        path = rawdir / "scores" / f"seed{seed}" / arm / f"{src}_to_{dst}_{budget}pct.npz"
        ckpt = manifest[seed, src, budget, arm]["sha256"]
        with np.load(path, allow_pickle=False) as z:
            require(z["protocol_sha256"].item() == PROTOCOL_SHA, f"Protocol SHA mismatch: {path}")
            require(z["checkpoint_sha256"].item() == ckpt, f"Checkpoint manifest mismatch: {path}")
            require(int(z["tta_views"].item()) == 11, f"TTA mismatch: {path}")
            pp = json.loads(z["preprocessing_json"].item())
            require(pp.get("cudnn_benchmark") is False and pp.get("resize") == [224,224], f"ResNet preprocessing/cuDNN mismatch: {path}")
            require(z["source_validation_id"].item() == f"seed{seed}/{src}/val", f"Source validation ID mismatch: {path}")
            threshold = float(z["source_threshold"].item())
            prev = threshold_by_ckpt.setdefault((seed,src,budget,arm), (threshold, z["source_validation_id"].item()))
            require(prev == (threshold, z["source_validation_id"].item()), f"Threshold/source validation changes across directions: {path}")
            val_ids, val_y = z["val_ids"].astype(str), z["val_labels"].astype(int)
            test_ids, test_y, test_p = z["test_ids"].astype(str), z["test_labels"].astype(int), z["test_probs"].astype(float)
            check_ids_labels(val_ids, val_y, splits[seed,dst]["val"], f"ResNet {seed}/{src}->{dst}/{budget}/{arm}/val")
            check_ids_labels(test_ids, test_y, splits[seed,dst]["test"], f"ResNet {seed}/{src}->{dst}/{budget}/{arm}/test")
            m = metrics(test_y, test_p, threshold)
            val_p = z["val_probs"].astype(float)
            m["f1_recal"] = float(f1_score(test_y, test_p >= f1_threshold(val_y, val_p), zero_division=0))
            rec = dict(architecture="resnet18", context="transfer", seed=seed, source=src, target=dst,
                       budget_pct=budget, arm=arm, n_test=len(test_y), source_threshold=threshold,
                       checkpoint_sha256=ckpt, source_split_sha256=split_hashes[seed,src],
                       target_split_sha256=split_hashes[seed,dst], cudnn_benchmark=False,
                       target_test_ids_sha256=ids_sha256(test_ids), source_validation_id=z["source_validation_id"].item(),
                       source_validation_prediction_sha256="", code_sha256=z["code_sha256"].item(),
                       preprocessing_json=json.dumps(pp,sort_keys=True),raw_score_sha256=sha_file(path),
                       tta_views=11, protocol_sha256=PROTOCOL_SHA, prediction_file=str(path.relative_to(ROOT)), **m)
            rows.append(rec)
    return rows


def load_convnext_rows(rawdir: Path, budgets: tuple[int, ...], expected_benchmark: bool,
                       splits, split_hashes) -> list[dict]:
    files = sorted((rawdir / "scores").rglob("*.csv.gz"))
    expected_n = 240 if len(budgets) == 2 else 360
    require(len(files) == expected_n, f"ConvNeXt compressed prediction count mismatch {rawdir}: {len(files)} vs {expected_n}")
    keys_seen = set(); rows=[]; thresholds={}
    for path in files:
        side = Path(str(path)[:-7] + ".csv.json")
        require(side.is_file(), f"Missing metadata sidecar: {side}")
        meta = json.loads(side.read_text(encoding="utf-8"))
        key=(int(meta["seed"]),meta["source"],meta["target"],int(meta["budget_pct"]),meta["arm"])
        require(key not in keys_seen, f"Duplicate ConvNeXt prediction run: {key}"); keys_seen.add(key)
        seed,src,dst,budget,arm=key
        require(seed in SEEDS and src in DATASETS and dst in DATASETS and src != dst and budget in budgets and arm in ARMS,
                f"Unexpected ConvNeXt file key {key}")
        require(meta["cudnn_benchmark"] is expected_benchmark, f"Unexpected ConvNeXt cudnn.benchmark in {side}")
        require(meta["protocol_sha256"] == (PROTOCOL_SHA if not expected_benchmark else "d007cc0bcdb7ce06127dd34cd84c85b4194d47deab198c11445aae52607d6c3d"), f"ConvNeXt protocol SHA mismatch: {side}")
        require(meta["tta_views"] == 11 and meta["tta_aggregation"] == "mean softmax[:,1]", f"ConvNeXt TTA mismatch: {side}")
        require(meta["source_validation_id"] == f"seed{seed}/{src}/val", f"ConvNeXt source validation mismatch: {side}")
        require(meta["source_validation_split_sha256"] == split_hashes[seed,src], f"ConvNeXt source split hash mismatch: {side}")
        require(meta["source_validation_ids_sha256"] == source_validation_ids_sha256(splits[seed,src]["val"]), f"ConvNeXt source validation ID hash mismatch: {side}")
        require(meta["target_split_sha256"] == split_hashes[seed,dst], f"ConvNeXt target split hash mismatch: {side}")
        with gzip.open(path,"rt",encoding="utf-8-sig",newline="") as f:
            grouped={"val":[],"test":[]}
            for r in csv.DictReader(f, strict=True):
                require(r["source_dataset"]==src and r["target"]==dst and int(r["budget_pct"])==budget
                        and int(r["seed"])==seed and r["regime"]==arm and r["checkpoint_sha256"]==meta["checkpoint_sha256"],
                        f"ConvNeXt row metadata mismatch: {path}")
                split=r["target_split"]
                require(split in grouped and r["target_dataset"]==dst, f"Unexpected target split/dataset: {path}")
                grouped[split].append(r)
        target_val=splits[seed,dst]["val"]; target_test=splits[seed,dst]["test"]
        def aligned(part,expected):
            rr=grouped[part]; ids=[r["image_id"] for r in rr]; labels=[int(r["label"]) for r in rr]
            check_ids_labels(ids,labels,expected,f"ConvNeXt {key}/{part}")
            by_id={r["image_id"]:r for r in rr}
            ordered=sorted(expected)
            yy=np.asarray([expected[i] for i in ordered],dtype=int)
            pp=np.asarray([float(by_id[i]["prob_infected"]) for i in ordered],dtype=float)
            return ordered,yy,pp
        vi,vy,vp=aligned("val",target_val); ti,ty,tp=aligned("test",target_test)
        threshold=float(meta["source_threshold"])
        require(math.isfinite(threshold) and 0<=threshold<=1, f"Invalid source threshold {side}")
        tk=(seed,src,budget,arm); tdata=(threshold,meta["source_validation_id"],meta["source_validation_ids_sha256"],meta["source_validation_prediction_sha256"])
        prior=thresholds.setdefault(tk,tdata); require(prior==tdata, f"Source threshold provenance varies by target: {key}")
        m=metrics(ty,tp,threshold); m["f1_recal"]=float(f1_score(ty,tp>=f1_threshold(vy,vp),zero_division=0))
        rows.append(dict(architecture="convnext_tiny",context="transfer",seed=seed,source=src,target=dst,
                         budget_pct=budget,arm=arm,n_test=len(ty),source_threshold=threshold,
                         checkpoint_sha256=meta["checkpoint_sha256"],source_split_sha256=split_hashes[seed,src],
                         target_split_sha256=split_hashes[seed,dst],cudnn_benchmark=expected_benchmark,
                         target_test_ids_sha256=ids_sha256(ti),source_validation_id=meta["source_validation_id"],
                         source_validation_ids_sha256=meta["source_validation_ids_sha256"],
                         source_validation_split_sha256=meta["source_validation_split_sha256"],
                         source_validation_prediction_sha256=meta["source_validation_prediction_sha256"],
                         code_sha256=meta["code_sha256"],preprocessing_json=json.dumps(meta["preprocessing"],sort_keys=True),
                         raw_score_sha256=sha_file(path),tta_views=11,protocol_sha256=meta["protocol_sha256"],
                         prediction_file=str(path.relative_to(ROOT)),**m))
    expected={(s,src,dst,b,a) for s in SEEDS for src in DATASETS for dst in DATASETS if src!=dst for b in budgets for a in ARMS}
    require(keys_seen==expected, f"ConvNeXt run key coverage mismatch: missing={len(expected-keys_seen)}, extra={len(keys_seen-expected)}")
    return rows


def load_supervised_rows(splits, split_hashes):
    """Verify the 200 authorized 100% archives and score their 160 evaluated cells."""
    base=RAW/"supervised_100"
    files=set(base.rglob("*.npz")); expected=set()
    for short in ("convnext","resnet"):
        for seed in SEEDS:
            for ds in DATASETS:
                expected.add(base/f"{short}_source_validation"/f"seed{seed}"/f"{ds}.npz")
                expected.add(base/f"{short}_in_domain"/f"seed{seed}"/f"{ds}.npz")
                for dst in DATASETS:
                    if dst!=ds: expected.add(base/f"{short}_transfer"/f"seed{seed}"/f"{ds}_to_{dst}.npz")
    require(files==expected,f"Supervised archive coverage mismatch: missing={len(expected-files)}, extra={len(files-expected)}")
    scored=[]; source_val={}; arch_name={"convnext":"convnext_tiny","resnet":"resnet18"}
    for short,arch in arch_name.items():
        for seed in SEEDS:
            for src in DATASETS:
                p=base/f"{short}_source_validation"/f"seed{seed}"/f"{src}.npz"
                with np.load(p,allow_pickle=False) as z:
                    require(z["architecture"].item()==short and int(z["seed"].item())==seed and z["source"].item()==src and z["target"].item()==src,f"Source validation key mismatch: {p}")
                    require(z["source_split_sha256"].item()==split_hashes[seed,src] and z["target_split_sha256"].item()==split_hashes[seed,src],f"Source validation split hash mismatch: {p}")
                    pp=json.loads(z["preprocessing_json"].item()); require(pp.get("tta_views")==11 and pp.get("cudnn_benchmark") is True,f"100% preprocessing mismatch: {p}")
                    vi=z["val_ids"].astype(str); vy=z["val_labels"].astype(int); vp=z["val_probs"].astype(float)
                    check_ids_labels(vi,vy,splits[seed,src]["val"],f"supervised source validation {arch}/{seed}/{src}")
                    require(np.isfinite(vp).all() and ((vp>=0)&(vp<=1)).all(),f"Invalid source validation probabilities: {p}")
                    threshold=f1_threshold(vy,vp); source_val[arch,seed,src]=(threshold,sha_file(p),z["checkpoint_sha256"].item())
    for short,arch in arch_name.items():
        for seed in SEEDS:
            for src in DATASETS:
                for context in ("in_domain","transfer"):
                    targets=(src,) if context=="in_domain" else tuple(d for d in DATASETS if d!=src)
                    for dst in targets:
                        stem=src if context=="in_domain" else f"{src}_to_{dst}"
                        p=base/f"{short}_{context}"/f"seed{seed}"/f"{stem}.npz"
                        with np.load(p,allow_pickle=False) as z:
                            require(z["architecture"].item()==short and int(z["seed"].item())==seed and z["source"].item()==src and z["target"].item()==dst,f"Supervised key mismatch: {p}")
                            threshold,source_sha,source_ckpt=source_val[arch,seed,src]
                            require(z["checkpoint_sha256"].item()==source_ckpt,f"Checkpoint differs from source validation: {p}")
                            require(float(z["source_threshold"].item())==threshold,f"Source threshold mismatch: {p}")
                            require(z["source_validation_sha256"].item()==source_sha,f"Source validation archive hash mismatch: {p}")
                            require(z["source_split_sha256"].item()==split_hashes[seed,src] and z["target_split_sha256"].item()==split_hashes[seed,dst],f"Supervised split hash mismatch: {p}")
                            if context=="in_domain":
                                ids=z["test_ids"].astype(str); y=z["test_labels"].astype(int); probs=z["test_probs"].astype(float); valdata=None
                            else:
                                vi=z["val_ids"].astype(str); vy=z["val_labels"].astype(int); vp=z["val_probs"].astype(float)
                                check_ids_labels(vi,vy,splits[seed,dst]["val"],f"supervised 100 val {arch}/{seed}/{src}->{dst}")
                                ids=z["test_ids"].astype(str); y=z["test_labels"].astype(int); probs=z["test_probs"].astype(float); valdata=(vy,vp)
                            check_ids_labels(ids,y,splits[seed,dst]["test"],f"supervised 100 test {arch}/{seed}/{src}->{dst}")
                            m=metrics(y,probs,threshold)
                            m["f1_recal"]=(float(f1_score(y,probs>=f1_threshold(*valdata),zero_division=0)) if valdata else "")
                            scored.append(dict(architecture=arch,context=context,seed=seed,source=src,target=dst,
                                               budget_pct=100,arm="supervised_100",n_test=len(y),source_threshold=threshold,
                                               checkpoint_sha256=source_ckpt,source_split_sha256=split_hashes[seed,src],
                                               target_split_sha256=split_hashes[seed,dst],target_test_ids_sha256=ids_sha256(ids),
                                               source_validation_id=f"seed{seed}/{src}/val",source_validation_prediction_sha256=source_sha,
                                               cudnn_benchmark=True,tta_views=11,protocol_sha256="",
                                               code_sha256=z["code_sha256"].item(),preprocessing_json=z["preprocessing_json"].item(),
                                               raw_score_sha256=sha_file(p),prediction_file=str(p.relative_to(ROOT)),**m))
    require(len(scored)==160,f"Expected 160 scored supervised cells; got {len(scored)}")
    return scored


def holm(pvalues):
    n=len(pvalues); order=np.argsort(pvalues); adj=np.empty(n); running=0.0
    for rank,idx in enumerate(order):
        running=max(running,(n-rank)*float(pvalues[idx])); adj[idx]=min(1.0,running)
    return adj.tolist()


def summarize(values):
    a=np.asarray(values,dtype=float); require(a.shape==(5,) and np.isfinite(a).all(),"Statistical unit must be exactly five finite seed values")
    mean=float(a.mean()); sd=float(a.std(ddof=1)); se=sd/math.sqrt(5)
    half=float(stats.t.ppf(.975,4)*se)
    if sd==0: tval=0.0 if mean==0 else math.copysign(math.inf,mean); p=1.0 if mean==0 else 0.0
    else: tval=mean/se; p=float(2*stats.t.sf(abs(tval),4))
    return dict(n_seeds=5,mean=mean,ci95_low=mean-half,ci95_high=mean+half,t=tval,df=4,p_raw=p)


def analyze(rows):
    lookup={(r["architecture"],r["seed"],r["source"],r["target"],r["budget_pct"],r["arm"]):r for r in rows}
    require(len(lookup)==len(rows),"Duplicate consolidated row key")
    seed_effects=[]; direction=[]
    architectures=("resnet18","convnext_tiny")
    for arch in architectures:
        budgets=SSL_BUDGETS
        for b in budgets:
            for metric in METRICS:
                for seed in SEEDS:
                    diffs=[]
                    for src in DATASETS:
                        for dst in DATASETS:
                            if src==dst: continue
                            f=lookup[arch,seed,src,dst,b,"fixmatch"][metric]
                            s=lookup[arch,seed,src,dst,b,"sham"][metric]
                            dif=f-s; diffs.append(dif)
                            direction.append(dict(architecture=arch,budget_pct=b,seed=seed,source=src,target=dst,
                                                 metric=metric,fixmatch= f,sham=s,difference=dif))
                    seed_effects.append(dict(architecture=arch,budget_pct=b,metric=metric,seed=seed,
                                             mean_12_direction_difference=float(np.mean(diffs))))
    effects_lookup={(r["architecture"],r["budget_pct"],r["metric"],r["seed"]):r["mean_12_direction_difference"] for r in seed_effects}
    tests=[]; architecture_seed=[]; descriptive_f1=[]
    # Preserve the pre-specified 1% zero-shot F1 estimate outside the six
    # Holm families; the remaining F1 summaries are explicitly exploratory.
    for arch in architectures:
        for b in SSL_BUDGETS:
            for metric in ("f1_zeroshot", "f1_recal"):
                vals=[effects_lookup[arch,b,metric,s] for s in SEEDS]
                descriptive_f1.append(dict(architecture=arch,budget_pct=b,metric=metric,
                                           status=("secondary_prespecified_unadjusted" if metric=="f1_zeroshot" and b==1 else "descriptive_exploratory"),
                                           **summarize(vals)))
    for arch in architectures:
        # The dated Nov 28 plan fixes five tests per architecture at the primary budgets.
        family=f"{arch}_primary_m5"
        for b,m in ((1,"auc"),(1,"ap"),(10,"auc"),(10,"ap")):
            vals=[effects_lookup[arch,b,m,s] for s in SEEDS]
            tests.append(dict(family=family,architecture=arch,contrast="fixmatch_minus_sham",budget_pct=b,metric=m,**summarize(vals)))
        vals=[effects_lookup[arch,1,"auc",s]-effects_lookup[arch,10,"auc",s] for s in SEEDS]
        tests.append(dict(family=family,architecture=arch,contrast="effect_1pct_minus_10pct",budget_pct="1_minus_10",metric="auc",**summarize(vals)))
        family=f"{arch}_midbudget_m6"
        for b in (3,5,7):
            for m in ("auc","ap"):
                vals=[effects_lookup[arch,b,m,s] for s in SEEDS]
                tests.append(dict(family=family,architecture=arch,contrast="fixmatch_minus_sham",budget_pct=b,metric=m,**summarize(vals)))
    for b in (1,10):
        for m in ("auc","ap"):
            vals=[effects_lookup["convnext_tiny",b,m,s]-effects_lookup["resnet18",b,m,s] for s in SEEDS]
            for seed,value in zip(SEEDS,vals):
                architecture_seed.append(dict(family="architecture_primary_m4",budget_pct=b,metric=m,seed=seed,
                                              convnext_fixmatch_minus_sham=effects_lookup["convnext_tiny",b,m,seed],
                                              resnet_fixmatch_minus_sham=effects_lookup["resnet18",b,m,seed],
                                              contrast_convnext_minus_resnet=value))
            tests.append(dict(family="architecture_primary_m4",architecture="convnext_tiny_minus_resnet18",contrast="difference_of_fixmatch_minus_sham",budget_pct=b,metric=m,**summarize(vals)))
    for b in (3,5,7):
        for m in ("auc","ap"):
            vals=[effects_lookup["convnext_tiny",b,m,s]-effects_lookup["resnet18",b,m,s] for s in SEEDS]
            for seed,value in zip(SEEDS,vals):
                architecture_seed.append(dict(family="architecture_midbudget_m6",budget_pct=b,metric=m,seed=seed,
                                              convnext_fixmatch_minus_sham=effects_lookup["convnext_tiny",b,m,seed],
                                              resnet_fixmatch_minus_sham=effects_lookup["resnet18",b,m,seed],
                                              contrast_convnext_minus_resnet=value))
            tests.append(dict(family="architecture_midbudget_m6",architecture="convnext_tiny_minus_resnet18",contrast="difference_of_fixmatch_minus_sham",budget_pct=b,metric=m,**summarize(vals)))
    groups=defaultdict(list)
    for i,t in enumerate(tests): groups[t["family"]].append(i)
    for family,indices in groups.items():
        adj=holm([tests[i]["p_raw"] for i in indices])
        for i,padj in zip(indices,adj): tests[i]["p_holm"]=padj; tests[i]["holm_m"]=len(indices)
    return seed_effects,direction,tests,architecture_seed,descriptive_f1


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    require(bool(rows),f"Refusing empty CSV: {path}")
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore",lineterminator="\n");w.writeheader();w.writerows(rows)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--output",type=Path,default=OUT_DEFAULT)
    ap.add_argument("--verify-only",action="store_true")
    args=ap.parse_args()
    splits={}; split_hashes={}
    for seed in SEEDS:
        for ds in DATASETS:
            split_hashes[seed,ds],splits[seed,ds]=read_split(seed,ds)
    all_rows=[]
    all_rows += load_resnet_rows(RAW/"resnet18_1_10_false",(1,10),False,splits,split_hashes)
    all_rows += load_resnet_rows(RAW/"resnet18_3_5_7_false",(3,5,7),True,splits,split_hashes)
    all_rows += load_convnext_rows(RAW/"convnext_1_10",(1,10),False,splits,split_hashes)
    all_rows += load_convnext_rows(RAW/"convnext_3_5_7",(3,5,7),True,splits,split_hashes)
    require(len(all_rows)==1200,f"Expected 1,200 SSL transfer evaluations, got {len(all_rows)}")
    supervised_rows=load_supervised_rows(splits,split_hashes)
    lookup={(r['architecture'],r['seed'],r['source'],r['target'],r['budget_pct'],r['arm']):r for r in all_rows}
    require(len(lookup)==1200,"Duplicate SSL transfer evaluation keys")
    for arch in ("resnet18","convnext_tiny"):
        for seed in SEEDS:
            for src in DATASETS:
                for dst in DATASETS:
                    if src==dst: continue
                    for b in SSL_BUDGETS:
                        f=lookup[arch,seed,src,dst,b,"fixmatch"]; s=lookup[arch,seed,src,dst,b,"sham"]
                        require(f["target_split_sha256"]==s["target_split_sha256"] and f["source_split_sha256"]==s["source_split_sha256"],f"Split pairing mismatch: {arch}/{seed}/{src}->{dst}/{b}")
                        require(f["n_test"]==s["n_test"],f"Test size mismatch: {arch}/{seed}/{src}->{dst}/{b}")
    for arch in ("resnet18","convnext_tiny"):
        for seed in SEEDS:
            for src in DATASETS:
                for dst in DATASETS:
                    if src==dst: continue
                    for b in SSL_BUDGETS:
                        r=lookup[arch,seed,src,dst,b,"fixmatch"]
                        c=lookup["convnext_tiny" if arch=="resnet18" else "resnet18",seed,src,dst,b,"fixmatch"]
                        require(r["target_split_sha256"]==c["target_split_sha256"] and r["n_test"]==c["n_test"],f"Cross-architecture split mismatch: {seed}/{src}->{dst}/{b}")
    # Cross-NeXt intermediate inference differs from its 1/10 inference mode; retain this as a machine-readable audit finding.
    seed_effects,direction,tests,architecture_seed,descriptive_f1=analyze(all_rows)
    if args.verify_only:
        print(f"PASS: {len(all_rows)} SSL transfer evaluations and {len(supervised_rows)} scored cells from 200 supervised archives; exact keys, labels, IDs and frozen splits checked.")
        print("NOTICE: ConvNeXt 3/5/7 uses cudnn.benchmark=True; ResNet 3/5/7 uses False.")
        return
    args.output.mkdir(parents=True,exist_ok=True)
    write_csv(args.output/"transfer_scores_all_budgets.csv",all_rows)
    write_csv(args.output/"supervised_100_scores.csv",supervised_rows)
    write_csv(args.output/"fixmatch_sham_direction_effects.csv",direction)
    write_csv(args.output/"fixmatch_sham_seed_effects.csv",seed_effects)
    write_csv(args.output/"architecture_contrast_seed_effects.csv",architecture_seed)
    write_csv(args.output/"statistical_tests.csv",tests)
    write_csv(args.output/"fixmatch_sham_f1_effects.csv",descriptive_f1)
    audit={"status":"PASS_WITH_PROTOCOL_DIFFERENCE","ssl_transfer_evaluations":len(all_rows),"supervised_score_cells":len(supervised_rows),"supervised_archives":200,"seeds":list(SEEDS),
           "datasets":list(DATASETS),"budgets_pct":list(SSL_BUDGETS),"directions_per_seed_budget_arm_architecture":12,
           "paired_arms":list(ARMS),"holm_families":{r["family"]:sum(t["family"]==r["family"] for t in tests) for r in tests},
           "cudnn_benchmark":{"resnet18_1_10":False,"resnet18_3_5_7":False,"convnext_1_10":False,"convnext_3_5_7":True},
           "checkpoint_weight_files_in_bundle":False,"all_predictions_split_and_pair_checked":True}
    (args.output/"validation.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")
    print(f"Wrote validated five-budget consolidation to {args.output}")


if __name__=="__main__":
    main()
