#!/usr/bin/env python3
"""Optionally verify available local weights against prediction checkpoint SHA-256s.

Model weights remain outside Git. This local audit writes only a compact report.
"""
from __future__ import annotations
import argparse,csv,hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT.parent

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,default=ROOT/"results/consolidated_v1_2/checkpoint_weight_hash_audit.json");a=p.parse_args()
    files={}
    for name,base,relative in (
        ("resnet18_1_10",ROOT/"raw_predictions/resnet18_1_10_false","absolute"),
        ("resnet18_3_5_7",ROOT/"raw_predictions/resnet18_3_5_7_false","relative")):
        manifest=list(csv.DictReader((base/"checkpoint_manifest.csv").open(encoding="utf-8-sig",newline="")))
        for r in manifest:
            raw=r["path"]
            if name=="resnet18_1_10":
                if raw.startswith("../"):
                    weight=PARENT/raw[3:]
                else:
                    marker="/resnet18_second_pc_import_2026-12-08/"
                    legacy="/resnet18_fixmatch_sham_v1.0.0/"
                    if marker in raw: rel="resnet18_second_pc_import_2026-12-08/"+raw.split(marker,1)[1]
                    elif legacy in raw: rel="resnet18_fixmatch_sham_v1.0.0/"+raw.split(legacy,1)[1]
                    else: raise ValueError(f"Unexpected checkpoint path {raw}")
                    weight=PARENT/rel
            else:
                rel="resnet18_second_pc_import_2026-12-08/"+raw
                weight=PARENT/rel
            if not weight.is_file(): raise FileNotFoundError(weight)
            if weight.stat().st_size!=int(r["bytes"]): raise ValueError(f"Checkpoint size mismatch: {weight}")
            got=sha(weight)
            if got!=r["sha256"]: raise ValueError(f"Checkpoint hash mismatch: {weight}")
            if name=="resnet18_3_5_7" and r["source"]=="nih":
                if r.get("checkpoint_origin")!="corrected_nih_weighted" or r.get("weighted_sampler_verified","").lower()!="true":
                    raise ValueError(f"Corrected NIH provenance missing: {r}")
            files[(name,int(r["seed"]),r["source"],int(r["budget_pct"]),r["arm"])]=got
    convnext={}
    for name,base,budgets in (("convnext_1_10",ROOT/"raw_predictions/convnext_1_10",(1,10)),
                              ("convnext_3_5_7",ROOT/"raw_predictions/convnext_3_5_7",(3,5,7))):
        campaign="convnext_resnet_matched_campaign_2026-11-28" if name.endswith("1_10") else "convnext_common_midbudgets_2026-12-02"
        for meta_path in base.rglob("*.csv.json"):
            m=json.loads(meta_path.read_text(encoding="utf-8"))
            seed,src,b,arm=int(m["seed"]),m["source"],int(m["budget_pct"]),m["arm"]
            weight=PARENT/campaign/"pairs"/f"seed{seed}"/f"{src}_{b}pct"/"runs"/arm/"best_model.pt"
            if not weight.is_file(): raise FileNotFoundError(weight)
            got=sha(weight)
            if got!=m["checkpoint_sha256"]: raise ValueError(f"ConvNeXt checkpoint hash mismatch: {weight}")
            convnext[(name,seed,src,b,arm)]=got
    report={"status":"PASS","verified_resnet_checkpoints":len(files),"verified_convnext_checkpoints":len(convnext),
            "resnet_nih_corrected_weighted_checkpoints":sum(k[2]=="nih" for k in files),
            "weights_committed":False,"hash":"SHA-256","scope":"local files matched to manifests/metadata; weights are not copied to Git"}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
