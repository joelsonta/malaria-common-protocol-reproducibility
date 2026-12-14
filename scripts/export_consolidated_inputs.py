#!/usr/bin/env python3
"""Export paper inputs/metadata from the verified consolidation, without old CSVs."""
import argparse,csv,hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"results/consolidated_v1_2"
INPUTS=ROOT/"inputs"

def rows(path):
    with path.open(encoding="utf-8",newline="") as f: return list(csv.DictReader(f))
def write(path,records,fields=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    if fields is None: fields=list(dict.fromkeys(k for r in records for k in r))
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n",extrasaction="ignore");w.writeheader();w.writerows(records)
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--output-dir",type=Path,default=INPUTS);args=parser.parse_args();outdir=args.output_dir
    outdir.mkdir(parents=True,exist_ok=True)
    ssl=rows(DATA/"transfer_scores_all_budgets.csv")
    supervised=rows(DATA/"supervised_100_scores.csv")
    metadata_fields=["architecture","context","budget_pct","seed","source","target","arm","precision",
                     "phase1_epochs","phase2_epochs","source_split_sha256","target_split_sha256",
                     "target_test_ids_sha256","checkpoint_sha256","source_threshold","source_validation_id",
                     "source_validation_ids_sha256","source_validation_split_sha256","source_validation_prediction_sha256",
                     "protocol_sha256","code_sha256","preprocessing_json","tta_views","cudnn_benchmark",
                     "sampler","checkpoint_selection","prediction_file","raw_score_sha256","results_sha256","status"]
    config={"version":"1.2.0","builder":"scripts/build_consolidated_paper.py",
            "analysis":"scripts/consolidate_authorized_outputs.py",
            "authorized_prediction_sources":[
                "raw_predictions/resnet18_1_10_false/","raw_predictions/resnet18_3_5_7_false/",
                "raw_predictions/convnext_1_10/","raw_predictions/convnext_3_5_7/","raw_predictions/supervised_100/"],
            "consolidated_transfer":"../results/consolidated_v1_2/transfer_scores_all_budgets.csv",
            "consolidated_supervised":"../results/consolidated_v1_2/supervised_100_scores.csv",
            "inputs":{
                "resnet18_transfer":{"scores":"resnet18_transfer.csv","metadata":"resnet18_transfer_metadata.csv"},
                "convnext_tiny_transfer":{"scores":"convnext_tiny_transfer.csv","metadata":"convnext_tiny_transfer_metadata.csv"},
                "resnet18_supervised_100_transfer":{"scores":"resnet_100pct_transfer_metrics.csv","metadata":"resnet18_100pct_transfer_metadata.csv"},
                "convnext_tiny_supervised_100_transfer":{"scores":"convnext_100pct_transfer_metrics.csv","metadata":"convnext_tiny_100pct_transfer_metadata.csv"},
                "resnet18_supervised_100_in_domain":{"scores":"resnet_100pct_in_domain_metrics.csv","metadata":"resnet18_100pct_in_domain_metadata.csv"},
                "convnext_tiny_supervised_100_in_domain":{"scores":"convnext_100pct_in_domain_metrics.csv","metadata":"convnext_tiny_100pct_in_domain_metadata.csv"}},
            "notes":["Only per-image authorized prediction archives are metric sources.",
                     "No historical SSL in-domain score is included; its raw prediction archive was not retained in the authorized sources.",
                     "ConvNeXt 3/5/7 was re-evaluated on 2026-12-15 with cudnn.benchmark=False using the retained checkpoints; no training was run.",
                     "The ConvNeXt 3/5/7 evaluation uses the frozen 2026-12-02 cross-domain plan; the dated statistical plan is unchanged."]}
    (outdir/"inputs.json").write_text(json.dumps(config,indent=2)+"\n",encoding="utf-8")
    for arch in ("resnet18","convnext_tiny"):
        ar=[r for r in ssl if r["architecture"]==arch]
        keys=sorted({(int(r["seed"]),r["source"],r["target"],int(r["budget_pct"])) for r in ar})
        paired=[]
        for seed,src,tgt,b in keys:
            block={r["arm"]:r for r in ar if (int(r["seed"]),r["source"],r["target"],int(r["budget_pct"]))==(seed,src,tgt,b)}
            for metric in ("auc","ap","f1_zeroshot","f1_recal"):
                paired.append(dict(seed=seed,source=src,target=tgt,budget_pct=b,metric=metric,
                                   fixmatch=block["fixmatch"][metric],sham=block["sham"][metric]))
        results=outdir/f"{arch}_transfer.csv";write(results,paired)
        bykey={(int(r["seed"]),r["source"],r["target"],int(r["budget_pct"]),r["arm"]):r for r in ar}
        meta=[]
        for k,r in sorted(bykey.items()):
            meta.append(dict(architecture=arch,context="transfer",budget_pct=k[3],seed=k[0],source=k[1],target=k[2],arm=k[4],
                             precision="cuda_bfloat16_no_grad_scaler",phase1_epochs=5,phase2_epochs=20,
                             source_split_sha256=r["source_split_sha256"],target_split_sha256=r["target_split_sha256"],
                             target_test_ids_sha256=r["target_test_ids_sha256"],checkpoint_sha256=r["checkpoint_sha256"],
                             source_threshold=r["source_threshold"],source_validation_id=r["source_validation_id"],
                             source_validation_ids_sha256=r.get("source_validation_ids_sha256",""),
                             source_validation_split_sha256=r.get("source_validation_split_sha256",""),
                             source_validation_prediction_sha256=r.get("source_validation_prediction_sha256",""),
                             protocol_sha256=r["protocol_sha256"],code_sha256=r["code_sha256"],
                             preprocessing_json=r["preprocessing_json"],tta_views=r["tta_views"],cudnn_benchmark=r["cudnn_benchmark"],
                             sampler="weighted",checkpoint_selection="strict max source-val ROC-AUC, 25 fixed epochs",
                             prediction_file=r["prediction_file"],raw_score_sha256=r["raw_score_sha256"],
                             results_sha256=sha(results),status="validated_ids_labels_splits_and_checkpoint_sha"))
        write(outdir/f"{arch}_transfer_metadata.csv",meta,metadata_fields)
    # The supervised transfer/in-domain table comes exclusively from the 100% NPZ archives.
    for arch,short in (("resnet18","resnet"),("convnext_tiny","convnext")):
        for context in ("transfer","in_domain"):
            block=[r for r in supervised if r["architecture"]==arch and r["context"]==context]
            output=outdir/f"{short}_100pct_{context}_metrics.csv"
            write(output,[{k:r[k] for k in ("architecture","seed","source","target","budget_pct","n_test","auc","ap","f1_zeroshot","f1_recal","source_threshold","checkpoint_sha256","source_split_sha256","target_split_sha256","target_test_ids_sha256","prediction_file")} for r in block])
            meta=[]
            for r in block:
                meta.append({"architecture":arch,"context":context,"budget_pct":100,"seed":r["seed"],
                             "source":r["source"],"target":r["target"],"arm":"supervised_100",
                             "source_split_sha256":r["source_split_sha256"],"target_split_sha256":r["target_split_sha256"],
                             "target_test_ids_sha256":r["target_test_ids_sha256"],"checkpoint_sha256":r["checkpoint_sha256"],
                             "source_threshold":r["source_threshold"],"source_validation_id":r["source_validation_id"],
                             "source_validation_prediction_sha256":r["source_validation_prediction_sha256"],
                             "protocol_sha256":r["protocol_sha256"],"code_sha256":r["code_sha256"],
                             "preprocessing_json":r["preprocessing_json"],"cudnn_benchmark":r["cudnn_benchmark"],
                             "tta_views":r["tta_views"],"prediction_file":r["prediction_file"],
                             "raw_score_sha256":r["raw_score_sha256"],"results_sha256":sha(output),
                             "status":"validated_ids_labels_splits_checkpoint_and_source_threshold"})
            write(outdir/f"{arch}_100pct_{context}_metadata.csv",meta)
    print("Exported five-budget per-image-derived inputs and metadata; supervised 100% inputs refreshed.")

if __name__=="__main__":main()
