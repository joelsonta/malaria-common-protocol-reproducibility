#!/usr/bin/env python3
"""Build five-budget article tables and figures from consolidated authorized outputs."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"results/consolidated_v1_2"
RELEASE=ROOT/"malaria_ssl_budget_matched_reproducibility-v1.0.0"
SEEDS=(42,2024,123,314,7); DATASETS=("iml","nih","bbbc041","plasmocount"); BUDGETS=(1,3,5,7,10)
COLORS={"resnet18":"#0072B2","convnext_tiny":"#D55E00"}
NAMES={"resnet18":"ResNet-18","convnext_tiny":"ConvNeXt-Tiny"}

def savefig(fig,out,name,values):
    plt.rcParams.update({"svg.hashsalt":"malaria-common-protocol-v1.2.0","pdf.fonttype":42,"font.size":9})
    fig.savefig(out/f"{name}.pdf",bbox_inches="tight",metadata={"Creator":"build_consolidated_paper.py","CreationDate":None})
    fig.savefig(out/f"{name}.svg",bbox_inches="tight",metadata={"Creator":"build_consolidated_paper.py","Date":None})
    svg=out/f"{name}.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines())+"\n",encoding="utf-8")
    values.to_csv(out/f"{name}_values.csv",index=False,float_format="%.12g")
    plt.close(fig)

def write_frame(frame,out,name):
    frame.to_csv(out/f"{name}.csv",index=False,na_rep="Not available",float_format="%.12g")
    def esc(v):
        if pd.isna(v): return "Not available"
        if isinstance(v,(float,np.floating)): s=f"{v:.4f}"
        else: s=str(v)
        for old,new in (("\\","\\textbackslash{}"),("_",r"\_"),("%",r"\%"),("&",r"\&"),("#",r"\#")):
            s=s.replace(old,new)
        return s
    cols="l"*len(frame.columns)
    lines=[r"\begin{tabular}{"+cols+r"}",r"\hline", " & ".join(esc(x) for x in frame.columns)+r" \\",r"\hline"]
    for row in frame.itertuples(index=False,name=None): lines.append(" & ".join(esc(x) for x in row)+r" \\")
    lines += [r"\hline",r"\end{tabular}"]
    (out/f"{name}.tex").write_text("\n".join(lines)+"\n",encoding="utf-8")

def main():
    p=argparse.ArgumentParser();p.add_argument("--config",type=Path,default=ROOT/"inputs/inputs.json");p.add_argument("--output",type=Path,default=DATA/"paper_assets");a=p.parse_args()
    cfg=json.loads(a.config.read_text(encoding="utf-8")); config_base=a.config.resolve().parent
    data_transfer=(config_base/cfg["consolidated_transfer"]).resolve()
    data_supervised=(config_base/cfg["consolidated_supervised"]).resolve()
    if a.output.exists(): raise SystemExit(f"Refusing existing output directory: {a.output}")
    a.output.mkdir(parents=True)
    ssl=pd.read_csv(data_transfer)
    sup=pd.read_csv(data_supervised)
    DATA_DIR=data_transfer.parent
    dirs=pd.read_csv(DATA_DIR/"fixmatch_sham_direction_effects.csv")
    seedfx=pd.read_csv(DATA_DIR/"fixmatch_sham_seed_effects.csv")
    f1fx=pd.read_csv(DATA_DIR/"fixmatch_sham_f1_effects.csv")
    tests=pd.read_csv(DATA_DIR/"statistical_tests.csv")
    tests["budget_key"]=tests.budget_pct.astype(str)
    # Long-form metric rows, one per run/arm/direction. No historical transfer CSV is read.
    absolute=ssl.melt(id_vars=[c for c in ssl.columns if c not in ("auc","ap","f1_zeroshot","f1_recal")],
                      value_vars=["auc","ap","f1_zeroshot","f1_recal"],var_name="metric",value_name="score")
    supers=sup.melt(id_vars=[c for c in sup.columns if c not in ("auc","ap","f1_zeroshot","f1_recal")],
                    value_vars=["auc","ap","f1_zeroshot","f1_recal"],var_name="metric",value_name="score")
    absolute_all=pd.concat([absolute,supers],ignore_index=True)

    # Main transfer table: primary 1/10% effects only; intermediate budgets are explicitly supplementary.
    main=[]
    for arch in NAMES:
        for b in (1,10):
            for metric in ("auc","ap"):
                q=tests[(tests.architecture==arch)&(tests.budget_key==str(b))&(tests.metric==metric)&(tests.family==f"{arch}_primary_m5")].iloc[0]
                pair=ssl[(ssl.architecture==arch)&(ssl.budget_pct==b)]
                vals=pair.groupby("arm")[metric].mean()
                main.append(dict(architecture=arch,budget_pct=b,metric=metric,fixmatch_mean=vals["fixmatch"],
                                 sham_mean=vals["sham"],paired_effect=q["mean"],ci95_low=q["ci95_low"],ci95_high=q["ci95_high"],
                                 p_raw=q["p_raw"],p_holm=q["p_holm"],holm_family=q["family"],n_seeds=5))
    for b in (1,10):
        for metric in ("auc","ap"):
            q=tests[(tests.family=="architecture_primary_m4")&(tests.budget_key==str(b))&(tests.metric==metric)].iloc[0]
            main.append(dict(architecture="convnext_tiny_minus_resnet18",budget_pct=b,metric=metric,
                             fixmatch_mean=np.nan,sham_mean=np.nan,paired_effect=q["mean"],ci95_low=q["ci95_low"],
                             ci95_high=q["ci95_high"],p_raw=q["p_raw"],p_holm=q["p_holm"],holm_family=q["family"],n_seeds=5))
    write_frame(pd.DataFrame(main),a.output,"table_3_transfer_primary")
    write_frame(absolute_all,a.output,"supplement_absolute_scores")
    write_frame(tests,a.output,"supplement_statistical_tests")
    write_frame(dirs,a.output,"supplement_direction_effects_by_seed")
    write_frame(seedfx,a.output,"supplement_seed_effects")
    write_frame(f1fx,a.output,"supplement_f1_effects")

    # Frozen split table comes only from the pinned release.
    split=[]
    for seed in SEEDS:
        for ds in DATASETS:
            import gzip
            rows=list(csv.DictReader(gzip.open(RELEASE/f"data/splits/seed{seed}/{ds}/annotations.csv.gz","rt",encoding="utf-8-sig",newline="")))
            for part in ("train","val","test"):
                for label in (0,1):
                    block=[r for r in rows if r["split"]==part and r["label"]==str(label)]
                    split.append(dict(seed=seed,dataset=ds,split=part,label=label,budget_pct="",n=len(block)))
            train=[r for r in rows if r["split"]=="train" and r["label"] in ("0","1")]
            for budget in BUDGETS+(100,):
                for label in (0,1):
                    block=[r for r in train if r["label"]==str(label) and int(r["label_tier"])<=budget]
                    split.append(dict(seed=seed,dataset=ds,split="train_labeled",label=label,budget_pct=budget,n=len(block)))
    split_frame=pd.DataFrame(split)
    table1=split_frame.groupby(["dataset","split","label","budget_pct"],dropna=False).agg(n_min=("n","min"),n_max=("n","max"),n_seed_values=("n","nunique")).reset_index()
    write_frame(table1,a.output,"table_1_splits")
    write_frame(split_frame,a.output,"supplement_splits_by_seed")
    # Supervised 100% in-domain results are the only in-domain scores included: legacy SSL in-domain files lack their source predictions.
    domain=sup[sup.context=="in_domain"].copy()
    write_frame(domain,a.output,"supplement_in_domain_supervised_100")

    # Figure 1 is a data-independent protocol schematic, retained in monochrome.
    fig,ax=plt.subplots(figsize=(10,2.3));ax.axis("off")
    stages=[("Frozen splits","4 datasets · 5 seeds"),("Train","5 + 20 fixed epochs\nBF16"),("Evaluate","12 transfer directions\n11-view TTA"),("Analyze","5 seeds as units\nHolm by frozen family")]
    for i,(title,sub) in enumerate(stages):
        x=.02+i*.25
        ax.add_patch(plt.Rectangle((x,.25),.21,.52,fill=False,edgecolor="black",linewidth=1.4,transform=ax.transAxes))
        ax.text(x+.105,.57,title,ha="center",va="center",weight="bold",transform=ax.transAxes)
        ax.text(x+.105,.39,sub,ha="center",va="center",fontsize=8,transform=ax.transAxes)
        if i<3: ax.annotate("",xy=(x+.245,.51),xytext=(x+.215,.51),xycoords=ax.transAxes,arrowprops=dict(arrowstyle="->",color="black"))
    savefig(fig,a.output,"figure_1_protocol",pd.DataFrame(stages,columns=["stage","description"]))

    # Figure 2: only verified supervised 100% in-domain scores are available in allowed inputs.
    fig,ax=plt.subplots(figsize=(8,4.2)); x=np.arange(len(DATASETS)); width=.34
    for i,arch in enumerate(NAMES):
        q=domain[domain.architecture==arch].groupby("target").auc.agg(["mean","std"]).reindex(DATASETS)
        ax.bar(x+(i-.5)*width,q["mean"],width,label=NAMES[arch],color=COLORS[arch],yerr=q["std"],capsize=3)
    ax.set_xticks(x,DATASETS);ax.set_ylim(0,1.03);ax.set_ylabel("ROC-AUC");ax.set_title("Supervised reference, 100% labels · in-domain")
    ax.legend(frameon=False);ax.grid(axis="y",alpha=.2)
    savefig(fig,a.output,"figure_2_in_domain",domain[["architecture","seed","target","auc","ap","f1_zeroshot"]].rename(columns={"target":"dataset"}))

    # Figure 3: FixMatch minus sham AUC, five equally weighted directions then five seed units.
    fig,ax=plt.subplots(figsize=(8,4.6)); q=tests[tests.metric.eq("auc") & tests.contrast.eq("fixmatch_minus_sham") & tests.budget_key.isin([str(b) for b in BUDGETS])].copy()
    # budget_pct is read as a string because the same column also contains
    # the non-numeric contrast label "1_minus_10". Convert the numeric subset
    # before reindexing with integer BUDGETS; otherwise pandas silently emits
    # all-NaN rows and the figure's values CSV is blank.
    q["budget_pct"] = pd.to_numeric(q["budget_pct"], errors="raise").astype(int)
    offsets={"resnet18":-.12,"convnext_tiny":.12}
    vals=[]
    for arch in NAMES:
        qq=q[q.architecture==arch].set_index("budget_pct").reindex(BUDGETS)
        for b,r in qq.iterrows(): vals.append(dict(architecture=arch,budget_pct=b,mean=r["mean"],ci95_low=r["ci95_low"],ci95_high=r["ci95_high"],family=r["family"],p_holm=r["p_holm"]))
        ax.errorbar(np.array(BUDGETS)+offsets[arch],qq["mean"],yerr=[qq["mean"]-qq["ci95_low"],qq["ci95_high"]-qq["mean"]],fmt="o-",capsize=3,color=COLORS[arch],label=NAMES[arch])
    ax.axhline(0,color="black",linewidth=.8);ax.set_xticks(BUDGETS,[f"{b}%" for b in BUDGETS]);ax.set_xlabel("Labeled training budget");ax.set_ylabel("Δ ROC-AUC (FixMatch − sham)");ax.legend(frameon=False);ax.grid(alpha=.2)
    savefig(fig,a.output,"figure_3_transfer_auc",pd.DataFrame(vals))

    # Figure 4: directional AUC effects averaged over seeds with seed-level spread reported in the CSV.
    dauc=dirs[(dirs.metric=="auc") & dirs.budget_pct.isin(BUDGETS)].groupby(["architecture","budget_pct","source","target"]).difference.agg(["mean","std"]).reset_index()
    fig,axes=plt.subplots(2,5,figsize=(16,6),sharex=True,sharey=True)
    for i,arch in enumerate(NAMES):
        for j,b in enumerate(BUDGETS):
            ax=axes[i,j]; sub=dauc[(dauc.architecture==arch)&(dauc.budget_pct==b)]
            mat=pd.DataFrame(index=DATASETS,columns=DATASETS,dtype=float)
            for r in sub.itertuples(): mat.loc[r.source,r.target]=r.mean
            im=ax.imshow(mat.astype(float),vmin=-.2,vmax=.2,cmap="RdBu",aspect="auto")
            ax.set_xticks(range(4),DATASETS,rotation=50,ha="right",fontsize=7);ax.set_yticks(range(4),DATASETS,fontsize=7)
            ax.set_title(f"{NAMES[arch]} · {b}%",fontsize=9)
            for y in range(4):
                for x2 in range(4):
                    v=mat.iloc[y,x2]
                    if np.isfinite(v): ax.text(x2,y,f"{v:+.2f}",ha="center",va="center",fontsize=7)
                    else: ax.text(x2,y,"—",ha="center",va="center",fontsize=8)
    fig.colorbar(im,ax=axes.ravel().tolist(),label="Δ ROC-AUC (FixMatch − sham)",shrink=.85)
    savefig(fig,a.output,"figure_4_transfer_directions",dauc)

    # Figure 5: the 1% zero-shot F1 summary is secondary/pre-specified; remaining F1 summaries are descriptive.
    ff=f1fx.copy()
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True); val=[]
    for ax,metric,title in zip(axes,("f1_zeroshot","f1_recal"),("Source-val threshold","Target-val recalibration")):
        for arch in NAMES:
            qq=ff[(ff.architecture==arch)&(ff.metric==metric)].set_index("budget_pct").reindex(BUDGETS)
            for b,r in qq.iterrows(): val.append(dict(architecture=arch,budget_pct=b,metric=metric,mean=r["mean"],ci95_low=r["ci95_low"],ci95_high=r["ci95_high"],inference=r["status"]))
            ax.errorbar(BUDGETS,qq["mean"],yerr=[qq["mean"]-qq["ci95_low"],qq["ci95_high"]-qq["mean"]],fmt="o-",capsize=3,color=COLORS[arch],label=NAMES[arch])
        ax.axhline(0,color="black",linewidth=.8);ax.set_xticks(BUDGETS,[f"{b}%" for b in BUDGETS]);ax.set_title(title);ax.grid(alpha=.2)
    axes[0].set_ylabel("Δ F1 (FixMatch − sham)");axes[1].legend(frameon=False)
    savefig(fig,a.output,"figure_5_transfer_f1",pd.DataFrame(val))

    (a.output/"legendes.md").write_text(
        "# Légendes des figures\n\n"
        "1. Chaîne du protocole commun ; dessin en noir et blanc, sans résultat expérimental.\n"
        "2. ROC-AUC en domaine pour les références supervisées à 100 %, recalculée depuis les 40 prédictions autorisées. Les anciennes sorties SSL en domaine sont exclues faute de fichier brut vérifiable.\n"
        "3. Différences FixMatch − sham en ROC-AUC, moyennes égales sur les 12 directions par seed ; IC t à 95 % sur cinq seeds. Budgets intermédiaires selon leur famille Holm à six tests.\n"
        "4. Différences ROC-AUC FixMatch − sham par direction, moyennées descriptivement sur les cinq seeds. La diagonale est vide.\n"
        "5. Différences de F1 zero-shot et recalibré sur validation cible ; descriptif, hors familles confirmatoires.\n\n"
        "Toutes les sorties transférées utilisent `cudnn.benchmark=False`. Les panneaux ConvNeXt 3/5/7 proviennent de la réévaluation du 15 décembre 2026 sur les checkpoints conservés.\n",encoding="utf-8")
    family_text=(
        "# Rapport statistique consolidé — current main\n\n"
        "Toutes les métriques sont recalculées depuis les archives d'images autorisées. Chaque seed contribue une moyenne à poids égal sur les 12 directions; `n=5`, test t bilatéral, IC 95 % de Student non ajusté. Holm est appliqué séparément selon les familles datées.\n\n"
        "- Analyse principale par architecture : Holm m=5 (AUC 1 %, AP 1 %, AUC 10 %, AP 10 %, contraste AUC 1 % − 10 %).\n"
        "- Comparaison principale : Holm m=4 (contrastes ConvNeXt − ResNet en AUC/AP à 1 % et 10 %).\n"
        "- Extension par architecture : Holm m=6 (AUC/AP à 3 %, 5 %, 7 %).\n"
        "- Comparaison interarchitectures complémentaire : Holm m=6 (contrastes ConvNeXt − ResNet en AUC/AP à 3 %, 5 %, 7 %).\n\n"
        "F1 zero-shot à 1 % est secondaire préspécifié et donné sans correction de multiplicité; le F1 zero-shot aux autres budgets et le F1 recalibré sont descriptifs/exploratoires. Leurs effets, IC et p brutes sont dans `supplement_f1_effects.csv`, hors des familles Holm. Les valeurs et p ajustées des familles figées sont dans `supplement_statistical_tests.csv`; les cinq valeurs par seed figurent dans `supplement_seed_effects.csv` et `architecture_contrast_seed_effects.csv`. Les directions ne sont pas traitées comme répétitions indépendantes.\n\n"
        "## Configuration d'évaluation\n\n"
        "Les quatre groupes d'évaluations SSL en transfert utilisent `cudnn.benchmark=False`; les références supervisées à 100 % conservent leur réglage consigné. Les 360 prédictions ConvNeXt 3/5/7 ont été réévaluées le 15 décembre 2026 avec les checkpoints conservés, sans entraînement. Les prédictions, IDs, labels, splits et SHA des checkpoints ont été vérifiés. Les plans statistiques datés sont inchangés.\n\n"
        "Les poids des checkpoints ne sont pas distribués. Les 400 poids locaux des runs SSL ont été comparés aux SHA-256 enregistrés; les archives supervisées à 100 % se recoupent par SHA de checkpoint entre validation source et évaluations, mais leurs fichiers de poids n'étaient pas disponibles pour une vérification locale indépendante. Les seuils source des archives SSL sont consignés avec leurs identifiants/hachages; les prédictions source-validation sous-jacentes ne font pas partie des 1 400 fichiers publiés, donc le seuil ne peut pas être recalculé depuis ce bundle seul.\n\n"
        "Les sorties de transfert en domaine FixMatch/sham historiques ont été exclues : leurs fichiers bruts ne figurent pas dans les sources autorisées. La figure en domaine contient uniquement les références supervisées 100 % vérifiées.\n")
    # Render the full test table, including unadjusted intervals and raw/adjusted p values.
    report_table=["\n| Famille | Contraste | Budget | Métrique | Effet moyen [IC 95 %] | p brute | p Holm |","|---|---|---:|---|---:|---:|---:|"]
    for r in tests.itertuples(index=False):
        report_table.append(f"| {r.family} | {r.architecture} | {r.budget_pct} | {r.metric} | {r.mean:+.6f} [{r.ci95_low:+.6f}, {r.ci95_high:+.6f}] | {r.p_raw:.6g} | {r.p_holm:.6g} |")
    (a.output/"statistical_report.md").write_text(family_text+"\n"+"\n".join(report_table)+"\n",encoding="utf-8")
    (a.output/"inputs_used.json").write_text(json.dumps({"prediction_sources":[
        "raw_predictions/resnet18_1_10_false","raw_predictions/resnet18_3_5_7_false",
        "raw_predictions/convnext_1_10","raw_predictions/convnext_3_5_7","raw_predictions/supervised_100"],
        "validated_ssl_cells":1200,"validated_supervised_scored_cells":160,
        "no_historical_prediction_or_statistics_used":True,
        "evaluation_setting":"cudnn.benchmark=False for all four retained SSL transfer groups; supervised 100% references retain their recorded setting",
        "convnext_midbudget_rerun":"2026-12-15; 360 cross-domain files; retained checkpoints; no training"},indent=2)+"\n",encoding="utf-8")
    print(f"Built five-budget figures/tables in {a.output}")

if __name__=="__main__": main()
