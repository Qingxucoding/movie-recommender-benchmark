"""Summarize validation confirmation and freeze all seeds before final testing."""
from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

from validation_workflow import ROOT, atomic_json, check_protection, sha256
from pretest_workflow import (CAMPAIGN, SEARCH, SEEDS, checkpoint_member, choose_negative_group,
                              descriptive, effective_parameters, read_json)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METRICS=["recall@10","ndcg@10","hit@10","mrr@10","precision@10"]


def write_csv(path, rows):
    with path.open("w",encoding="utf-8-sig",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    folder=ROOT/"results"/CAMPAIGN
    assert read_json(folder/"progress.json")["stage"]=="data_complete"
    plan=read_json(folder/"plan.json")
    inputs=read_json(folder/"confirmation_inputs.json")
    check_protection(read_json(folder/"protected_files.json"))
    groups={int(count):[read_json(ROOT/path) for path in paths]
            for count,paths in inputs["neumf_groups"].items()}
    winner=choose_negative_group(groups)
    stats={str(count):{metric:descriptive([r["best_validation"][metric] for r in rows])
                       for metric in METRICS} for count,rows in groups.items()}
    all_rows=[]
    cost_rows=[]
    members={}
    for count,paths in inputs["neumf_groups"].items():
        members[count]={}
        expected_parameters=None
        for path in paths:
            result=read_json(ROOT/path)
            member=checkpoint_member(path)
            if expected_parameters is None:
                expected_parameters=member["effective_parameters"]
            assert member["effective_parameters"]==expected_parameters
            members[count][str(result["training_seed"])]=member
            reused=result["training_seed"]==2026
            all_rows.append({"negative_samples":int(count),"training_seed":result["training_seed"],
                             "reused_from_search":reused,"run_id":result["run_id"],
                             **result["best_validation"],"best_epoch":result["best_epoch"],
                             "epochs_run":result["epochs_run"],"budget_boundary":result["best_at_budget_boundary"]})
            cost_rows.append({"model":"NeuMF","negative_samples":int(count),
                "training_seed":result["training_seed"],"run_id":result["run_id"],
                "reused_from_search":reused,"epochs_run":result["epochs_run"],
                "training_batches":result["training_accounting"]["total_training_batches"],
                **{key:result["timing"][key] for key in ["constructor_seconds","trainer_setup_seconds",
                    "fit_wall_seconds_including_validation","construction_and_fit_wall_seconds",
                    "optimization_seconds","periodic_validation_seconds"]},
                "peak_rss_mib":result["peak_process_rss_mib"]})
    paired=[]
    for seed in SEEDS:
        a=next(r for r in groups[1] if r["training_seed"]==seed)
        b=next(r for r in groups[4] if r["training_seed"]==seed)
        paired.append({"training_seed":seed,"neg1_validation_ndcg@10":a["best_validation"]["ndcg@10"],
                       "neg4_validation_ndcg@10":b["best_validation"]["ndcg@10"],
                       "paired_ndcg_difference":b["best_validation"]["ndcg@10"]-a["best_validation"]["ndcg@10"],
                       "neg1_best_epoch":a["best_epoch"],"neg4_best_epoch":b["best_epoch"]})
    write_csv(folder/"validation_by_seed.csv",all_rows)
    write_csv(folder/"paired_seed_differences.csv",paired)
    summary_rows=[]
    for count in (1,4):
        summary_rows.append({"negative_samples":count,"n_seeds":3,
            **{f"{metric}_{stat}":stats[str(count)][metric][stat] for metric in METRICS
               for stat in ("mean","sample_std")}})
    write_csv(folder/"validation_group_summary.csv",summary_rows)
    ease_reference=read_json(ROOT/inputs["ease_reference"])
    timing_results=[read_json(ROOT/path) for path in inputs["ease_timing_runs"]]
    assert len(timing_results)==5
    for result in timing_results:
        assert all(abs(result["best_validation"][key]-ease_reference["best_validation"][key])<1e-8 for key in METRICS)
        cost_rows.append({"model":"EASE","negative_samples":0,"training_seed":2026,
            "run_id":result["run_id"],"reused_from_search":False,"epochs_run":1,
            "training_batches":result["training_accounting"]["total_training_batches"],
            **{key:result["timing"][key] for key in ["constructor_seconds","trainer_setup_seconds",
                "fit_wall_seconds_including_validation","construction_and_fit_wall_seconds",
                "optimization_seconds","periodic_validation_seconds"]},
            "peak_rss_mib":result["peak_process_rss_mib"]})
    write_csv(folder/"cost_runs.csv",cost_rows)
    cost_summary={}
    for label,rows in [("EASE_five_fresh_repeats",[r for r in cost_rows if r["model"]=="EASE"]),
                       ("NeuMF_neg1_three_seed_runs",[r for r in cost_rows if r["model"]=="NeuMF" and r["negative_samples"]==1]),
                       ("NeuMF_neg4_three_seed_runs",[r for r in cost_rows if r["model"]=="NeuMF" and r["negative_samples"]==4])]:
        cost_summary[label]={key:descriptive([r[key] for r in rows]) for key in
            ["constructor_seconds","trainer_setup_seconds","fit_wall_seconds_including_validation",
             "construction_and_fit_wall_seconds","optimization_seconds","periodic_validation_seconds","peak_rss_mib"]}
    atomic_json(folder/"cost_summary.json",cost_summary)
    # Freeze a popularity model from training interactions only, without evaluating any held-out split.
    split=read_json(ROOT/"data/split_manifest.json")
    with (ROOT/split["splits"]["train"]["file"]).open(encoding="utf-8",newline="") as handle:
        frequencies=Counter(row["item_id:token"] for row in csv.DictReader(handle,delimiter="\t"))
    assert sum(frequencies.values())==80054 and len(frequencies)==1682
    frequency_path=folder/"popularity_train_frequencies.json"
    frequency_model={"definition":"Train interaction counts, ignoring rating values.",
                     "tie_break":"original item ID ascending", "training_split_sha256":split["splits"]["train"]["sha256"],
                     "counts":dict(sorted(frequencies.items(),key=lambda pair:int(pair[0])))}
    if frequency_path.exists():
        assert read_json(frequency_path)==frequency_model
    else:
        atomic_json(frequency_path,frequency_model)
    ease_member=checkpoint_member(inputs["ease_reference"])
    selected_members=members[str(winner)]
    selected_parameters=selected_members["2026"]["effective_parameters"]
    frozen={"schema_version":2,"phase":"confirmation_complete_pending_final_test",
        "frozen_at_utc":datetime.now(timezone.utc).isoformat(),
        "confirmation_campaign":CAMPAIGN,"source_search_selection":plan["search_selection_file"],
        "source_search_selection_sha256":plan["search_selection_sha256"],
        "confirmation_plan":str((folder/"plan.json").relative_to(ROOT)).replace("\\","/"),
        "confirmation_plan_sha256":sha256(folder/"plan.json"),
        "split_manifest_sha256":sha256(ROOT/"data/split_manifest.json"),
        "criterion":"Mean validation NDCG@10 across all predeclared training seeds; exact ties prefer fewer negatives.",
        "selected":{
            "Popularity":{"frequency_file":str(frequency_path.relative_to(ROOT)).replace("\\","/"),
                          "frequency_file_sha256":sha256(frequency_path),"training_interactions":80054,
                          "tie_break":"original item ID ascending"},
            "EASE":{"parameters":ease_member["effective_parameters"],"member":ease_member,
                    "validation":ease_reference["best_validation"]},
            "NeuMF":{"parameters":selected_parameters,"negative_samples_per_positive":winner,
                     "training_seeds":SEEDS,"members":selected_members,
                     "confirmation_validation_summary":stats[str(winner)],
                     "selection_uses_all_seeds":True}},
        "all_confirmation_members":members,
        "test_used_for_selection":False,"final_test_executed":False,
        "pilot_test_results_previously_observed":True,
        "test_protocol":{"mode":"full_catalog","mask":"training+validation history",
                         "topk":10,"metrics":METRICS,"neumf_aggregation":"all three seeds, mean and sample SD"}}
    frozen_path=folder/"frozen_selection_v2.json"
    if frozen_path.exists():
        previous=read_json(frozen_path)
        assert previous["selected"]==frozen["selected"] and previous["split_manifest_sha256"]==frozen["split_manifest_sha256"]
        frozen=previous
    else:
        atomic_json(frozen_path,frozen)
    jobs=[{"evaluation_id":"popularity_final","model":"Popularity"},
          {"evaluation_id":"ease_lambda500_final","model":"EASE"}]
    jobs.extend({"evaluation_id":f"neumf_neg{winner}_s{seed}_final","model":"NeuMF","training_seed":seed} for seed in SEEDS)
    final_plan={"selection_file":str(frozen_path.relative_to(ROOT)).replace("\\","/"),
                "selection_sha256":sha256(frozen_path),"evaluations":jobs,"executed":False,
                "boundary":"Prepared only. This pretest workflow never invokes the final-test entry point."}
    atomic_json(folder/"final_test_plan.json",final_plan)
    boundary=[r["run_id"] for records in groups.values() for r in records if r["best_at_budget_boundary"]]
    confirmation={"selected_negative_samples":winner,"training_seeds":SEEDS,
                  "groups":stats,"paired_differences":paired,
                  "neg4_improved_seeds":sum(r["paired_ndcg_difference"]>0 for r in paired),
                  "budget_boundary_runs":boundary,"test_metrics_computed":False}
    atomic_json(folder/"confirmation_summary.json",confirmation)
    # Figures use validation data and observed costs only.
    figures=folder/"figures"; figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "figure.facecolor":"white","savefig.facecolor":"white"})
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.4),layout="constrained")
    colors=["#3264a8","#cb7037"]
    means=[stats[str(c)]["ndcg@10"]["mean"] for c in (1,4)]
    deviations=[stats[str(c)]["ndcg@10"]["sample_std"] for c in (1,4)]
    axes[0].bar([0,1],means,yerr=deviations,color=colors,width=.55,capsize=6)
    for x,count in enumerate((1,4)):
        vals=[r["best_validation"]["ndcg@10"] for r in groups[count]]
        axes[0].scatter([x-.08,x,x+.08],vals,color="#222222",s=22,zorder=4)
        axes[0].text(x,means[x]+deviations[x]+.006,f'{means[x]:.4f}',ha="center",fontsize=10)
    axes[0].set(xticks=[0,1],xticklabels=["1 negative","4 negatives"],ylabel="Validation NDCG@10",
                ylim=(0,max(means)+max(deviations)+.035),title="Mean +/- sample SD, three seeds")
    for row,color in zip(paired,["#3264a8","#cb7037","#438962"]):
        axes[1].plot([1,4],[row["neg1_validation_ndcg@10"],row["neg4_validation_ndcg@10"]],
                     "o-",color=color,label=f'Seed {row["training_seed"]}')
    axes[1].set(xticks=[1,4],xlabel="Negatives per positive",ylabel="Validation NDCG@10",title="Paired-seed comparison")
    axes[1].legend(frameon=False)
    for ax in axes: ax.grid(axis="y",alpha=.2); ax.set_axisbelow(True)
    for suffix in ("png","svg"): fig.savefig(figures/f"paired_seed_validation.{suffix}",dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.5,4.3),layout="constrained")
    x=np.arange(5); bottom=np.zeros(5)
    for key,label,color in [("constructor_seconds","Model construction","#3264a8"),
                             ("trainer_setup_seconds","Trainer setup","#999999"),
                             ("fit_wall_seconds_including_validation","Fit incl. validation","#cb7037")]:
        values=[r["timing"][key] for r in timing_results]
        ax.bar(x,values,bottom=bottom,label=label,color=color,width=.65); bottom+=values
    ax.set(xticks=x,xticklabels=[f"Repeat {i}" for i in range(1,6)],ylabel="Wall-clock seconds",
           title="EASE: five fresh process cost repetitions")
    ax.set_ylim(0,float(bottom.max())*1.4)
    ax.legend(frameon=False,fontsize=9,loc="upper right"); ax.grid(axis="y",alpha=.2); ax.set_axisbelow(True)
    for suffix in ("png","svg"): fig.savefig(figures/f"ease_cost_repeats.{suffix}",dpi=180)
    plt.close(fig)
    print(json.dumps({"selected_negative_samples":winner,"validation_summary":stats,
                      "paired_differences":paired,"final_test_executed":False},ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
