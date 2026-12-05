"""Audit the five frozen final evaluations and summarize results without fitting models."""
from __future__ import annotations

from collections import defaultdict
import csv
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import statistics

from validation_workflow import ROOT,atomic_json,check_protection,sha256
from pretest_workflow import CAMPAIGN,SEEDS,read_json,resolve_confirmed_model
from evaluate_confirmed_selection import check_readiness
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METRICS=["recall@10","ndcg@10","hit@10","mrr@10","precision@10"]


def write_csv(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def raw_rows(name):
    split=read_json(ROOT/"data/split_manifest.json")
    path=ROOT/split["splits"][name]["file"]
    assert sha256(path)==split["splits"][name]["sha256"]
    with path.open(encoding="utf-8",newline="") as handle:
        return list(csv.DictReader(handle,delimiter="\t"))


def main():
    folder=ROOT/"results"/CAMPAIGN
    output=folder/"final_evaluations"
    plan=read_json(folder/"final_test_plan.json")
    selection=ROOT/plan["selection_file"]
    check_readiness(selection)
    check_protection(read_json(folder/"protected_files.json"))
    assert len(plan["evaluations"])==5 and sha256(selection)==plan["selection_sha256"]
    sets={}
    for name in ("train","valid","test"):
        by_user=defaultdict(set)
        for row in raw_rows(name): by_user[row["user_id:token"]].add(row["item_id:token"])
        sets[name]=by_user
    assert sum(map(len,sets["test"].values()))==9975
    cases=[];audits=[];per_user_results={};recommendation_rows={}
    for job in plan["evaluations"]:
        directory=output/job["evaluation_id"]
        result=read_json(directory/"result.json")
        _,_,member=resolve_confirmed_model(selection,job["model"],job.get("training_seed"))
        assert result["phase"]=="final_test" and result["selection_sha256"]==sha256(selection)
        assert result["model"]==job["model"] and not result["training_performed"]
        if member:
            assert result["selected_run_id"]==member["run_id"]
            assert result["training_seed"]==member["training_seed"]
        with (directory/"test_recommendations.csv").open(encoding="utf-8",newline="") as handle:
            recs=list(csv.DictReader(handle))
        by_user=defaultdict(list)
        for row in recs: by_user[row["user_id"]].append(row)
        assert len(recs)==9430 and len(by_user)==943
        calculated=[]
        for user,rows in by_user.items():
            rows.sort(key=lambda r:int(r["rank"]));items=[r["item_id"] for r in rows]
            assert [int(r["rank"]) for r in rows]==list(range(1,11))
            assert len(set(items))==10 and not set(items)&(sets["train"][user]|sets["valid"][user])
            assert "0" not in items and "[PAD]" not in items
            positives=sets["test"][user];hits=[int(item in positives) for item in items]
            assert hits==[int(r["is_test_positive"]) for r in rows]
            first=next((index+1 for index,h in enumerate(hits) if h),None)
            calculated.append({"user_id":user,"recall@10":sum(hits)/len(positives),
                "ndcg@10":sum(h/math.log2(i+2) for i,h in enumerate(hits))/sum(1/math.log2(i+2) for i in range(min(10,len(positives)))),
                "hit@10":float(any(hits)),"mrr@10":1/first if first else 0.,"precision@10":sum(hits)/10})
        independent={metric:statistics.mean(r[metric] for r in calculated) for metric in METRICS}
        error=max(abs(independent[metric]-result["test_result"][metric]) for metric in METRICS)
        assert error<1e-6
        cases.append({"evaluation_id":job["evaluation_id"],"model":job["model"],
                      "training_seed":result["training_seed"],**result["test_result"],
                      "evaluation_pipeline_seconds":result["evaluation_pipeline_seconds"]})
        per_user_results[job["evaluation_id"]]={r["user_id"]:r for r in calculated}
        recommendation_rows[job["evaluation_id"]]=recs
        audits.append({"evaluation_id":job["evaluation_id"],"users":943,"recommendations":9430,
                       "metric_max_abs_difference":error,"history_and_padding_excluded":True,
                       "result_sha256":sha256(directory/"result.json"),
                       "recommendations_sha256":sha256(directory/"test_recommendations.csv"),
                       "per_user_sha256":sha256(directory/"test_per_user.csv")})
    assert sorted(r["training_seed"] for r in cases if r["model"]=="NeuMF")==SEEDS
    aggregate=[]
    for model in ("Popularity","EASE","NeuMF"):
        rows=[r for r in cases if r["model"]==model]
        aggregate.append({"model":model,"n_evaluations":len(rows),
            **{f"{metric}_{stat}":(statistics.mean(r[metric] for r in rows) if stat=="mean" else
                                      statistics.stdev(r[metric] for r in rows) if len(rows)>1 else None)
               for metric in METRICS for stat in ("mean","sample_std")}})
    write_csv(output/"test_by_evaluation.csv",cases)
    write_csv(output/"test_model_summary.csv",aggregate)
    atomic_json(output/"test_model_summary.json",aggregate)
    # Exploratory groups use training history only. They do not change model selection.
    users=sorted(sets["train"],key=int)
    counts=np.array([len(sets["train"][user]) for user in users])
    cutpoints=np.quantile(counts,[.25,.5,.75]).tolist()
    group_index=np.digitize(counts,cutpoints,right=True)
    group_rows=[]
    for index in range(4):
        members=[user for user,g in zip(users,group_index) if g==index]
        row={"group":f"Q{index+1}","users":len(members),
             "train_interactions_min":min(len(sets["train"][u]) for u in members),
             "train_interactions_max":max(len(sets["train"][u]) for u in members)}
        for model in ("Popularity","EASE","NeuMF"):
            ids=[r["evaluation_id"] for r in cases if r["model"]==model]
            row[f"{model}_ndcg@10"]=statistics.mean(statistics.mean(per_user_results[e][u]["ndcg@10"] for e in ids) for u in members)
        group_rows.append(row)
    write_csv(output/"exploratory_history_groups.csv",group_rows)
    ease_id=next(r["evaluation_id"] for r in cases if r["model"]=="EASE")
    nf_ids=[r["evaluation_id"] for r in cases if r["model"]=="NeuMF"]
    differences=[per_user_results[ease_id][u]["ndcg@10"]-statistics.mean(per_user_results[e][u]["ndcg@10"] for e in nf_ids) for u in users]
    user_comparison={"comparison":"EASE vs mean of NeuMF's per-user metrics across all three seeds; not a score ensemble",
                     "ease_higher":sum(d>1e-12 for d in differences),"neumf_higher":sum(d< -1e-12 for d in differences),
                     "ties":sum(abs(d)<=1e-12 for d in differences)}
    with (ROOT/"data/raw/ml-100k.item").open(encoding="utf-8",newline="") as handle:
        titles={r["item_id:token"]:f'{r["movie_title:token_seq"]} ({r["release_year:token"]})' for r in csv.DictReader(handle,delimiter="\t")}
    examples=[]
    for case in cases:
        if case["model"]=="NeuMF" and case["training_seed"]!=2026: continue
        for row in recommendation_rows[case["evaluation_id"]]:
            if row["user_id"] in {"1","95","196"}:
                examples.append({"model":case["model"],"training_seed":case["training_seed"],**row,
                                 "movie_title":titles.get(row["item_id"],row["item_id"])})
    write_csv(output/"fixed_user_examples.csv",examples)
    summary={"models":aggregate,"evaluations":cases,"per_user_comparison":user_comparison,
             "history_group_cutpoints":cutpoints,"history_groups":group_rows,
             "exploratory_analysis_only":True,"no_post_test_training_or_parameter_changes":True}
    atomic_json(output/"final_analysis.json",summary)
    figures=output/"figures";figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,
                         "axes.spines.right":False,"figure.facecolor":"white","savefig.facecolor":"white"})
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.3),layout="constrained")
    for ax,metric,title in zip(axes,["recall@10","ndcg@10"],["Recall@10","NDCG@10"]):
        values=[r[f"{metric}_mean"] for r in aggregate]
        errors=[r[f"{metric}_sample_std"] or 0 for r in aggregate]
        bars=ax.bar([r["model"] for r in aggregate],values,
                     color=["#999999","#3264a8","#cb7037"],width=.6)
        ax.errorbar([2],[values[2]],yerr=[errors[2]],fmt="none",ecolor="#222222",capsize=5)
        for index,value in enumerate(values):
            ax.text(index,value+errors[index]+.011,f"{value:.4f}",ha="center",fontsize=10)
        ax.set(ylabel="Test macro-average score",title=title,ylim=(0,max(values)+.07))
        ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
    fig.suptitle("Final test / NeuMF error bars: sample SD across three seeds",fontsize=12)
    for suffix in ("png","svg"):fig.savefig(figures/f"final_test_comparison.{suffix}",dpi=180)
    plt.close(fig)
    check_protection(read_json(folder/"protected_files.json"))
    completion={"phase":"final_test_and_analysis_completed","verified_at_utc":datetime.now(timezone.utc).isoformat(),
        "final_test_executed":True,"planned_evaluations":5,"completed_evaluations":len(cases),
        "selection_sha256":sha256(selection),"plan_sha256":sha256(folder/"final_test_plan.json"),
        "all_predeclared_seeds_retained":True,"fixed_split_and_checkpoints_unchanged":True,
        "training_performed_during_final_test":False,"post_test_tuning_performed":False,
        "test_interactions":9975,"users":943,"audits":audits,
        "historical_pretest_files_preserved":True,
        "note":"The false execution flags in immutable pretest snapshots describe the pre-scoring state; this is the current execution record."}
    atomic_json(output/"completion.json",completion)
    atomic_json(ROOT/"results/current_experiment_status.json",{
        "phase":"final_test_completed_analysis_completed_slide_copy_in_preparation", "final_test_executed":True,
        "completion_file":str((output/"completion.json").relative_to(ROOT)).replace("\\","/"),
        "completion_sha256":sha256(output/"completion.json"),"ppt_file_created":False,"submission_zip_created":False})
    print(json.dumps({"models":aggregate,"per_user_comparison":user_comparison,
                      "history_groups":group_rows,"final_test_executed":True},ensure_ascii=False,indent=2))


if __name__=="__main__":main()
