"""Future final-test entry for the confirmed three-seed selection.

--check-only validates readiness and artifact hashes without reading test rows or scoring.
The pretest campaign invokes only --check-only, never the scoring branch.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import logging
from pathlib import Path
import sys
import time

from validation_workflow import ROOT, atomic_json, checked_id, sha256
from pretest_workflow import read_json, resolve_confirmed_model
from run_experiment import audit_data
from evaluate_frozen_selection import audit_test
from inference_restore import restore_for_inference
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.utils import get_model,get_trainer


def check_readiness(selection_file):
    path=selection_file.resolve().parent/"pretest_readiness.json"
    readiness=read_json(path)
    if not readiness["ready_for_final_test"] or readiness["selection_sha256"]!=sha256(selection_file):
        raise ValueError("Final selection does not match the audited pretest readiness record.")
    verification=selection_file.resolve().parent/"verification.json"
    if readiness["verification_sha256"]!=sha256(verification) or not read_json(verification)["passed"]:
        raise ValueError("Pretest verification changed or failed.")
    for relative,expected in readiness["critical_source_sha256"].items():
        if sha256(ROOT/relative)!=expected:
            raise ValueError(f"A critical scoring/workflow source changed after readiness checks: {relative}")
    return readiness


def raw_sets(split):
    manifest=read_json(ROOT/"data/split_manifest.json")
    with (ROOT/manifest["splits"][split]["file"]).open(encoding="utf-8",newline="") as handle:
        rows=list(csv.DictReader(handle,delimiter="\t"))
    values=defaultdict(set)
    for row in rows: values[row["user_id:token"]].add(row["item_id:token"])
    return values


def evaluate_popularity(selected, output):
    model=read_json(ROOT/selected["frequency_file"])
    counts=model["counts"]
    ranked=sorted(counts,key=lambda item:(-counts[item],int(item)))
    train,valid,test=(raw_sets(name) for name in ("train","valid","test"))
    per_user,recommendations=[],[]
    discount=1/np.log2(np.arange(2,12))
    for user,positives in test.items():
        known=train[user]|valid[user]
        items=[item for item in ranked if item not in known][:10]
        assert len(set(items))==10 and not set(items)&known
        hits=np.array([int(item in positives) for item in items]); positions=np.flatnonzero(hits)
        per_user.append({"user_id":user,"positives":len(positives),
                         "recall@10":float(hits.sum()/len(positives)),
                         "ndcg@10":float(hits@discount/discount[:min(10,len(positives))].sum()),
                         "precision@10":float(hits.mean()),"hit@10":float(hits.any()),
                         "mrr@10":float(1/(positions[0]+1)) if len(positions) else 0.})
        recommendations.extend({"user_id":user,"rank":rank,"item_id":item,
                                "is_test_positive":int(item in positives)} for rank,item in enumerate(items,1))
    assert len(per_user)==943
    for filename,rows in (("test_per_user.csv",per_user),("test_recommendations.csv",recommendations)):
        with (output/filename).open("w",encoding="utf-8",newline="") as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return {key:float(np.mean([row[key] for row in per_user])) for key in
            ["recall@10","ndcg@10","hit@10","mrr@10","precision@10"]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-file",type=Path,required=True)
    parser.add_argument("--model",choices=["Popularity","EASE","NeuMF"],required=True)
    parser.add_argument("--training-seed",type=int)
    parser.add_argument("--evaluation-id",type=checked_id)
    parser.add_argument("--check-only",action="store_true")
    args=parser.parse_args()
    readiness=check_readiness(args.selection_file)
    frozen,selected,member=resolve_confirmed_model(args.selection_file,args.model,args.training_seed)
    if args.check_only:
        print(json.dumps({"model":args.model,"training_seed":args.training_seed,
                          "artifact_checks_passed":True,"test_rows_read":False,"scoring_performed":False}))
        return
    if not args.evaluation_id:
        parser.error("Scoring requires an explicit unused --evaluation-id.")
    output=args.selection_file.resolve().parent/"final_evaluations"/args.evaluation_id
    output.mkdir(parents=True,exist_ok=False)
    logging.basicConfig(level=logging.INFO,
        handlers=[logging.FileHandler(output/f"{args.evaluation_id}.log",encoding="utf-8")],force=True)
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    started=time.perf_counter()
    with threadpool_limits(4):
        if args.model=="Popularity":
            metrics=evaluate_popularity(selected,output);audit={"users":943,"frozen_train_counts_only":True}
        else:
            overrides=dict(selected["parameters"])
            overrides.update({"data_path":str(ROOT/"data/processed"),"checkpoint_dir":str(output/"unused_checkpoints"),
                              "use_gpu":False,"seed":member["training_seed"]})
            argv=sys.argv
            try:
                sys.argv=[sys.argv[0]]
                config=Config(model=args.model,dataset="ml100k_fixed",
                    config_file_list=[str(ROOT/"configs/common.yaml"),str(ROOT/f"configs/{args.model.lower()}.yaml")],
                    config_dict=overrides)
            finally: sys.argv=argv
            dataset=create_dataset(config);train,valid,test=data_preparation(config,dataset)
            rows=audit_data(dataset,train,valid,test)
            checkpoint=torch.load(ROOT/member["checkpoint"],map_location="cpu")
            model=restore_for_inference(args.model,config,train.dataset,checkpoint)
            trainer=get_trainer(config["MODEL_TYPE"],args.model)(config,model)
            metrics=trainer.evaluate(test,load_best_model=False,show_progress=False)
            audit=audit_test(trainer,test,dataset,rows["test"],output,metrics)
            trainer.tensorboard.close()
    elapsed=time.perf_counter()-started
    atomic_json(output/"result.json",{"phase":"final_test","model":args.model,
        "training_seed":member["training_seed"] if member else None,
        "selected_run_id":member["run_id"] if member else "frozen_popularity_counts",
        "selection_sha256":sha256(args.selection_file),"test_result":dict(metrics),
        "evaluation_audit":audit,"evaluation_pipeline_seconds":elapsed,"training_performed":False})
    print(json.dumps({"model":args.model,"training_seed":args.training_seed,"test_result":dict(metrics)}))


if __name__=="__main__":
    main()
