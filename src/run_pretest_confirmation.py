"""Collect the agreed paired-seed validation runs and five EASE timing repeats."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

from validation_workflow import ROOT, atomic_json, check_protection, sha256
from pretest_workflow import CAMPAIGN, SEARCH, SEEDS, capture_search_protection, read_json
import yaml


def now():
    return datetime.now(timezone.utc).isoformat()


def initial_plan():
    search = ROOT/"results"/SEARCH
    references = {"1": f"results/{SEARCH}/runs/neumf_a_d32_lr1e3_s2026/result.json",
                  "4": f"results/{SEARCH}/runs/neumf_b_neg4_s2026/result.json"}
    new_trials = []
    for seed in (2027, 2028):
        for negatives in (1,4):
            reference = read_json(ROOT/references[str(negatives)])
            new_trials.append({"run_id": f"neumf_neg{negatives}_s{seed}", "model": "NeuMF",
                "stage": "paired_seed_confirmation", "variant": f"negatives={negatives},seed={seed}",
                "parameters": reference["parameters"], "training_seed": seed,
                "negative_samples_per_positive": negatives})
    for repeat in range(1,6):
        new_trials.append({"run_id": f"ease_timing_r{repeat:02d}_s2026", "model": "EASE",
                           "stage": "cost_repeat", "variant": f"timing_repeat={repeat}",
                           "parameters": {"reg_weight":500.0}, "training_seed":2026,
                           "purpose": "Deterministic solution; repetitions measure cost, not seed robustness."})
    return {"campaign_id": CAMPAIGN, "declared_at_utc":now(), "training_seeds": SEEDS,
            "reuse_seed_2026": references, "new_trials": new_trials,
            "model_confirmation_rule": "Choose negative ratio by arithmetic mean validation NDCG@10 across all three seeds; exact ties prefer fewer negatives.",
            "checkpoint_rule": "Use each seed's own best validation checkpoint; retain every predeclared seed.",
            "epoch_rule": "100 max, evaluate every 5, stopping_step=5. No automatic budget extension; boundary cases disclosed.",
            "negative_ratio_control": "1024 positives/batch, 79 updates/epoch for both ratios.",
            "ease_rule": "Keep lambda=500 selected in search; five fresh independent-process cost repeats, seed=2026.",
            "device":"cpu", "threads":4,
            "holdout_boundary":"Stop at final-test readiness. No new test metrics or recommendations may be computed.",
            "search_selection_file": f"results/{SEARCH}/frozen_selection.json",
            "search_selection_sha256": sha256(search/"frozen_selection.json")}


def main():
    folder = ROOT/"results"/CAMPAIGN
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("configs", "console"):
        (folder/name).mkdir(exist_ok=True)
    if (folder/"plan.json").exists():
        plan = read_json(folder/"plan.json")
    else:
        plan = initial_plan()
        atomic_json(folder/"plan.json", plan)
        atomic_json(folder/"protected_files.json", capture_search_protection())
    protected = read_json(folder/"protected_files.json")
    check_protection(protected)
    if (folder/"confirmation_inputs.json").exists():
        print(json.dumps({"event":"data_already_complete", "new_training_runs":0}),flush=True)
        return
    completed = []
    started = time.perf_counter()

    def progress(stage, current=None):
        atomic_json(folder/"progress.json", {"stage":stage, "current_run":current,
            "new_runs_completed":len(completed), "new_runs_planned":len(plan["new_trials"]),
            "new_neumf_trainings_planned":4, "ease_cost_repeats_planned":5,
            "reused_neumf_results":2, "updated_at_utc":now(),
            "elapsed_seconds_this_invocation":time.perf_counter()-started,
            "completed_runs":[{"run_id":r["run_id"], "training_seed":r["training_seed"],
                               "validation_ndcg@10":r["best_validation"]["ndcg@10"],
                               "best_epoch":r["best_epoch"]} for r in completed]})

    for spec in plan["new_trials"]:
        config_path = folder/"configs"/f'{spec["run_id"]}.yaml'
        contents = yaml.safe_dump(spec,sort_keys=False,allow_unicode=True)
        if config_path.exists():
            if config_path.read_text(encoding="utf-8") != contents:
                raise RuntimeError("Immutable candidate configuration changed.")
        else:
            config_path.write_text(contents,encoding="utf-8")
        result_path = folder/"runs"/spec["run_id"]/"result.json"
        if result_path.exists():
            result = read_json(result_path)
            assert result["status"]=="completed" and result["input_config_sha256"]==sha256(config_path)
        else:
            progress(spec["stage"],spec["run_id"])
            print(json.dumps({"event":"start", "run_id":spec["run_id"]}),flush=True)
            command=[sys.executable,"-X","utf8",str(ROOT/"src/run_validation_trial.py"),
                     "--model",spec["model"],"--config",str(config_path),"--run-id",spec["run_id"],
                     "--campaign-id",CAMPAIGN,"--seed",str(spec["training_seed"]),
                     "--threads","4","--validation-only"]
            with (folder/"console"/f'{spec["run_id"]}.log').open("w",encoding="utf-8") as output:
                process=subprocess.run(command,cwd=ROOT,stdout=output,stderr=subprocess.STDOUT)
            if process.returncode:
                progress("failed",spec["run_id"])
                raise RuntimeError(f"Trial failed; inspect console/{spec['run_id']}.log")
            result=read_json(result_path)
        assert result["training_seed"]==spec["training_seed"]
        assert not result["evaluation_guard"]["test_metrics_computed"]
        check_protection(protected)
        completed.append(result)
        progress(spec["stage"])
        print(json.dumps({"event":"complete","run_id":spec["run_id"],
                          "validation":result["best_validation"],"best_epoch":result["best_epoch"]}),flush=True)
    groups = {"1":[plan["reuse_seed_2026"]["1"]],"4":[plan["reuse_seed_2026"]["4"]]}
    timing=[]
    for result in completed:
        relative=str((folder/"runs"/result["run_id"]/"result.json").relative_to(ROOT)).replace("\\","/")
        if result["model"]=="NeuMF":
            count=str(result["training_accounting"]["negative_samples_per_positive"])
            groups[count].append(relative)
        else:
            timing.append(relative)
    for values in groups.values():
        values.sort(key=lambda path:read_json(ROOT/path)["training_seed"])
        assert [read_json(ROOT/path)["training_seed"] for path in values]==SEEDS
    atomic_json(folder/"confirmation_inputs.json", {"neumf_groups":groups,
        "ease_reference":f"results/{SEARCH}/runs/ease_l0500_s2026/result.json",
        "ease_timing_runs":timing,"test_metrics_computed":False})
    check_protection(protected)
    progress("data_complete")
    print(json.dumps({"event":"confirmation_data_complete","new_neumf_trainings":4,
                      "reused_neumf_results":2,"ease_cost_repeats":5,"test_evaluated":False}),flush=True)


if __name__=="__main__":
    main()
