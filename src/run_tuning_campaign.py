"""Execute the agreed six EASE + four/four NeuMF validation-only trials."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

from validation_workflow import (ROOT, atomic_json, checked_id, check_protection,
                                 choose_validation_winner, protected_baseline_files, sha256)
import yaml

DEFAULT_CAMPAIGN = "validation_search_20261126"


def now():
    return datetime.now(timezone.utc).isoformat()


def trial(run_id, model, stage, variant, parameters):
    return {"run_id": run_id, "model": model, "stage": stage,
            "variant": variant, "parameters": parameters}


def initial_plan(campaign_id):
    ease = [trial(f"ease_l{value:04d}_s2026", "EASE", "EASE", f"lambda={value}",
                  {"reg_weight": float(value)}) for value in (10, 50, 100, 250, 500, 1000)]
    stage_a = []
    for dimension in (16, 32):
        for lr, lr_id in ((.001, "1e3"), (.0005, "5e4")):
            stage_a.append(trial(f"neumf_a_d{dimension}_lr{lr_id}_s2026", "NeuMF", "NeuMF_A",
                                 f"dimension={dimension},lr={lr}",
                                 {"mf_embedding_size": dimension, "mlp_embedding_size": dimension,
                                  "mlp_hidden_size": [dimension*2, dimension],
                                  "learning_rate": lr, "dropout_prob": .1, "weight_decay": 0.0}))
    return {
        "campaign_id": campaign_id, "declared_at_utc": now(), "training_seed": 2026,
        "selection_metric": "validation NDCG@10", "tie_rule": "ascending run_id",
        "model_selection_rule": "Best of six EASE; best of eight new NeuMF trials. Pilot is descriptive only.",
        "device": "cpu", "threads": 4,
        "epoch_rule": "NeuMF max 100, eval every 5, stopping_step=5. Boundary cases flagged; no unplanned extensions.",
        "holdout_policy": "No trial computes test metrics. Test loader is used only for static split-integrity checks.",
        "negative_ratio_control": "All NeuMF trials use 1024 positives per batch and 79 updates per epoch. neg=4 uses total batch_size=5120.",
        "ease_trials": ease, "neumf_a_trials": stage_a,
        "neumf_b_rule": {"base": "winner of NeuMF_A on validation only",
                          "variants": [{"weight_decay": 1e-5}, {"weight_decay": 1e-4},
                                       {"dropout_prob": .3}, {"negative_samples_per_positive": 4}]},
        "completion_scope": "Adjusted stages 1-3 only: no multi-seed experiments and no final test evaluation.",
    }


def make_b_trials(winner):
    base = dict(winner["parameters"])
    variants = []
    for name, change in (("wd1e5", {"weight_decay": 1e-5}),
                          ("wd1e4", {"weight_decay": 1e-4}),
                          ("drop03", {"dropout_prob": .3}),
                          ("neg4", {"train_batch_size": 5120,
                                    "train_neg_sample_args": {"distribution": "uniform", "sample_num": 4,
                                                              "alpha": 1.0, "dynamic": False,
                                                              "candidate_num": 0}})):
        parameters = dict(base)
        parameters.update(change)
        variants.append(trial(f"neumf_b_{name}_s2026", "NeuMF", "NeuMF_B", name, parameters))
    return variants


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign-id", type=checked_id, default=DEFAULT_CAMPAIGN)
    args = parser.parse_args()
    campaign = ROOT / "results" / args.campaign_id
    campaign.mkdir(parents=True, exist_ok=True)
    configs = campaign / "configs"
    configs.mkdir(exist_ok=True)
    (campaign / "console").mkdir(exist_ok=True)
    plan_path = campaign / "plan.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    else:
        plan = initial_plan(args.campaign_id)
        atomic_json(plan_path, plan)
        atomic_json(campaign / "baseline_protection.json", protected_baseline_files())
    protected = json.loads((campaign / "baseline_protection.json").read_text(encoding="utf-8"))
    check_protection(protected)
    progress_path = campaign / "progress.json"
    if progress_path.exists() and json.loads(progress_path.read_text(encoding="utf-8"))["stage"] == "completed":
        existing = json.loads((campaign / "all_trials.json").read_text(encoding="utf-8"))
        assert len(existing) == 14 and (campaign / "frozen_selection.json").exists()
        for record in existing:
            assert record["status"] == "completed"
            assert sha256(ROOT / record["input_config"]) == record["input_config_sha256"]
            assert sha256(ROOT / record["checkpoint"]) == record["checkpoint_restore"]["checkpoint_sha256"]
        print(json.dumps({"event": "already_completed", "campaign_id": args.campaign_id,
                          "trials_retrained": 0, "frozen_manifest_modified": False}), flush=True)
        return
    results = []
    started = time.perf_counter()

    def publish(stage, current=None):
        atomic_json(campaign / "progress.json", {"campaign_id": args.campaign_id, "stage": stage,
                    "current_run": current, "completed": len(results), "planned": 14,
                    "updated_at_utc": now(), "elapsed_seconds_this_invocation": time.perf_counter()-started,
                    "completed_runs": [{"run_id": r["run_id"], "model": r["model"],
                                        "validation_ndcg@10": r["best_validation"]["ndcg@10"],
                                        "best_epoch": r["best_epoch"]} for r in results]})

    def execute(spec):
        config_path = configs / f'{spec["run_id"]}.yaml'
        content = yaml.safe_dump(spec, sort_keys=False, allow_unicode=True)
        if config_path.exists():
            if config_path.read_text(encoding="utf-8") != content:
                raise RuntimeError(f"Candidate specification drift: {spec['run_id']}")
        else:
            config_path.write_text(content, encoding="utf-8")
        result_path = campaign / "runs" / spec["run_id"] / "result.json"
        if result_path.exists():
            result = json.loads(result_path.read_text(encoding="utf-8"))
            assert result["status"] == "completed" and result["input_config_sha256"] == sha256(config_path)
            assert result["evaluation_guard"]["test_evaluation_calls"] == 0
            results.append(result)
            return result
        publish(spec["stage"], spec["run_id"])
        print(json.dumps({"event": "start", "run_id": spec["run_id"], "stage": spec["stage"]}), flush=True)
        command = [sys.executable, "-X", "utf8", str(ROOT / "src/run_validation_trial.py"),
                   "--model", spec["model"], "--config", str(config_path),
                   "--run-id", spec["run_id"], "--campaign-id", args.campaign_id,
                   "--seed", "2026", "--threads", "4", "--validation-only"]
        with (campaign / "console" / f'{spec["run_id"]}.log').open("w", encoding="utf-8") as output:
            process = subprocess.run(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
        if process.returncode:
            publish("failed", spec["run_id"])
            raise RuntimeError(f"Trial failed ({process.returncode}); inspect console/{spec['run_id']}.log")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        assert result["status"] == "completed" and not result["evaluation_guard"]["test_metrics_computed"]
        check_protection(protected)
        results.append(result)
        publish(spec["stage"])
        print(json.dumps({"event": "completed", "run_id": result["run_id"],
                          "validation_ndcg@10": result["best_validation"]["ndcg@10"],
                          "best_epoch": result["best_epoch"], "epochs_run": result["epochs_run"]}), flush=True)
        return result

    ease_results = [execute(spec) for spec in plan["ease_trials"]]
    winner_ease = choose_validation_winner(ease_results)
    atomic_json(campaign / "ease_selection.json", {"criterion": plan["selection_metric"],
                "selected_run_id": winner_ease["run_id"], "validation": winner_ease["best_validation"],
                "parameters": winner_ease["parameters"], "test_used": False})
    stage_a_results = [execute(spec) for spec in plan["neumf_a_trials"]]
    winner_a = choose_validation_winner(stage_a_results)
    stage_b = make_b_trials(winner_a)
    declaration = {"declared_at_utc": now(), "parent_run_id": winner_a["run_id"],
                   "parent_validation": winner_a["best_validation"], "trials": stage_b}
    b_path = campaign / "stage_b_plan.json"
    if b_path.exists():
        previous = json.loads(b_path.read_text(encoding="utf-8"))
        assert previous["parent_run_id"] == declaration["parent_run_id"] and previous["trials"] == stage_b
    else:
        atomic_json(b_path, declaration)
    stage_b_results = [execute(spec) for spec in stage_b]
    winner_neumf = choose_validation_winner(stage_a_results + stage_b_results)
    selected = {}
    for winner in (winner_ease, winner_neumf):
        selected[winner["model"]] = {"run_id": winner["run_id"], "parameters": winner["parameters"],
            "validation": winner["best_validation"], "best_epoch": winner["best_epoch"],
            "input_config": winner["input_config"], "input_config_sha256": winner["input_config_sha256"],
            "checkpoint": winner["checkpoint"], "checkpoint_sha256": winner["checkpoint_restore"]["checkpoint_sha256"],
            "result_file": str((campaign/"runs"/winner["run_id"]/"result.json").relative_to(ROOT)).replace("\\", "/")}
    atomic_json(campaign / "frozen_selection.json", {"campaign_id": args.campaign_id,
        "frozen_at_utc": now(), "criterion": plan["selection_metric"], "tie_rule": plan["tie_rule"],
        "split_manifest_sha256": sha256(ROOT / "data/split_manifest.json"),
        "selected": selected, "neumf_stage_a_winner": winner_a["run_id"],
        "test_used_for_selection": False, "final_test_evaluated": False,
        "pilot_test_results_previously_observed": True})
    atomic_json(campaign / "all_trials.json", results)
    check_protection(protected)
    publish("completed")
    print(json.dumps({"event": "campaign_complete", "selected": selected}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
