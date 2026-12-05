"""Confirmation statistics and read-only resolution of the final frozen models."""
from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
import statistics

from validation_workflow import ROOT, sha256
import yaml

CAMPAIGN = "pretest_confirmation_20261126"
SEARCH = "validation_search_20261126"
SEEDS = [2026, 2027, 2028]
NEUMF_FIELDS = ["mf_embedding_size", "mlp_embedding_size", "mlp_hidden_size", "learning_rate",
                "dropout_prob", "weight_decay", "train_batch_size", "train_neg_sample_args"]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def effective_parameters(config, model):
    keys = ["reg_weight"] if model == "EASE" else NEUMF_FIELDS
    return {key: config[key] for key in keys}


def descriptive(values):
    values = [float(value) for value in values]
    return {"n": len(values), "mean": statistics.mean(values),
            "sample_std": statistics.stdev(values) if len(values)>1 else None,
            "median": statistics.median(values), "min": min(values), "max": max(values)}


def choose_negative_group(groups):
    """All predeclared seeds count equally; exact ties use fewer negatives."""
    means = {}
    for negative_count, records in groups.items():
        actual_seeds = [int(row["training_seed"]) for row in records]
        if sorted(actual_seeds) != SEEDS or len(set(actual_seeds)) != len(SEEDS):
            raise ValueError("Each group must contain the same three predeclared seeds exactly once.")
        means[int(negative_count)] = sum(Decimal(str(row["best_validation"]["ndcg@10"]))
                                         for row in records) / Decimal(len(SEEDS))
    return sorted(means, key=lambda count: (-means[count], count))[0]


def capture_search_protection():
    search = ROOT/"results"/SEARCH
    previous = read_json(search/"baseline_protection.json")
    result = dict(previous)
    for path in sorted(search.rglob("*")):
        if path.is_file():
            result[str(path.relative_to(ROOT)).replace("\\", "/")] = sha256(path)
    for record in read_json(search/"all_trials.json"):
        path = ROOT/record["checkpoint"]
        result[str(path.relative_to(ROOT)).replace("\\", "/")] = sha256(path)
    for relative in ["src/run_validation_trial.py", "src/validation_workflow.py",
                     "src/evaluate_frozen_selection.py"]:
        result[relative] = sha256(ROOT/relative)
    return result


def checkpoint_member(result_file):
    path = ROOT/result_file
    record = read_json(path)
    directory = path.parent
    config_path = directory/"resolved_config.json"
    config = read_json(config_path)
    return {"run_id": record["run_id"], "training_seed": record["training_seed"],
            "input_parameters": record["parameters"],
            "effective_parameters": effective_parameters(config, record["model"]),
            "input_config": record["input_config"], "input_config_sha256": record["input_config_sha256"],
            "resolved_config": str(config_path.relative_to(ROOT)).replace("\\", "/"),
            "resolved_config_sha256": sha256(config_path),
            "checkpoint": record["checkpoint"],
            "checkpoint_sha256": record["checkpoint_restore"]["checkpoint_sha256"],
            "result_file": str(path.relative_to(ROOT)).replace("\\", "/"), "result_sha256": sha256(path),
            "best_epoch": record["best_epoch"], "epochs_run": record["epochs_run"],
            "validation": record["best_validation"], "best_at_budget_boundary": record["best_at_budget_boundary"]}


def resolve_confirmed_model(manifest_path: Path, model: str, training_seed=None):
    frozen = read_json(manifest_path)
    if frozen.get("schema_version") != 2 or frozen.get("test_used_for_selection") is not False:
        raise ValueError("Expected a validation-only version-2 final selection.")
    if sha256(ROOT/"data/split_manifest.json") != frozen["split_manifest_sha256"]:
        raise ValueError("Dataset split changed after confirmation.")
    selected = frozen["selected"][model]
    if model == "Popularity":
        if sha256(ROOT/selected["frequency_file"]) != selected["frequency_file_sha256"]:
            raise ValueError("Frozen popularity counts changed.")
        return frozen, selected, None
    if model == "NeuMF":
        if training_seed is None or int(training_seed) not in selected["training_seeds"]:
            raise ValueError("Provide one of the three predeclared NeuMF training seeds.")
        member = selected["members"][str(int(training_seed))]
    elif model == "EASE":
        member = selected["member"]
    else:
        raise ValueError(model)
    for field, hash_field in [("checkpoint", "checkpoint_sha256"), ("input_config", "input_config_sha256"),
                               ("resolved_config", "resolved_config_sha256"), ("result_file", "result_sha256")]:
        if sha256(ROOT/member[field]) != member[hash_field]:
            raise ValueError(f"Frozen artifact changed: {field}")
    specification = yaml.safe_load((ROOT/member["input_config"]).read_text(encoding="utf-8"))
    config = read_json(ROOT/member["resolved_config"])
    if specification["parameters"] != member["input_parameters"]:
        raise ValueError("Frozen input parameters no longer match the source trial.")
    if effective_parameters(config, model) != selected["parameters"]:
        raise ValueError("Frozen group parameters disagree with the selected source checkpoint.")
    if config["seed"] != member["training_seed"]:
        raise ValueError("Training seed mismatch.")
    return frozen, selected, member
