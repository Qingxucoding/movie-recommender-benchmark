"""Read-only checkpoint diagnostics and a train-count popularity reference.

This does not fit models, select parameters, or replace the original run outputs.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
import logging
from pathlib import Path
import sys

from run_experiment import ROOT, audit_data, write_json
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.utils import get_model, get_trainer, init_seed

OUT = ROOT / "results/assessment"


def read_json(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_split(name):
    path = ROOT / read_json("data/split_manifest.json")["splits"][name]["file"]
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def metric_values(recommendations, positives):
    hit = np.array([item in positives for item in recommendations], dtype=float)
    discount = 1 / np.log2(np.arange(2, 12))
    indices = np.flatnonzero(hit)
    return {"recall@10": float(hit.sum() / len(positives)),
            "ndcg@10": float(hit @ discount / discount[:min(10, len(positives))].sum()),
            "precision@10": float(hit.mean()), "hit@10": float(hit.any()),
            "mrr@10": float(1 / (indices[0]+1)) if len(indices) else 0.}


def popularity_reference():
    splits = {name: raw_split(name) for name in ("train", "valid", "test")}
    sets = {}
    for name, rows in splits.items():
        by_user = defaultdict(set)
        for row in rows:
            by_user[row["user_id:token"]].add(row["item_id:token"])
        sets[name] = by_user
    counts = Counter(row["item_id:token"] for row in splits["train"])
    ranked = sorted(counts, key=lambda item: (-counts[item], int(item)))
    metrics = {}
    for phase in ("valid", "test"):
        user_values = []
        for user, positives in sets[phase].items():
            known = sets["train"][user].copy()
            if phase == "test":
                known |= sets["valid"][user]
            recs = [item for item in ranked if item not in known][:10]
            assert len(recs) == 10 and not set(recs) & known
            user_values.append({"user_id": user, **metric_values(recs, positives)})
        metrics[phase] = {key: float(np.mean([r[key] for r in user_values]))
                          for key in user_values[0] if key != "user_id"}
        with (OUT / f"popularity_{phase}_per_user.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(user_values[0]))
            writer.writeheader()
            writer.writerows(user_values)
    return {"definition": "Train-only interaction frequency; equal counts tie-break by ascending original item ID.",
            "candidate_rule": "Same as original runs: valid masks train; test masks train+valid; full catalog.",
            "metrics": metrics}


@torch.no_grad()
def checkpoint_mask_diagnostic(model_name):
    original = read_json(f"results/{model_name.lower()}_first.json")
    checkpoint_path = ROOT / original["checkpoint"]
    checkpoint_hash_before = digest(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = Config(model=model_name, dataset="ml100k_fixed",
                    config_file_list=[str(ROOT / "configs/common.yaml"),
                                      str(ROOT / f"configs/{model_name.lower()}.yaml")],
                    config_dict={"data_path": str(ROOT / "data/processed"),
                                 "checkpoint_dir": str(OUT / "unused_checkpoints"),
                                 "use_gpu": False})
    init_seed(2026, True)
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)
    rows = audit_data(dataset, train_data, valid_data, test_data)
    model = get_model(model_name)(config, train_data.dataset).to("cpu")
    model.load_state_dict(checkpoint["state_dict"])
    model.load_other_parameter(checkpoint.get("other_parameter"))
    trainer = get_trainer(config["MODEL_TYPE"], model_name)(config, model)
    reproduced = trainer.evaluate(test_data, load_best_model=False, show_progress=False)
    for key, value in reproduced.items():
        assert abs(value - original["test_result"][key]) < 1e-6
    for user in test_data.uid_list:
        user = int(user)
        test_data.uid2history_item[user] = torch.tensor(sorted(rows["train"][user]), dtype=torch.int64)
    train_mask_only = trainer.evaluate(test_data, load_best_model=False, show_progress=False)
    assert digest(checkpoint_path) == checkpoint_hash_before
    trainer.tensorboard.close()
    return {"model": model_name,
            "original_validation": original["best_valid_result"],
            "test_mask_train_and_valid": dict(reproduced),
            "test_mask_train_only": dict(train_mask_only),
            "checkpoint_unchanged": True,
            "explanation": "The checkpoint is fixed. Only the validation-history exclusion during test evaluation changes."}


def user_comparisons():
    values = []
    for name in ("ease", "neumf"):
        with (ROOT / f"results/{name}_first_per_user_test.csv").open(encoding="utf-8", newline="") as handle:
            values.append({r["user_id"]: r for r in csv.DictReader(handle)})
    comparisons = {}
    for metric in ("recall@10", "ndcg@10"):
        delta = np.array([float(values[0][u][metric])-float(values[1][u][metric]) for u in values[0]])
        comparisons[metric] = {"EASE_better": int((delta > 1e-12).sum()),
                               "NeuMF_better": int((delta < -1e-12).sum()),
                               "ties": int((np.abs(delta) <= 1e-12).sum())}
    return comparisons


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO,
                        handlers=[logging.FileHandler(OUT / "assessment.log", mode="w", encoding="utf-8")],
                        force=True)
    original_paths = [ROOT / f"results/{name}_first.json" for name in ("ease", "neumf")]
    original_hashes = [digest(path) for path in original_paths]
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    with threadpool_limits(4):
        diagnostics = [checkpoint_mask_diagnostic(name) for name in ("EASE", "NeuMF")]
    result = {"popularity_reference": popularity_reference(),
              "mask_diagnostics": diagnostics, "per_user_comparison": user_comparisons(),
              "original_first_run_files_unchanged": original_hashes == [digest(p) for p in original_paths]}
    assert result["original_first_run_files_unchanged"]
    write_json(OUT / "assessment.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
