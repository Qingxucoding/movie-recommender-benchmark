"""Explicit final-test entry point, separate from all validation search commands.

Requires a frozen selection manifest and an unused evaluation ID. No training is run.
This entry point is intentionally not invoked by the stage 1-3 campaign.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
import sys
import time

from validation_workflow import ROOT, atomic_json, checked_id, sha256
from run_experiment import audit_data
import numpy as np
import torch
import yaml
from threadpoolctl import threadpool_limits
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.utils import get_model, get_trainer


def load_selection(path: Path, model: str):
    frozen = json.loads(path.read_text(encoding="utf-8"))
    if frozen["test_used_for_selection"]:
        raise ValueError("The selection manifest must declare validation-only selection.")
    if sha256(ROOT / "data/split_manifest.json") != frozen["split_manifest_sha256"]:
        raise ValueError("The fixed split changed after selection.")
    selected = frozen["selected"][model]
    checkpoint = ROOT / selected["checkpoint"]
    if sha256(checkpoint) != selected["checkpoint_sha256"]:
        raise ValueError("Selected checkpoint hash does not match the frozen manifest.")
    if sha256(ROOT / selected["input_config"]) != selected["input_config_sha256"]:
        raise ValueError("Selected input configuration changed after selection.")
    specification = yaml.safe_load((ROOT / selected["input_config"]).read_text(encoding="utf-8"))
    if specification["parameters"] != selected["parameters"] or specification["model"] != model:
        raise ValueError("Frozen parameters do not match the selected, hashed input configuration.")
    return frozen, selected


@torch.no_grad()
def audit_test(trainer, loader, dataset, positives, output, expected):
    # Independent user-level metric calculation; the native scorer applies the frozen history mask.
    per_user, recommendations = [], []
    discount = 1 / np.log2(np.arange(2, 12))
    for batch in loader:
        interaction, scores, _, _ = trainer._full_sort_batch_eval(batch)
        assert not torch.isnan(scores).any() and torch.isneginf(scores[:, 0]).all()
        top = torch.topk(scores, 10, dim=-1).indices.cpu().numpy()
        for user, items in zip(interaction["user_id"].cpu().numpy(), top):
            user = int(user)
            actual = positives[user]
            assert len(set(items)) == 10 and 0 not in items
            assert not set(items) & set(loader.uid2history_item[user].tolist())
            hits = np.array([int(item in actual) for item in items])
            positions = np.flatnonzero(hits)
            original_user = str(dataset.id2token("user_id", user))
            per_user.append({"user_id": original_user, "positives": len(actual),
                             "recall@10": float(hits.sum()/len(actual)),
                             "ndcg@10": float(hits@discount/discount[:min(10,len(actual))].sum()),
                             "precision@10": float(hits.mean()), "hit@10": float(hits.any()),
                             "mrr@10": float(1/(positions[0]+1)) if len(positions) else 0.})
            recommendations.extend({"user_id": original_user, "rank": rank,
                                    "item_id": str(dataset.id2token("item_id", int(item))),
                                    "is_test_positive": int(item in actual)}
                                   for rank, item in enumerate(items, 1))
    assert len(per_user) == len({r["user_id"] for r in per_user}) == 943
    errors = {key: abs(np.mean([row[key] for row in per_user])-float(value)) for key,value in expected.items()}
    assert max(errors.values()) < 1e-6
    for name, values in (("test_per_user.csv", per_user), ("test_recommendations.csv", recommendations)):
        with (output/name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    return {"users": 943, "max_abs_metric_difference": max(errors.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-file", type=Path, required=True)
    parser.add_argument("--model", choices=["EASE", "NeuMF"], required=True)
    parser.add_argument("--evaluation-id", type=checked_id, required=True)
    args = parser.parse_args()
    frozen, selected = load_selection(args.selection_file, args.model)
    output = args.selection_file.resolve().parent / "final_evaluations" / args.evaluation_id
    output.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO,
                        handlers=[logging.FileHandler(output/f"{args.evaluation_id}.log", encoding="utf-8")],
                        force=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    overrides = dict(selected["parameters"])
    overrides.update({"data_path": str(ROOT/"data/processed"),
                      "checkpoint_dir": str(output/"unused_checkpoints"), "use_gpu": False})
    argv = sys.argv
    try:
        sys.argv = [sys.argv[0]]
        config = Config(model=args.model, dataset="ml100k_fixed",
                        config_file_list=[str(ROOT/"configs/common.yaml"), str(ROOT/f"configs/{args.model.lower()}.yaml")],
                        config_dict=overrides)
    finally:
        sys.argv = argv
    with threadpool_limits(4):
        dataset = create_dataset(config)
        train, valid, test = data_preparation(config, dataset)
        rows = audit_data(dataset, train, valid, test)
        checkpoint = torch.load(ROOT/selected["checkpoint"], map_location="cpu")
        model = get_model(args.model)(config, train.dataset).to("cpu")
        model.load_state_dict(checkpoint["state_dict"])
        model.load_other_parameter(checkpoint.get("other_parameter"))
        trainer = get_trainer(config["MODEL_TYPE"], args.model)(config, model)
        started = time.perf_counter()
        metrics = trainer.evaluate(test, load_best_model=False, show_progress=False)
        elapsed = time.perf_counter()-started
        audit = audit_test(trainer, test, dataset, rows["test"], output, metrics)
        trainer.tensorboard.close()
    atomic_json(output/"result.json", {"phase": "final_test", "model": args.model,
                "selected_run_id": selected["run_id"], "selection_file": str(args.selection_file),
                "selection_sha256": sha256(args.selection_file), "test_result": dict(metrics),
                "test_evaluation_seconds": elapsed, "evaluation_audit": audit,
                "training_performed": False, "checkpoint_sha256": selected["checkpoint_sha256"]})
    print(json.dumps({"model": args.model, "test_result": metrics, "output": str(output)}))


if __name__ == "__main__":
    main()
