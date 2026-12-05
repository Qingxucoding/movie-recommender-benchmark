"""Shared validation-only workflow. The historical pilot runner stays unchanged."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re

from run_experiment import ROOT, RecordingMixin
import numpy as np
import torch


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_id(value: str) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,95}", value):
        raise ValueError("Use a unique lowercase run/campaign ID containing letters, digits, _ or -.")
    return value


class ValidationOnlyMixin:
    """Fail before forwarding any evaluation request for a non-validation loader."""
    def __init__(self, *args, allowed_validation_loader, **kwargs):
        self.allowed_validation_loader = allowed_validation_loader
        self.validation_evaluation_calls = 0
        self.blocked_non_validation_calls = 0
        super().__init__(*args, **kwargs)

    def evaluate(self, eval_data, *args, **kwargs):
        if eval_data is not self.allowed_validation_loader:
            self.blocked_non_validation_calls += 1
            raise RuntimeError("Validation-only run refused an evaluation request for another loader.")
        self.validation_evaluation_calls += 1
        return super().evaluate(eval_data, *args, **kwargs)


class TrialRecordingMixin(RecordingMixin):
    def _train_epoch(self, train_data, epoch_idx, *args, **kwargs):
        loss = super()._train_epoch(train_data, epoch_idx, *args, **kwargs)
        args_ = self.config["train_neg_sample_args"]
        negative_count = 0 if args_["distribution"] == "none" else int(args_["sample_num"])
        self.epoch_records[-1].update({
            "batches_or_optimizer_steps": len(train_data),
            "positive_batch_size": int(train_data.step),
            "positive_interactions": len(train_data.dataset),
            "negative_samples_per_positive": negative_count,
            "examples_including_sampled_negatives": len(train_data.dataset) * (1 + negative_count),
        })
        return loss


@torch.no_grad()
def audit_validation(trainer, loader, dataset, positive_rows, directory: Path, expected):
    if loader is not trainer.allowed_validation_loader:
        raise RuntimeError("The validation audit accepts only the registered validation loader.")
    trainer.model.eval()
    trainer.tot_item_num = dataset.item_num
    if trainer.item_tensor is None:
        trainer.item_tensor = loader.dataset.get_item_feature().to(trainer.device)
    discount = 1 / np.log2(np.arange(2, 12))
    per_user, recommendations = [], []
    for batch in loader:
        interaction, scores, _, _ = trainer._full_sort_batch_eval(batch)
        assert not torch.isnan(scores).any()
        assert torch.isneginf(scores[:, 0]).all()
        ranked = torch.topk(scores, 10, dim=-1).indices.cpu().numpy()
        users = interaction["user_id"].cpu().numpy()
        for user, items in zip(users, ranked):
            user = int(user)
            positives = positive_rows[user]
            history = set(loader.uid2history_item[user].tolist())
            assert len(set(items)) == 10 and 0 not in items and not set(items) & history
            hits = np.array([int(item in positives) for item in items])
            ranks = np.flatnonzero(hits)
            values = {"recall@10": float(hits.sum() / len(positives)),
                      "ndcg@10": float(hits @ discount / discount[:min(10, len(positives))].sum()),
                      "hit@10": float(hits.any()),
                      "mrr@10": float(1 / (ranks[0] + 1)) if len(ranks) else 0.,
                      "precision@10": float(hits.mean())}
            original_user = str(dataset.id2token("user_id", user))
            per_user.append({"user_id": original_user, "positives": len(positives), **values})
            for rank, item in enumerate(items, 1):
                recommendations.append({"user_id": original_user, "rank": rank,
                                        "item_id": str(dataset.id2token("item_id", int(item))),
                                        "is_validation_positive": int(item in positives)})
    assert len(per_user) == len({r["user_id"] for r in per_user}) == 943
    means = {key: float(np.mean([row[key] for row in per_user])) for key in expected}
    errors = {key: abs(means[key] - float(expected[key])) for key in expected}
    assert max(errors.values()) < 1e-6, (expected, means)
    for filename, records in (("validation_per_user.csv", per_user),
                              ("validation_recommendations.csv", recommendations)):
        with (directory / filename).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    return {"phase": "validation", "users": len(per_user), "macro_means": means,
            "max_abs_metric_difference": max(errors.values()), "history_and_padding_excluded": True}


def protected_baseline_files():
    files = [ROOT / "data/split_manifest.json", ROOT / "docs/source_manifest.json",
             ROOT / "requirements-lock.txt", ROOT / "src/run_experiment.py"]
    files.extend(sorted((ROOT / "configs").glob("*.yaml")))
    manifest = json.loads((ROOT / "data/split_manifest.json").read_text(encoding="utf-8"))
    files.extend(ROOT / row["file"] for row in manifest["splits"].values())
    # Top-level result files, including the pilot, are protected. New campaigns use subdirectories.
    files.extend(p for p in sorted((ROOT / "results").iterdir()) if p.is_file())
    for name in ("ease_smoke", "ease_first", "neumf_smoke", "neumf_first"):
        run = json.loads((ROOT / f"results/{name}.json").read_text(encoding="utf-8"))
        files.append(ROOT / run["checkpoint"])
    return {str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path) for path in files}


def check_protection(expected):
    for relative, expected_hash in expected.items():
        if sha256(ROOT / relative) != expected_hash:
            raise RuntimeError(f"Protected pilot/protocol file changed: {relative}")


def choose_validation_winner(records):
    if not records:
        raise ValueError("No completed validation trials.")
    # Tie rule is declared before the search; test results never enter this function.
    return sorted(records, key=lambda row: (-float(row["best_validation"]["ndcg@10"]), row["run_id"]))[0]
