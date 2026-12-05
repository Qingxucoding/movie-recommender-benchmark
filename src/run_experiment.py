"""CPU RecBole runs with fixed splits, honest timing, and independent metric audit."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

import numpy as np
import psutil
import torch
from threadpoolctl import threadpool_limits
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.data.interaction import Interaction
from recbole.utils import get_model, get_trainer, init_seed


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PeakMemory:
    def __init__(self):
        self.process = psutil.Process()
        self.peak = self.process.memory_info().rss
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self.stop.wait(0.1):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.peak = max(self.peak, self.process.memory_info().rss)
        self.stop.set()
        self.thread.join()


class RecordingMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.epoch_records = []
        self.validation_records = []

    def _train_epoch(self, train_data, epoch_idx, *args, **kwargs):
        started = time.perf_counter()
        loss = super()._train_epoch(train_data, epoch_idx, *args, **kwargs)
        self.epoch_records.append({"epoch": epoch_idx + 1, "loss": float(loss),
                                   "optimization_wall_seconds": time.perf_counter() - started})
        return loss

    def _valid_epoch(self, valid_data, *args, **kwargs):
        started = time.perf_counter()
        score, metrics = super()._valid_epoch(valid_data, *args, **kwargs)
        self.validation_records.append({"epoch": self.epoch_records[-1]["epoch"],
                                        "wall_seconds": time.perf_counter() - started,
                                        **{k: float(v) for k, v in metrics.items()}})
        return score, metrics


def internal_rows(dataset, split_name: str):
    manifest = json.loads((ROOT / "data/split_manifest.json").read_text(encoding="utf-8"))
    info = manifest["splits"][split_name]
    path = ROOT / info["file"]
    assert file_hash(path) == info["sha256"], f"Split drift: {split_name}"
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    users = dataset.token2id("user_id", np.array([r["user_id:token"] for r in rows]))
    items = dataset.token2id("item_id", np.array([r["item_id:token"] for r in rows]))
    result = defaultdict(set)
    for user, item in zip(users, items):
        result[int(user)].add(int(item))
    return result


def audit_data(dataset, train_data, valid_data, test_data):
    rows = {name: internal_rows(dataset, name) for name in ("train", "valid", "test")}
    assert dataset.user_num == 944 and dataset.item_num == 1683  # includes [PAD]
    assert len(train_data.dataset) == sum(map(len, rows["train"].values()))
    for phase, loader in (("valid", valid_data), ("test", test_data)):
        assert len(loader.uid_list) == 943
        for user in loader.uid_list:
            user = int(user)
            history = set(rows["train"][user])
            if phase == "test":
                history |= rows["valid"][user]
            actual_history = set(loader.uid2history_item[user].tolist())
            actual_positive = set(loader.uid2positive_item[user].tolist())
            assert actual_history == history, (phase, user, "history mismatch")
            assert actual_positive == rows[phase][user], (phase, user, "positive mismatch")
            assert not actual_history & actual_positive
    return rows


@torch.no_grad()
def audit_metrics(trainer, loader, dataset, phase_rows, name, expected):
    trainer.model.eval()
    trainer.tot_item_num = dataset.item_num
    if trainer.item_tensor is None:
        trainer.item_tensor = loader.dataset.get_item_feature().to(trainer.device)
    per_user = []
    recommendations = []
    discount = 1.0 / np.log2(np.arange(2, 12))
    for batch in loader:
        interaction, scores, _, _ = trainer._full_sort_batch_eval(batch)
        assert not torch.isnan(scores).any()
        assert torch.isneginf(scores[:, 0]).all()
        _, ranked = torch.topk(scores, 10, dim=-1)
        ranked = ranked.cpu().numpy()
        users = interaction["user_id"].cpu().numpy()
        for user, recs in zip(users, ranked):
            user = int(user)
            positives = phase_rows[user]
            history = set(loader.uid2history_item[user].tolist())
            assert len(set(recs)) == 10 and 0 not in recs
            assert not set(recs) & history
            hits = np.array([int(int(item) in positives) for item in recs])
            hit_positions = np.flatnonzero(hits)
            values = {
                "recall@10": float(hits.sum() / len(positives)),
                "ndcg@10": float(np.dot(hits, discount) / discount[:min(10, len(positives))].sum()),
                "hit@10": float(hits.any()),
                "mrr@10": float(1.0 / (hit_positions[0] + 1)) if len(hit_positions) else 0.0,
                "precision@10": float(hits.mean()),
            }
            original_user = str(dataset.id2token("user_id", user))
            per_user.append({"user_id": original_user, "positives": len(positives), **values})
            for rank, item in enumerate(recs, 1):
                recommendations.append({"user_id": original_user, "rank": rank,
                                        "item_id": str(dataset.id2token("item_id", int(item))),
                                        "is_test_positive": int(int(item) in positives)})
    assert len(per_user) == 943 and len({r["user_id"] for r in per_user}) == 943
    means = {k: float(np.mean([r[k] for r in per_user])) for k in expected}
    differences = {k: abs(means[k] - float(expected[k])) for k in expected}
    assert all(value < 1e-6 for value in differences.values()), (means, expected, differences)
    for suffix, rows in (("per_user_test", per_user), ("recommendations_test", recommendations)):
        with (ROOT / f"results/{name}_{suffix}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return {"independent_macro_means": means, "max_abs_difference": max(differences.values()),
            "users_evaluated": len(per_user), "historical_items_excluded": True,
            "padding_item_excluded": True, "all_scores_without_nan": True}


@torch.no_grad()
def checkpoint_roundtrip(config, train_data, model, checkpoint_path):
    user = torch.tensor([1, 2, 3, 4, 5, 6], device="cpu")
    item = torch.tensor([7, 13, 19, 23, 29, 31], device="cpu")
    probe = Interaction({"user_id": user, "item_id": item})
    model.eval()
    before = model.predict(probe).cpu()
    # Construct a distinct model and restore both torch parameters and EASE's numpy state.
    restored = get_model(config["model"])(config, train_data.dataset).to("cpu")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    restored.load_state_dict(checkpoint["state_dict"])
    restored.load_other_parameter(checkpoint.get("other_parameter"))
    restored.eval()
    after = restored.predict(probe).cpu()
    torch.testing.assert_close(before, after, rtol=0, atol=1e-7)
    assert all(parameter.device.type == "cpu" for parameter in restored.parameters())
    return {"passed": True, "max_prediction_abs_difference": float(torch.max(torch.abs(before - after))),
            "checkpoint_epoch_1_based": int(checkpoint["epoch"]) + 1,
            "checkpoint_sha256": file_hash(Path(checkpoint_path))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["EASE", "NeuMF"], required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    name = args.model.lower() + ("_smoke" if args.smoke else "_first")
    log_path = ROOT / f"logs/{name}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(log_path, mode="w", encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)], force=True)
    logger = logging.getLogger()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    checkpoint_dir = ROOT / "artifacts/checkpoints" / name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    overrides = {"data_path": str(ROOT / "data/processed"), "checkpoint_dir": str(checkpoint_dir),
                 "use_gpu": False, "seed": 2026}
    if args.smoke:
        overrides.update({"epochs": 2 if args.model == "NeuMF" else 1, "eval_step": 1})
    config = Config(model=args.model, dataset="ml100k_fixed",
                    config_file_list=[str(ROOT / "configs/common.yaml"),
                                      str(ROOT / f"configs/{args.model.lower()}.yaml")],
                    config_dict=overrides)
    assert str(config["device"]) == "cpu" and not config["use_gpu"]
    init_seed(config["seed"], config["reproducibility"])
    write_json(ROOT / f"results/{name}_resolved_config.json", config.final_config_dict)
    manifest = json.loads((ROOT / "data/split_manifest.json").read_text(encoding="utf-8"))
    with threadpool_limits(limits=args.threads), PeakMemory() as memory:
        data_started = time.perf_counter()
        dataset = create_dataset(config)
        train_data, valid_data, test_data = data_preparation(config, dataset)
        rows = audit_data(dataset, train_data, valid_data, test_data)
        data_seconds = time.perf_counter() - data_started
        logger.info("DATA_AUDIT_PASSED users=943 items=1682 interactions=100000")
        init_seed(config["seed"], config["reproducibility"])
        build_started = time.perf_counter()
        model = get_model(args.model)(config, train_data.dataset).to("cpu")
        constructor_seconds = time.perf_counter() - build_started
        logger.info("MODEL_INITIALIZED constructor_seconds=%.6f", constructor_seconds)
        base_trainer = get_trainer(config["MODEL_TYPE"], config["model"])
        recorded_class = type("Recorded" + base_trainer.__name__, (RecordingMixin, base_trainer), {})
        trainer = recorded_class(config, model)
        setup_seconds = time.perf_counter() - build_started - constructor_seconds
        fit_started = time.perf_counter()
        best_valid, best_valid_result = trainer.fit(train_data, valid_data, saved=True,
                                                   show_progress=False)
        fit_seconds = time.perf_counter() - fit_started
        build_fit_seconds = time.perf_counter() - build_started
        test_started = time.perf_counter()
        test_result = trainer.evaluate(test_data, load_best_model=True, show_progress=False)
        test_seconds = time.perf_counter() - test_started
        audit_started = time.perf_counter()
        audit = audit_metrics(trainer, test_data, dataset, rows["test"], name, test_result)
        reload_audit = checkpoint_roundtrip(config, train_data, model, trainer.saved_model_file)
        verification_seconds = time.perf_counter() - audit_started
        trainer.tensorboard.flush()
        trainer.tensorboard.close()
    versions = {p: importlib.metadata.version(p) for p in
                ["torch", "recbole", "numpy", "scipy", "pandas", "ray", "pyarrow"]}
    report = {
        "run_name": name, "model": args.model, "smoke_test": args.smoke,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": "cpu", "cuda_available": torch.cuda.is_available(), "threads": args.threads,
        "split_manifest_sha256": file_hash(ROOT / "data/split_manifest.json"),
        "split_hashes": {k: v["sha256"] for k, v in manifest["splits"].items()},
        "data_preparation_seconds": data_seconds,
        "constructor_seconds": constructor_seconds, "trainer_setup_seconds": setup_seconds,
        "fit_wall_seconds_including_validation": fit_seconds,
        "construction_and_fit_wall_seconds": build_fit_seconds,
        "epoch_optimization_seconds": sum(r["optimization_wall_seconds"] for r in trainer.epoch_records),
        "periodic_validation_seconds": sum(r["wall_seconds"] for r in trainer.validation_records),
        "test_evaluation_seconds_including_checkpoint_load": test_seconds,
        "additional_verification_seconds": verification_seconds,
        "peak_process_rss_mib": memory.peak / 1024 ** 2,
        "epochs_run": len(trainer.epoch_records),
        "best_valid_score": float(best_valid), "best_valid_result": best_valid_result,
        "test_result": test_result, "checkpoint": str(Path(trainer.saved_model_file).relative_to(ROOT)),
        "epoch_records": trainer.epoch_records, "validation_records": trainer.validation_records,
        "evaluation_audit": audit, "checkpoint_roundtrip": reload_audit,
        "versions": versions,
        "interpretation_limit": "One fixed configuration and one training seed; no hyperparameter search or significance claim."
    }
    write_json(ROOT / f"results/{name}.json", report)
    logger.info("RUN_COMPLETE %s", json.dumps({"run_name": name, "test": test_result,
                "build_fit_seconds": build_fit_seconds, "peak_rss_mib": report["peak_process_rss_mib"]}))


if __name__ == "__main__":
    main()
