"""Run one immutable CPU trial. Evaluation is restricted to validation data."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import logging
from pathlib import Path
import sys
import time

from validation_workflow import (ROOT, TrialRecordingMixin, ValidationOnlyMixin, atomic_json,
                                 audit_validation, checked_id, sha256)
from run_experiment import PeakMemory, audit_data, checkpoint_roundtrip
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import yaml
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.utils import get_model, get_trainer, init_seed

ALLOWED = {
    "EASE": {"reg_weight"},
    "NeuMF": {"mf_embedding_size", "mlp_embedding_size", "mlp_hidden_size", "dropout_prob",
              "learning_rate", "weight_decay", "train_neg_sample_args", "train_batch_size"},
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["EASE", "NeuMF"], required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-id", type=checked_id, required=True)
    parser.add_argument("--campaign-id", type=checked_id, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--validation-only", action="store_true", required=True)
    args = parser.parse_args()
    specification = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    parameters = specification["parameters"]
    if specification["model"] != args.model or set(parameters) - ALLOWED[args.model]:
        raise ValueError("Trial model mismatch or a non-search protocol parameter was supplied.")
    campaign = ROOT / "results" / args.campaign_id
    directory = campaign / "runs" / args.run_id
    directory.mkdir(parents=True, exist_ok=False)  # never overwrite a completed/partial run
    checkpoint_dir = ROOT / "artifacts/checkpoints" / args.campaign_id / args.run_id
    if checkpoint_dir.exists():
        raise FileExistsError(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(directory / f"{args.run_id}.log", encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)], force=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    overrides = {"data_path": str(ROOT / "data/processed"), "checkpoint_dir": str(checkpoint_dir),
                 "use_gpu": False, "seed": args.seed}
    configuration = [str(ROOT / "configs/common.yaml"), str(ROOT / f"configs/{args.model.lower()}.yaml"),
                     str(args.config)]
    # Candidate metadata is not a RecBole parameter; pass only its whitelisted parameter mapping.
    overrides.update(parameters)
    argv = sys.argv
    try:
        sys.argv = [sys.argv[0]]
        config = Config(model=args.model, dataset="ml100k_fixed", config_file_list=configuration[:2],
                        config_dict=overrides)
    finally:
        sys.argv = argv
    assert str(config["device"]) == "cpu" and config["benchmark_filename"] == ["train", "valid", "test"]
    assert config["epochs"] == (1 if args.model == "EASE" else 100)
    atomic_json(directory / "input_specification.json", specification)
    atomic_json(directory / "resolved_config.json", config.final_config_dict)
    atomic_json(directory / "status.json", {"status": "running", "run_id": args.run_id})
    init_seed(args.seed, True)
    manifest = json.loads((ROOT / "data/split_manifest.json").read_text(encoding="utf-8"))
    with threadpool_limits(args.threads), PeakMemory() as memory:
        started = time.perf_counter()
        dataset = create_dataset(config)
        train_data, valid_data, test_data = data_preparation(config, dataset)
        rows = audit_data(dataset, train_data, valid_data, test_data)
        data_seconds = time.perf_counter() - started
        if args.model == "NeuMF":
            assert int(train_data.step) == 1024, "Positive batch size must be controlled across negative ratios."
            assert len(train_data) == 79
        init_seed(args.seed, True)
        build_started = time.perf_counter()
        model = get_model(args.model)(config, train_data.dataset).to("cpu")
        constructor_seconds = time.perf_counter() - build_started
        base = get_trainer(config["MODEL_TYPE"], args.model)
        recorded = type("Validation" + base.__name__, (TrialRecordingMixin, ValidationOnlyMixin, base), {})
        trainer = recorded(config, model, allowed_validation_loader=valid_data)
        setup_seconds = time.perf_counter() - build_started - constructor_seconds
        fit_started = time.perf_counter()
        best_score, best_result = trainer.fit(train_data, valid_data, saved=True, show_progress=False)
        fit_seconds = time.perf_counter() - fit_started
        build_fit_seconds = time.perf_counter() - build_started
        validation_started = time.perf_counter()
        restored_validation = trainer.evaluate(valid_data, load_best_model=True, show_progress=False)
        final_validation_seconds = time.perf_counter() - validation_started
        assert all(abs(float(best_result[key])-float(restored_validation[key])) < 1e-6 for key in best_result)
        audit_started = time.perf_counter()
        audit = audit_validation(trainer, valid_data, dataset, rows["valid"], directory, restored_validation)
        reload_result = checkpoint_roundtrip(config, train_data, model, trainer.saved_model_file)
        audit_seconds = time.perf_counter() - audit_started
        assert trainer.blocked_non_validation_calls == 0
        assert trainer.validation_evaluation_calls == len(trainer.validation_records) + 1
        trainer.tensorboard.flush()
        trainer.tensorboard.close()
    result = {
        "status": "completed", "run_id": args.run_id, "campaign_id": args.campaign_id,
        "model": args.model, "phase": "validation_only", "stage": specification["stage"],
        "variant": specification["variant"], "parameters": parameters,
        "training_seed": args.seed, "split_seed": manifest["split_seed"],
        "device": "cpu", "threads": args.threads, "cuda_available": torch.cuda.is_available(),
        "split_manifest_sha256": sha256(ROOT / "data/split_manifest.json"),
        "split_hashes": {key: value["sha256"] for key, value in manifest["splits"].items()},
        "input_config": str(args.config.resolve().relative_to(ROOT)).replace("\\", "/"),
        "input_config_sha256": sha256(args.config),
        "best_validation": dict(restored_validation), "best_validation_score": float(best_score),
        "best_epoch": reload_result["checkpoint_epoch_1_based"], "epochs_run": len(trainer.epoch_records),
        "epoch_budget": config["epochs"], "hit_epoch_budget": len(trainer.epoch_records) == config["epochs"],
        "last_validation": trainer.validation_records[-1] if trainer.validation_records else None,
        "best_at_budget_boundary": args.model == "NeuMF" and reload_result["checkpoint_epoch_1_based"] >= 90,
        "training_accounting": {"positive_batch_size": int(train_data.step),
                                "batches_per_epoch": len(train_data),
                                "total_training_batches": sum(row["batches_or_optimizer_steps"] for row in trainer.epoch_records),
                                "negative_samples_per_positive": 0 if args.model == "EASE" else config["train_neg_sample_args"]["sample_num"]},
        "timing": {"data_preparation_seconds": data_seconds, "constructor_seconds": constructor_seconds,
                   "trainer_setup_seconds": setup_seconds, "fit_wall_seconds_including_validation": fit_seconds,
                   "construction_and_fit_wall_seconds": build_fit_seconds,
                   "optimization_seconds": sum(row["optimization_wall_seconds"] for row in trainer.epoch_records),
                   "periodic_validation_seconds": sum(row["wall_seconds"] for row in trainer.validation_records),
                   "best_checkpoint_validation_seconds": final_validation_seconds, "audit_seconds": audit_seconds},
        "peak_process_rss_mib": memory.peak / 1024 ** 2,
        "epoch_records": trainer.epoch_records, "validation_records": trainer.validation_records,
        "validation_audit": audit, "checkpoint_restore": reload_result,
        "checkpoint": str(Path(trainer.saved_model_file).relative_to(ROOT)).replace("\\", "/"),
        "evaluation_guard": {"allowed_phase": "validation", "validation_calls": trainer.validation_evaluation_calls,
                             "blocked_non_validation_calls": trainer.blocked_non_validation_calls,
                             "test_evaluation_calls": 0, "test_metrics_computed": False,
                             "test_loader_usage": "Static split-integrity checks only; never evaluated."},
        "runner_source_sha256": sha256(Path(__file__)),
        "workflow_source_sha256": sha256(ROOT / "src/validation_workflow.py"),
        "package_versions": {p: importlib.metadata.version(p) for p in ["recbole", "torch", "numpy", "scipy"]},
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(directory / "result.json", result)
    atomic_json(directory / "status.json", {"status": "completed", "run_id": args.run_id})
    print(json.dumps({"run_id": args.run_id, "best_validation": restored_validation,
                      "best_epoch": result["best_epoch"], "epochs": result["epochs_run"],
                      "fit_seconds": build_fit_seconds, "test_evaluated": False}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
