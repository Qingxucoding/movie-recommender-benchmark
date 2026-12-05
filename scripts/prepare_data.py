"""Create one immutable, warm-start, per-user 80/10/10 benchmark."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
DATASET = "ml100k_fixed"
SEED = 2026
HEADER = ["user_id:token", "item_id:token", "rating:float", "timestamp:float"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    source = ROOT / "data/raw/ml-100k.inter"
    with source.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        records = [{"user": int(r["user_id:token"]), "item": int(r["item_id:token"]),
                    "rating": float(r["rating:float"]), "timestamp": int(float(r["timestamp:float"]))}
                   for r in reader]
    assert len(records) == 100_000
    assert len({r["user"] for r in records}) == 943
    assert len({r["item"] for r in records}) == 1682
    assert len({(r["user"], r["item"]) for r in records}) == len(records)
    assert all(1 <= r["rating"] <= 5 for r in records)
    by_user = defaultdict(list)
    for r in records:
        by_user[r["user"]].append(r)
    rng = random.Random(SEED)
    splits = {"train": [], "valid": [], "test": []}
    for user in sorted(by_user):
        rows = sorted(by_user[user], key=lambda r: r["item"])
        rng.shuffle(rows)
        n_valid = max(1, round(0.1 * len(rows)))
        n_test = max(1, round(0.1 * len(rows)))
        n_train = len(rows) - n_valid - n_test
        assert n_train > 0
        splits["train"].extend(rows[:n_train])
        splits["valid"].extend(rows[n_train:n_train + n_valid])
        splits["test"].extend(rows[n_train + n_valid:])

    # Warm-item repair is based only on item presence, never model performance.
    # Move one held-out interaction per cold item to train; keep all users evaluable.
    train_items = {r["item"] for r in splits["train"]}
    all_items = {r["item"] for r in records}
    counts = {name: Counter(r["user"] for r in rows) for name, rows in splits.items()}
    repairs = []
    for item in sorted(all_items - train_items):
        options = [(name, r) for name in ("valid", "test") for r in splits[name]
                   if r["item"] == item and counts[name][r["user"]] > 1]
        assert options, f"Cannot preserve warm items and nonempty evaluation users: {item}"
        name, row = sorted(options, key=lambda p: (p[0] != "valid", p[1]["user"]))[0]
        splits[name].remove(row)
        splits["train"].append(row)
        counts[name][row["user"]] -= 1
        repairs.append({"item": item, "user": row["user"], "from": name, "to": "train"})

    keys = {name: {(r["user"], r["item"]) for r in rows} for name, rows in splits.items()}
    assert not keys["train"] & keys["valid"]
    assert not keys["train"] & keys["test"]
    assert not keys["valid"] & keys["test"]
    assert set.union(*keys.values()) == {(r["user"], r["item"]) for r in records}
    assert {r["item"] for r in splits["train"]} == all_items
    assert all(len({r["user"] for r in rows}) == 943 for rows in splits.values())

    output = ROOT / "data/processed" / DATASET
    output.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, rows in splits.items():
        rows.sort(key=lambda r: (r["user"], r["item"]))
        path = output / f"{DATASET}.{name}.inter"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(HEADER)
            for r in rows:
                writer.writerow([r["user"], r["item"], f'{r["rating"]:g}', r["timestamp"]])
        files[name] = {"file": str(path.relative_to(ROOT)).replace("\\", "/"),
                       "interactions": len(rows), "users": len({r["user"] for r in rows}),
                       "items": len({r["item"] for r in rows}), "sha256": sha256(path),
                       "min_interactions_per_user": min(Counter(r["user"] for r in rows).values())}
    manifest = {
        "dataset": DATASET, "original_dataset": "MovieLens 100K", "split_seed": SEED,
        "users": 943, "items": 1682, "interactions": 100000,
        "raw_sha256": sha256(source), "raw_source": "RecBole v1.2.1 dataset_example mirror",
        "positive_definition": "Every observed rating is an implicit positive; rating magnitude is not used.",
        "split_algorithm": "Python random.Random(2026), sorted users/items, shuffle per user, round(0.1*n) each for valid/test; remainder train; warm-item repair.",
        "warm_item_repairs": repairs, "splits": files,
        "checks": {"unique_user_item_pairs": True, "pairwise_disjoint": True,
                   "all_rows_preserved": True, "all_items_in_train": True,
                   "all_users_present_in_each_split": True},
        "known_limitations": ["Random split is not a temporal next-item prediction experiment.",
                              "Ratings are treated as interactions, not explicit likes or watch counts.",
                              "Warm-item repair changes exact split ratios slightly."]}
    (ROOT / "data/split_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "warm_item_repairs"}, ensure_ascii=False, indent=2))
    print(f"Warm-item repairs: {len(repairs)}")


if __name__ == "__main__":
    main()
