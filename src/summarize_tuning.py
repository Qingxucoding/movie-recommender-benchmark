"""Generate validation-only search tables, figures, and a bounded interpretation."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from validation_workflow import ROOT, atomic_json, checked_id, choose_validation_winner
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign-id", type=checked_id, default="validation_search_20261126")
    args = parser.parse_args()
    folder = ROOT / "results" / args.campaign_id
    progress = load(folder / "progress.json")
    assert progress["stage"] == "completed" and progress["completed"] == 14
    trials = load(folder / "all_trials.json")
    frozen = load(folder / "frozen_selection.json")
    rows = []
    for trial in trials:
        config = load(folder / "runs" / trial["run_id"] / "resolved_config.json")
        is_neumf = trial["model"] == "NeuMF"
        rows.append({"run_id": trial["run_id"], "model": trial["model"], "stage": trial["stage"],
                     "variant": trial["variant"], "reg_weight": config.get("reg_weight") if not is_neumf else "",
                     "embedding": config.get("mf_embedding_size", ""),
                     "mlp_hidden": str(config.get("mlp_hidden_size", "")),
                     "learning_rate": config["learning_rate"], "weight_decay": config["weight_decay"],
                     "dropout": config.get("dropout_prob", ""),
                     "negative_ratio": trial["training_accounting"]["negative_samples_per_positive"],
                     "positive_batch_size": trial["training_accounting"]["positive_batch_size"],
                     "updates_per_epoch": trial["training_accounting"]["batches_per_epoch"] if is_neumf else "",
                     "epochs_run": trial["epochs_run"], "best_epoch": trial["best_epoch"],
                     "validation_recall@10": trial["best_validation"]["recall@10"],
                     "validation_ndcg@10": trial["best_validation"]["ndcg@10"],
                     "construction_and_fit_s": trial["timing"]["construction_and_fit_wall_seconds"],
                     "optimization_s": trial["timing"]["optimization_seconds"],
                     "periodic_validation_s": trial["timing"]["periodic_validation_seconds"],
                     "peak_rss_mib": trial["peak_process_rss_mib"],
                     "best_at_budget_boundary": trial["best_at_budget_boundary"],
                     "test_evaluated": False})
    with (folder/"summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atomic_json(folder/"summary.json", rows)
    figures = folder/"figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "savefig.facecolor": "white"})
    ease_rows = [r for r in rows if r["model"] == "EASE"]
    fig, ax = plt.subplots(figsize=(8,4.4), layout="constrained")
    ax.plot([r["reg_weight"] for r in ease_rows], [r["validation_ndcg@10"] for r in ease_rows], "o-", color="#3264a8", lw=2)
    ax.set(xscale="log", xlabel="EASE regularization coefficient (log scale)", ylabel="Validation NDCG@10",
           title="EASE: six predeclared validation configurations")
    ax.set_xticks([10,50,100,250,500,1000], labels=["10","50","100","250","500","1000"])
    ax.grid(alpha=.2)
    for r in ease_rows:
        ax.annotate(f'{r["validation_ndcg@10"]:.4f}', (r["reg_weight"],r["validation_ndcg@10"]),
                    xytext=(0,9), textcoords="offset points", ha="center", fontsize=9)
    ax.margins(y=.18)
    fig.savefig(figures/"ease_regularization.png", dpi=180)
    plt.close(fig)

    a_rows = [r for r in rows if r["stage"] == "NeuMF_A"]
    b_rows = [r for r in rows if r["stage"] == "NeuMF_B"]
    parent_id = frozen["neumf_stage_a_winner"]
    parent = next(r for r in a_rows if r["run_id"] == parent_id)
    pilot = load(ROOT/"results/neumf_first.json")["best_valid_result"]["ndcg@10"]
    fig, axes = plt.subplots(1,2,figsize=(11,4.5), layout="constrained")
    for lr, color in ((.001,"#3264a8"),(.0005,"#cb7037")):
        subset = [r for r in a_rows if r["learning_rate"] == lr]
        axes[0].plot([r["embedding"] for r in subset], [r["validation_ndcg@10"] for r in subset],
                     marker="o", label=f"lr={lr}", color=color, lw=2)
    axes[0].axhline(pilot, color="#777777", ls="--", label="Pilot: 64-d, lr=0.001")
    axes[0].set(xticks=[16,32], xlabel="Embedding dimension (MLP scales with it)",
                ylabel="Validation NDCG@10", title="NeuMF stage A: capacity and learning rate")
    axes[0].legend(frameon=False, fontsize=9)
    labels = ["A winner", "L2: 1e-5", "L2: 1e-4", "Drop: 0.3", "Neg: 4"]
    plotted = [parent] + b_rows
    bars = axes[1].bar(labels, [r["validation_ndcg@10"] for r in plotted],
                       color=["#777777"]+["#3264a8"]*4, width=.65)
    axes[1].bar_label(bars, fmt="%.4f", padding=4, fontsize=9)
    axes[1].axhline(pilot, color="#cb7037", ls="--", lw=1, label="Pilot validation")
    axes[1].set(ylabel="Validation NDCG@10", title="NeuMF stage B: one-factor comparisons",
                ylim=(0,max(r["validation_ndcg@10"] for r in plotted)*1.2))
    axes[1].tick_params(axis="x", labelrotation=18)
    axes[1].legend(frameon=False, fontsize=9, loc="upper left")
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.savefig(figures/"neumf_two_stage_search.png", dpi=180)
    plt.close(fig)

    best_ease = choose_validation_winner([t for t in trials if t["model"] == "EASE"])
    best_nf = choose_validation_winner([t for t in trials if t["model"] == "NeuMF"])
    fig, ax = plt.subplots(figsize=(8,4.3), layout="constrained")
    for t in [next(t for t in trials if t["run_id"] == parent_id), best_nf]:
        data = t["validation_records"]
        ax.plot([r["epoch"] for r in data], [r["ndcg@10"] for r in data], marker="o", ms=3,
                label=f'{t["stage"]}: {t["variant"]}')
    ax.set(xlabel="Epoch", ylabel="Validation NDCG@10", title="Selected NeuMF validation learning curves")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=.2)
    fig.savefig(figures/"selected_neumf_validation_curves.png", dpi=180)
    plt.close(fig)

    pilot_ease = load(ROOT/"results/ease_first.json")["best_valid_result"]["ndcg@10"]
    boundary = [t["run_id"] for t in trials if t["best_at_budget_boundary"]]
    text = '''# 调整后第 1-3 阶段：验证集有限搜索

本次完成运行入口分离、EASE 六组搜索、NeuMF 四组容量/学习率比较及四组单因素比较。全部使用固定 MovieLens 100K 划分、CPU、4 线程和训练种子 2026。此处所有指标均为验证集指标，不能与首轮测试分数直接相减或比较。

## 1. 运行方式

- 新入口 `src/run_validation_trial.py` 要求显式 `--validation-only`、唯一 run ID、配置文件、campaign ID 和训练 seed；已有试验目录禁止覆盖。
- 验证训练器只接受注册的验证 loader，其他 loader 的评估请求会在打分前报错。所有候选仅以验证 NDCG@10 选择参数和检查点。
- `src/evaluate_frozen_selection.py` 是独立最终测试入口，要求冻结清单、模型名和新的 evaluation ID；本次未调用该入口计算指标。
- 保留原 `src/run_experiment.py` 供复现历史 pilot；新调参流程不调用其自动测试部分。
- 测试 loader 仅参与划分静态一致性检查；没有产生新测试指标、测试推荐或最终测试输出目录。原首轮已观察过测试结果，这一事实仍在冻结清单中说明。

## 2. 预先声明的预算与选择规则

EASE 的 lambda 为 10、50、100、250、500、1000。NeuMF A 阶段为维度 16/32、学习率 0.001/0.0005 的四组组合，MLP 随维度分别为 [32,16]/[64,32]。B 阶段使用 A 的验证优胜配置，每次单独更改 L2、dropout 或负采样数量。

所有 NeuMF 候选最多 100 轮，每 5 轮验证，stopping_step=5。本次不临时追加搜索或自动延长上限；达到上限且最好轮次靠近末尾的试验单独标记，不能声称都已充分收敛。

当负采样比由 1 改为 4 时，总 batch size 从 2048 配套设为 5120，保持每批正例 1024、每轮 79 个更新步；因此负例比较没有隐含增加每轮更新次数。样本比例和损失基准仍然改变，训练损失的绝对值不宜跨负例设置直接解释。

模型选择预先规定：EASE 在六组中选择；NeuMF 在八个新候选中选择；只使用验证 NDCG@10，相同分数按 run ID 升序打破并列。首轮 pilot 仅作为参照。

## 3. 验证结果

| 阶段 | 配置 | Recall@10 | NDCG@10 | 最佳轮次 | 实际轮数 | 构建与拟合/秒 |
|---|---|---:|---:|---:|---:|---:|
'''
    for t in trials:
        text += f'| {t["stage"]} | {t["variant"]} | {t["best_validation"]["recall@10"]:.6f} | {t["best_validation"]["ndcg@10"]:.6f} | {t["best_epoch"]} | {t["epochs_run"]} | {t["timing"]["construction_and_fit_wall_seconds"]:.2f} |\n'
    text += f'''
## 4. 冻结配置

| 模型 | 首轮验证 NDCG@10 | 本次最佳验证 NDCG@10 | 相对变化 |
|---|---:|---:|---:|
| EASE | {pilot_ease:.6f} | {best_ease["best_validation"]["ndcg@10"]:.6f} | {(best_ease["best_validation"]["ndcg@10"]/pilot_ease-1)*100:+.2f}% |
| NeuMF | {pilot:.6f} | {best_nf["best_validation"]["ndcg@10"]:.6f} | {(best_nf["best_validation"]["ndcg@10"]/pilot-1)*100:+.2f}% |

EASE 选择 `{best_ease["run_id"]}`，参数为 `{json.dumps(best_ease["parameters"],ensure_ascii=False)}`。

NeuMF A 阶段选择 `{parent_id}`。在八个新候选中，最终选择 `{best_nf["run_id"]}`，参数为 `{json.dumps(best_nf["parameters"],ensure_ascii=False)}`。

冻结清单为 `../results/{args.campaign_id}/frozen_selection.json`，包含配置、检查点及哈希。选择使用验证指标，本次没有据测试分数更换参数。

本次 EASE 从 lambda=250 改为 500 后，验证 NDCG 上升，但 Recall 从 0.250869 小幅降至 0.249952。我们按预先规定的 NDCG 选择配置，没有在看到结果后改用更有利的指标。

四组 NeuMF A 候选的最高 NDCG 为 {parent["validation_ndcg@10"]:.6f}，没有超过首轮 64 维参照的 {pilot:.6f}，因此本轮不支持“缩小容量必然提升”的说法。B 阶段保留这组父配置，只改变声明的因素；八个新候选中以最终冻结的配置表现最好。

## 5. 当前解释与边界

EASE 的验证结果随正则化变化，说明默认参数并非唯一合理选择。NeuMF 的小容量、正则化、dropout 和负例比较属于有限搜索；某个因素没有提升，也应保留为实验观察。各组仅有单个训练种子，不对差异作显著性判断。

最佳验证轮次不低于 90 的候选为：`{", ".join(boundary) if boundary else "无"}`。这些候选可能受到 100 轮预算限制，不能把其相对表现完全归因于参数无效。后续如延长训练，应先固定延长规则，再在验证集选点，并单独记录预算变化。

后续阶段应先检查选中模型是否触及预算边界，再进行确认配置下的多训练种子与最终测试。多种子、重复计时和新数据划分均未在本次执行。测试过滤继续使用原主协议：过滤训练+验证历史。

本次选中 NeuMF 的最佳轮次为 {best_nf["best_epoch"]}，是否属于预算边界：{best_nf["best_at_budget_boundary"]}。L2 两个候选靠近上限的现象需要在解释中保留；当前选中配置本身没有依赖延长上限。

本表耗时是顺序 CPU 运行的单次测量，包含框架设置和周期验证；CPU 负载及持续运行状态会影响耗时。它用于记录本次预算，不能据此给出稳定速度倍率。

## 图

![EASE 正则化搜索](../results/{args.campaign_id}/figures/ease_regularization.png)

![NeuMF 两阶段比较](../results/{args.campaign_id}/figures/neumf_two_stage_search.png)

![选中 NeuMF 的验证曲线](../results/{args.campaign_id}/figures/selected_neumf_validation_curves.png)

## 6. 产物与复跑

- `../results/{args.campaign_id}/plan.json`：搜索前声明的预算与规则。
- `stage_b_plan.json`：A 阶段完成后、B 开始前生成的父配置及四组因素。
- `summary.csv`、`summary.json`：完整验证结果与训练步数、成本。
- `runs/<run_id>/`：输入配置、解析后配置、验证结果、逐用户验证推荐及日志。
- `frozen_selection.json`：后续多种子和最终测试的配置起点。
- `verification.json`：独立产物审计、未测试与首轮保护检查。
- `artifacts/checkpoints/{args.campaign_id}/`：每个试验的最佳验证检查点。

调参入口：`scripts/run_validation_search.ps1`。已完成且配置哈希一致的试验可由控制器复用；部分目录或失败试验不会被静默覆盖。

单次新验证试验示例：

```powershell
& '.\\.venv\\Scripts\\python.exe' -X utf8 '.\\src\\run_validation_trial.py' --model NeuMF --config '<候选配置文件>' --run-id '<新的编号>' --campaign-id '<新的批次编号>' --seed 2026 --validation-only
```

最终测试入口须显式传入冻结清单；本次只检查其帮助与语法，不运行测试评分。
'''
    (ROOT/"docs/validation_search_stages_1_3.md").write_text(text, encoding="utf-8")
    atomic_json(folder/"selected_validation_summary.json", {
        "EASE": {"run_id": best_ease["run_id"], "parameters": best_ease["parameters"],
                 "best_validation": best_ease["best_validation"], "pilot_validation_ndcg": pilot_ease},
        "NeuMF": {"run_id": best_nf["run_id"], "parameters": best_nf["parameters"],
                  "best_validation": best_nf["best_validation"], "pilot_validation_ndcg": pilot},
        "budget_boundary_runs": boundary, "test_evaluated": False})
    print(json.dumps({"campaign": args.campaign_id, "selected_ease": best_ease["run_id"],
                      "selected_neumf": best_nf["run_id"], "budget_boundary_runs": boundary}, ensure_ascii=False))


if __name__ == "__main__":
    main()
