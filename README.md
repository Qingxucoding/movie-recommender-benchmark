# 电影推荐系统

在 MovieLens 100K 固定交互划分下，用全物品排序对比 Popularity、EASE 和 NeuMF。实现覆盖数据校验、统一评估、验证集选参、多种子确认和测试指标复算。

## 实现

- 固定交互划分并按用户校验历史过滤，避免不同候选模型使用不同评估规则。
- 用 RecBole 的 EASE 和 NeuMF 实现完成对比，另设热门度基线。使用验证 NDCG@10 选参，对 NeuMF 用三个训练种子确认。
- 保存冻结配置和独立评估入口，按 Recall@10、NDCG@10、Hit@10、MRR@10 与 Precision@10 进行比较。

## 查看方式

[数据准备](scripts/prepare_data.py) → [默认训练入口](src/run_experiment.py) → [验证集选参](src/run_tuning_campaign.py) → [多种子确认](src/run_pretest_confirmation.py) → [已确认配置评估](src/evaluate_confirmed_selection.py) → [汇总](src/summarize_final_evaluation.py)。[依赖](requirements.in) 和 [公共配置](configs/common.yaml) 记录 CPU 环境及评估协议。

可以在项目根目录使用已有兼容 Python 环境查看下面的基础流程。数据下载地址及校验哈希见 [输入清单](configs/dataset_sources.json)。

```console
python scripts/download_dataset.py --download
python scripts/prepare_data.py
python src/run_experiment.py --model EASE --smoke
```

历史冻结评估入口需要对应的数据划分、已确认配置、权重与运行记录。源码包提供通用配置和验证候选配置。精确复算历史测试需使用原归档。
