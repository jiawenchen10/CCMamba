#!/bin/bash
# ============================================================================
# 实验 4: 排序策略消融 (canonical / bfs / degree / random) —— 真实数据
# ----------------------------------------------------------------------------
# models/nn/simplicial/smambas.py::SMamba 已经实现了排序消融的接口
# (ordering="canonical"|"bfs"|"degree"|"random"|"norm_desc"|"norm_asc"|
# "reverse")，但仓库现有的 configs/model/simplicial/smamba.yaml 从来没有
# 显式传过 ordering 参数，一直用的是默认值 canonical（也就是完全没有用到
# 拓扑感知排序）。
#
# 这个实验直接回答"拓扑感知排序 (bfs/degree) 相比 canonical/random 到底有没有
# 实际帮助"——这是回应"Mamba 理解图结构有问题"这个质疑最直接的正面证据。
#
# 注意: 命令行里通过 model.backbone.ordering=... 覆盖，需要 SMamba 的
# __init__ 签名支持 ordering 这个关键字（已经支持，见 smambas.py 第 309 行）。
# 深度固定在一个中等值 (比如 4) 上跑排序消融，避免深度和排序两个维度一起变
# 导致结果难以解读；如果想要"深度 x 排序"的完整交叉表，可以把 DEPTHS 也加进
# --multirun 的组合里（去掉下面 FIXED_DEPTH，换成 model.backbone.n_layers=${DEPTHS}）。
# ============================================================================
set -e

RESULTS_DIR="EDIT_ME/results/ordering_ablation"
WANDB_PROJECT="EDIT_ME_wandb_project"

mkdir -p "$RESULTS_DIR"

FIXED_DEPTH=4
SEEDS="0,3,5,7,9"
ORDERINGS="canonical,bfs,degree,random"

DATASETS=(cocitation_cora cocitation_citeseer)

for ds in "${DATASETS[@]}"; do
    echo "=== [smamba ordering ablation] dataset=$ds ==="
    python -m topobench \
        model=simplicial/smamba \
        dataset=graph/${ds} \
        model.feature_encoder.out_channels=64 \
        model.backbone.n_layers=${FIXED_DEPTH} \
        model.backbone.ordering=${ORDERINGS} \
        dataset.split_params.data_seed=${SEEDS} \
        dataset.dataloader_params.batch_size=1 \
        transforms.graph2simplicial_lifting.signed=True \
        trainer.max_epochs=1000 trainer.min_epochs=50 \
        trainer.check_val_every_n_epoch=1 \
        callbacks.early_stopping.patience=50 \
        logger.wandb.project=${WANDB_PROJECT} \
        --multirun >> "${RESULTS_DIR}/smamba_ordering_${ds}.log"
done

echo "全部跑完，结果日志在 ${RESULTS_DIR}/ 下。"
echo "建议同时对照 scripts/analysis/run_depth_probe_simplicial.py 在合成瓶颈图上"
echo "跑出来的 sensitivity-vs-hop 曲线，看真实数据的排序消融和合成诊断是否一致。"
