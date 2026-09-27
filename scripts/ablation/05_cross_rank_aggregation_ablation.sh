#!/bin/bash
# ============================================================================
# 实验 5: 跨阶(cross-rank)聚合方式消融 —— 等权求和 vs 门控加权
# ----------------------------------------------------------------------------
# 对应讨论中"TopoTuneMamba 里不同 route 的输出目前是直接求和，建议加一个
# 对照组"这条实验。已经在代码里补了一个门控版本:
#     topobench/nn/backbones/combinatorial/topossm_gated.py::TopoTuneMambaGated
#     configs/model/combinatorial/topossm_gated.yaml
# 这里跑 topossm (原始等权求和) vs topossm_gated (softmax 门控加权) 的深度扫描
# 对比，看这一步是否真的是被低估的过膨胀瓶颈来源。
#
# 注意: 这两个 config 用的都是 combinatorial complex (CofaceCCLifting)，需要
# 数据集支持这个 lifting，先用小一点的数据集跑通 (比如 cocitation_cora)。
# ============================================================================
set -e

RESULTS_DIR="EDIT_ME/results/cross_rank_aggregation_ablation"
WANDB_PROJECT="EDIT_ME_wandb_project"

mkdir -p "$RESULTS_DIR"

DEPTHS="1,2,4,8"
SEEDS="0,3,5,7,9"

DATASETS=(cocitation_cora)

for ds in "${DATASETS[@]}"; do
    echo "=== [topossm: 等权求和] dataset=$ds ==="
    python -m topobench \
        model=combinatorial/topossm \
        dataset=graph/${ds} \
        model.backbone.layers=${DEPTHS} \
        dataset.split_params.data_seed=${SEEDS} \
        dataset.dataloader_params.batch_size=1 \
        trainer.max_epochs=1000 trainer.min_epochs=50 \
        trainer.check_val_every_n_epoch=1 \
        callbacks.early_stopping.patience=50 \
        logger.wandb.project=${WANDB_PROJECT} \
        --multirun >> "${RESULTS_DIR}/topossm_sum_${ds}.log"

    echo "=== [topossm_gated: softmax 门控加权] dataset=$ds ==="
    python -m topobench \
        model=combinatorial/topossm_gated \
        dataset=graph/${ds} \
        model.backbone.layers=${DEPTHS} \
        dataset.split_params.data_seed=${SEEDS} \
        dataset.dataloader_params.batch_size=1 \
        trainer.max_epochs=1000 trainer.min_epochs=50 \
        trainer.check_val_every_n_epoch=1 \
        callbacks.early_stopping.patience=50 \
        logger.wandb.project=${WANDB_PROJECT} \
        --multirun >> "${RESULTS_DIR}/topossm_gated_${ds}.log"
done

 