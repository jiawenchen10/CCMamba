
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
