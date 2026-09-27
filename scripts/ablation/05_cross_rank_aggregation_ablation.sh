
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

 