#!/bin/bash

# Define log files
LOG_FILE="scripts/script_output.log"
ERROR_LOG_FILE="scripts/script_error.log"
FAILED_LOG_FILE="scripts/failed_runs.log"

# Clear previous log files
> $LOG_FILE
> $ERROR_LOG_FILE
> $FAILED_LOG_FILE

# Function to run a command and check for failure
run_command() {
    local cmd="$1"
    
    # Run the command and capture the output and error
    { eval "$cmd" 2>&1 | tee -a "$LOG_FILE"; } 2>> "$ERROR_LOG_FILE"
    
    # Check if the command failed
    if [ ${PIPESTATUS[0]} -ne 0 ]; then
        echo "Command failed: $cmd" >> "$FAILED_LOG_FILE"
        echo "Check $ERROR_LOG_FILE for details." >> "$FAILED_LOG_FILE"
    fi
}

# List of commands to execute
commands=(

'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/IMDB-BINARY optimizer.parameters.lr=0.005 model.feature_encoder.out_channels=64 model.backbone.num_layers=1  model.backbone.num_heads=2  model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=128 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/IMDB-MULTI optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=32 model.backbone.num_layers=1  model.backbone.num_heads=2  model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=128 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/MUTAG optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=64 model.backbone.num_layers=2  model.backbone.num_heads=2  model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=32 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/PROTEINS optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=32 model.backbone.num_layers=4  model.backbone.num_heads=2  model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=256 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/amazon_ratings optimizer.parameters.lr=0.005 model.feature_encoder.out_channels=128 model.backbone.num_layers=3  model.backbone.num_heads=2  model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/cocitation_citeseer optimizer.parameters.lr=0.005 model.feature_encoder.out_channels=128 model.backbone.num_layers=2  model.backbone.num_heads=2  model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/cocitation_cora optimizer.parameters.lr=0.005 model.feature_encoder.out_channels=64 model.backbone.num_layers=2  model.backbone.num_heads=2  model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/cocitation_pubmed optimizer.parameters.lr=0.005 model.feature_encoder.out_channels=128 model.backbone.num_layers=2  model.backbone.num_heads=2  model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/minesweeper optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=32 model.backbone.num_layers=2  model.backbone.num_heads=2  model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/roman_empire optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=64 model.backbone.num_layers=2  model.backbone.num_heads=2  model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'

 
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/IMDB-BINARY optimizer.parameters.lr=0.005 model.feature_encoder.out_channels=64 model.backbone.num_layers=1  model.backbone.num_heads=4  model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=128 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/IMDB-MULTI optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=32 model.backbone.num_layers=1  model.backbone.num_heads=4  model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=128 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/MUTAG optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=64 model.backbone.num_layers=2  model.backbone.num_heads=4  model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=32 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/PROTEINS optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=32 model.backbone.num_layers=4  model.backbone.num_heads=4  model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=256 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/amazon_ratings optimizer.parameters.lr=0.005 model.feature_encoder.out_channels=128 model.backbone.num_layers=3  model.backbone.num_heads=4  model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/cocitation_citeseer optimizer.parameters.lr=0.005 model.feature_encoder.out_channels=128 model.backbone.num_layers=2  model.backbone.num_heads=4  model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/cocitation_cora optimizer.parameters.lr=0.005 model.feature_encoder.out_channels=64 model.backbone.num_layers=2  model.backbone.num_heads=4  model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/cocitation_pubmed optimizer.parameters.lr=0.005 model.feature_encoder.out_channels=128 model.backbone.num_layers=2  model.backbone.num_heads=4  model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/minesweeper optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=32 model.backbone.num_layers=2  model.backbone.num_heads=4  model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/roman_empire optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=64 model.backbone.num_layers=2  model.backbone.num_heads=4  model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'


'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/IMDB-BINARY optimizer.parameters.lr=0.005 model.feature_encoder.out_channels=64 model.backbone.num_layers=1  model.backbone.num_heads=8  model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=128 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/IMDB-MULTI optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=32 model.backbone.num_layers=1  model.backbone.num_heads=8  model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=128 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/MUTAG optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=64 model.backbone.num_layers=2  model.backbone.num_heads=8  model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=32 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/PROTEINS optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=32 model.backbone.num_layers=4  model.backbone.num_heads=8  model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=256 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/amazon_ratings optimizer.parameters.lr=0.005 model.feature_encoder.out_channels=128 model.backbone.num_layers=3  model.backbone.num_heads=8  model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/cocitation_citeseer optimizer.parameters.lr=0.005 model.feature_encoder.out_channels=128 model.backbone.num_layers=2  model.backbone.num_heads=8  model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/cocitation_cora optimizer.parameters.lr=0.005 model.feature_encoder.out_channels=64 model.backbone.num_layers=2  model.backbone.num_heads=8  model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/cocitation_pubmed optimizer.parameters.lr=0.005 model.feature_encoder.out_channels=128 model.backbone.num_layers=2  model.backbone.num_heads=8  model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/minesweeper optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=32 model.backbone.num_layers=2  model.backbone.num_heads=8  model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/roman_empire optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=64 model.backbone.num_layers=2  model.backbone.num_heads=8  model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'


'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/IMDB-BINARY optimizer.parameters.lr=0.005 model.feature_encoder.out_channels=64 model.backbone.num_layers=1  model.backbone.num_heads=16  model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=128 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/IMDB-MULTI optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=32 model.backbone.num_layers=1  model.backbone.num_heads=16  model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=128 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/MUTAG optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=64 model.backbone.num_layers=2  model.backbone.num_heads=16  model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=32 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/PROTEINS optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=32 model.backbone.num_layers=4  model.backbone.num_heads=16  model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=256 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/amazon_ratings optimizer.parameters.lr=0.005 model.feature_encoder.out_channels=128 model.backbone.num_layers=3  model.backbone.num_heads=16  model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/cocitation_citeseer optimizer.parameters.lr=0.005 model.feature_encoder.out_channels=128 model.backbone.num_layers=2  model.backbone.num_heads=16  model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/cocitation_cora optimizer.parameters.lr=0.005 model.feature_encoder.out_channels=64 model.backbone.num_layers=2  model.backbone.num_heads=16  model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/cocitation_pubmed optimizer.parameters.lr=0.005 model.feature_encoder.out_channels=128 model.backbone.num_layers=2  model.backbone.num_heads=16  model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/minesweeper optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=32 model.backbone.num_layers=2  model.backbone.num_heads=16  model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'CUDA_VISIBLE_DEVICES=1  python -m topobench model=graph/gmultimamba dataset=graph/roman_empire optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=64 model.backbone.num_layers=2  model.backbone.num_heads=16  model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'



)



# Iterate over the commands and run them
for cmd in "${commands[@]}"; do
    echo "Running: $cmd"
    run_command "$cmd"
done

 

















 