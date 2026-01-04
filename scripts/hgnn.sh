#!/bin/bash

LOG_FILE="results/oversmoth/251108simplicialsmambascript_output.log"
ERROR_LOG_FILE="results/oversmoth/251108simplicialsmambascript_error.log"
FAILED_LOG_FILE="results/oversmoth/251108simplicialsmambafailed_runs.log"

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

commands=(


'python -m topobench model=hypergraph/hypergin dataset=graph/IMDB-BINARY optimizer.parameters.lr=0.001 model.feature_encoder.out_channels=128  model.backbone.n_layers=4 model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=128 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypergin dataset=graph/IMDB-MULTI optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=128  model.backbone.n_layers=4 model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=256 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypergin dataset=graph/MUTAG optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=128  model.backbone.n_layers=3 model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=32 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypergin dataset=graph/PROTEINS optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=128  model.backbone.n_layers=2 model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=128 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypergin dataset=graph/amazon_ratings optimizer.parameters.lr=0.001 model.feature_encoder.out_channels=128 model.backbone.n_layers=1 model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypergin dataset=graph/minesweeper optimizer.parameters.lr=0.001 model.feature_encoder.out_channels=128 model.backbone.n_layers=1 model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypergin dataset=graph/roman_empire optimizer.parameters.lr=0.001 model.feature_encoder.out_channels=128 model.backbone.n_layers=2 model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypergin dataset=graph/cocitation_cora optimizer.parameters.lr=0.001 model.feature_encoder.out_channels=128 model.backbone.n_layers=2 model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypergin dataset=graph/cocitation_citeseer optimizer.parameters.lr=0.001 model.feature_encoder.out_channels=128  model.backbone.n_layers=2 model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypergin dataset=graph/cocitation_pubmed optimizer.parameters.lr=0.001 model.feature_encoder.out_channels=128 model.backbone.n_layers=2 model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'

'python -m topobench model=hypergraph/hypersage dataset=graph/IMDB-BINARY optimizer.parameters.lr=0.001 model.feature_encoder.out_channels=128  model.backbone.n_layers=4 model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=128 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypersage dataset=graph/IMDB-MULTI optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=128  model.backbone.n_layers=4 model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=256 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypersage dataset=graph/MUTAG optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=128  model.backbone.n_layers=3 model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=32 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypersage dataset=graph/PROTEINS optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=128  model.backbone.n_layers=2 model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=128 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypersage dataset=graph/amazon_ratings optimizer.parameters.lr=0.001 model.feature_encoder.out_channels=128 model.backbone.n_layers=1 model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypersage dataset=graph/minesweeper optimizer.parameters.lr=0.001 model.feature_encoder.out_channels=128 model.backbone.n_layers=1 model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypersage dataset=graph/roman_empire optimizer.parameters.lr=0.001 model.feature_encoder.out_channels=128 model.backbone.n_layers=2 model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypersage dataset=graph/cocitation_cora optimizer.parameters.lr=0.001 model.feature_encoder.out_channels=128 model.backbone.n_layers=2 model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypersage dataset=graph/cocitation_citeseer optimizer.parameters.lr=0.001 model.feature_encoder.out_channels=128  model.backbone.n_layers=2 model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypersage dataset=graph/cocitation_pubmed optimizer.parameters.lr=0.001 model.feature_encoder.out_channels=128 model.backbone.n_layers=2 model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'


'python -m topobench model=hypergraph/hypergat dataset=graph/IMDB-BINARY optimizer.parameters.lr=0.001 model.feature_encoder.out_channels=128  model.backbone.n_layers=4 model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=128 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypergat dataset=graph/IMDB-MULTI optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=128  model.backbone.n_layers=4 model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=256 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypergat dataset=graph/MUTAG optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=128  model.backbone.n_layers=3 model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=32 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypergat dataset=graph/PROTEINS optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=128  model.backbone.n_layers=2 model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=128 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypergat dataset=graph/amazon_ratings optimizer.parameters.lr=0.001 model.feature_encoder.out_channels=128 model.backbone.n_layers=1 model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypergat dataset=graph/minesweeper optimizer.parameters.lr=0.001 model.feature_encoder.out_channels=128 model.backbone.n_layers=1 model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypergat dataset=graph/roman_empire optimizer.parameters.lr=0.001 model.feature_encoder.out_channels=128 model.backbone.n_layers=2 model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypergat dataset=graph/cocitation_cora optimizer.parameters.lr=0.001 model.feature_encoder.out_channels=128 model.backbone.n_layers=2 model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypergat dataset=graph/cocitation_citeseer optimizer.parameters.lr=0.001 model.feature_encoder.out_channels=128  model.backbone.n_layers=2 model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypergat dataset=graph/cocitation_pubmed optimizer.parameters.lr=0.001 model.feature_encoder.out_channels=128 model.backbone.n_layers=2 model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'

 

'python -m topobench model=hypergraph/hypermultigat dataset=graph/IMDB-BINARY optimizer.parameters.lr=0.001 model.feature_encoder.out_channels=128 model.backbone.n_layers=3 model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=256 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypermultigat dataset=graph/IMDB-MULTI optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=128 model.backbone.n_layers=3 model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=128 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypermultigat dataset=graph/MUTAG optimizer.parameters.lr=0.001 model.feature_encoder.out_channels=128 model.backbone.n_layers=3 model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=64 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypermultigat dataset=graph/PROTEINS optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=128 model.backbone.n_layers=3 model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=128 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=500 trainer.min_epochs=50 trainer.check_val_every_n_epoch=5 callbacks.early_stopping.patience=10 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypermultigat dataset=graph/amazon_ratings optimizer.parameters.lr=0.001 model.feature_encoder.out_channels=128 model.backbone.n_layers=1 model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypermultigat dataset=graph/cocitation_citeseer optimizer.parameters.lr=0.001 model.feature_encoder.out_channels=128 model.backbone.n_layers=2 model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypermultigat dataset=graph/cocitation_cora optimizer.parameters.lr=0.001 model.feature_encoder.out_channels=128 model.backbone.n_layers=2 model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypermultigat dataset=graph/cocitation_pubmed optimizer.parameters.lr=0.001 model.feature_encoder.out_channels=128 model.backbone.n_layers=1 model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypermultigat dataset=graph/minesweeper optimizer.parameters.lr=0.001 model.feature_encoder.out_channels=128 model.backbone.n_layers=1 model.feature_encoder.proj_dropout=0.25 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'
'python -m topobench model=hypergraph/hypermultigat dataset=graph/roman_empire optimizer.parameters.lr=0.01 model.feature_encoder.out_channels=128 model.backbone.n_layers=1 model.feature_encoder.proj_dropout=0.5 dataset.dataloader_params.batch_size=1 dataset.split_params.data_seed=0,3,5,7,9 trainer.max_epochs=1000 trainer.min_epochs=50 trainer.check_val_every_n_epoch=1 callbacks.early_stopping.patience=50 logger.wandb.project=TopoBench --multirun'






)


# Iterate over the commands and run them
for cmd in "${commands[@]}"; do
    echo "Running: $cmd"
    run_command "$cmd"
done
















