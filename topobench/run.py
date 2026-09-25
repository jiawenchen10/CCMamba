"""Main entry point for training and testing models."""

import random
from typing import Any
import threading
import time
import pynvml
from typing import Optional

import hydra
import lightning as L
import numpy as np
import rootutils
import torch
from lightning import Callback, LightningModule, Trainer
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig, OmegaConf

from hydra.core.hydra_config import HydraConfig
import os
os.environ["WANDB_MODE"] = "disabled"
import sys
sys.path.append('/public/chenjiawen/HG/TopoBench')
from topobench.data.preprocessor import PreProcessor
from topobench.dataloader import TBDataloader
from topobench.utils import (
    RankedLogger,
    extras,
    get_metric_value,
    instantiate_callbacks,
    instantiate_loggers,
    log_hyperparameters,
    task_wrapper,
)
from topobench.utils.config_resolvers import (
    get_default_metrics,
    get_default_trainer,
    get_default_transform,
    get_monitor_metric,
    get_monitor_mode,
    get_required_lifting,
    infer_in_channels,
    infer_num_cell_dimensions,
)

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
# ------------------------------------------------------------------------------------ #
# the setup_root above is equivalent to:
# - adding project root dir to PYTHONPATH
#       (so you don't need to force user to install project as a package)
#       (necessary before importing any local modules e.g. `from src import utils`)
# - setting up PROJECT_ROOT environment variable
#       (which is used as a base for paths in "configs/paths/default.yaml")
#       (this way all filepaths are the same no matter where you run the code)
# - loading environment variables from ".env" in root dir
#
# you can remove it if you:
# 1. either install project as a package or move entry files to project root dir
# 2. set `root_dir` to "." in "configs/paths/default.yaml"
#
# more info: https://github.com/ashleve/rootutils
# ------------------------------------------------------------------------------------ #


OmegaConf.register_new_resolver(
    "get_default_metrics", get_default_metrics, replace=True
)
OmegaConf.register_new_resolver(
    "get_default_trainer", get_default_trainer, replace=True
)
OmegaConf.register_new_resolver(
    "get_default_transform", get_default_transform, replace=True
)
OmegaConf.register_new_resolver(
    "get_required_lifting", get_required_lifting, replace=True
)
OmegaConf.register_new_resolver(
    "get_monitor_metric", get_monitor_metric, replace=True
)
OmegaConf.register_new_resolver(
    "get_monitor_mode", get_monitor_mode, replace=True
)
OmegaConf.register_new_resolver(
    "infer_in_channels", infer_in_channels, replace=True
)
OmegaConf.register_new_resolver(
    "infer_num_cell_dimensions", infer_num_cell_dimensions, replace=True
)
OmegaConf.register_new_resolver(
    "parameter_multiplication", lambda x, y: int(int(x) * int(y)), replace=True
)


def initialize_hydra() -> DictConfig:
    """Initialize Hydra when main is not an option (e.g. tests).

    Returns
    -------
    DictConfig
        A DictConfig object containing the config tree.
    """
    hydra.initialize(
        version_base="1.3", config_path="../configs", job_name="run"
    )
    cfg = hydra.compose(config_name="run.yaml")
    return cfg



def get_num_layers(backbone_cfg):
    """Safely extract number of layers from backbone config."""
    if "n_layers" in backbone_cfg:
        return backbone_cfg.n_layers
    elif "num_layers" in backbone_cfg:
        return backbone_cfg.num_layers
    elif "layers" in backbone_cfg:
        return backbone_cfg.layers
    else:
        return "unknown"
    
def get_num_heads(backbone_cfg):
    """Safely extract number of layers from backbone config."""
    if "n_heads" in backbone_cfg:
        return backbone_cfg.n_heads
    elif "num_heads" in backbone_cfg:
        return backbone_cfg.num_heads
    else:
        return "unknown"


def get_d_state(backbone_cfg):
    """Safely extract number of layers from backbone config."""
    if "d_state" in backbone_cfg:
        return backbone_cfg.d_state
    elif "d_state" in backbone_cfg:
        return backbone_cfg.d_state
    else:
        return "unknown"


def _sanitize_path_part(value):
    """Return a filesystem-friendly path component for result directories."""
    return str(value).replace("\\", "_").replace("/", "_").replace(" ", "_")


def get_result_dataset_name(cfg):
    """Resolve the dataset name used only for result directories."""
    loader_params = cfg.dataset.loader.parameters
    result_name = loader_params.get("result_name")
    if result_name:
        return _sanitize_path_part(result_name)

    try:
        dataset_choice = HydraConfig.get().runtime.choices.get("dataset")
    except Exception:
        dataset_choice = None
    if dataset_choice:
        return _sanitize_path_part(os.path.basename(str(dataset_choice)))

    return _sanitize_path_part(loader_params.get("data_name", "default_dataset"))
    
    
def get_transform_name(transforms_cfg):
    """Safely extract transform_name from transforms config."""
    # 检查配置是否为空
    if not transforms_cfg:
        return "unknown"
        
    # 如果是 Hydra 的 DictConfig 或标准的 Python 字典
    # 推荐使用 .get() 方法，这样即使键不存在也不会报错，而是返回默认值 "unknown"
    if hasattr(transforms_cfg, "get"):
        return transforms_cfg.get("transform_name", "unknown")
    
    # 兼容直接使用属性访问 (dot notation) 的情况
    elif hasattr(transforms_cfg, "transform_name"):
        return transforms_cfg.transform_name
        
    else:
        return "unknown"
       
    
    

import threading
import time
from typing import Optional
import pynvml


class GPUMonitor:
    def __init__(self, device_id: int = 0, interval: float = 0.2):
        self.device_id = device_id
        self.interval = interval

        self.start_memory_mb = 0.0
        self.end_memory_mb = 0.0
        self.peak_memory_mb = 0.0
        self.util_samples = []

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self):
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_id)

        mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        self.start_memory_mb = mem_info.used / (1024 ** 2)
        self.peak_memory_mb = self.start_memory_mb

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._monitor, args=(handle,), daemon=True
        )
        self._thread.start()

    def _monitor(self, handle):
        while not self._stop_event.is_set():
            try:
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                util_info = pynvml.nvmlDeviceGetUtilizationRates(handle)

                used_mb = mem_info.used / (1024 ** 2)
                self.peak_memory_mb = max(self.peak_memory_mb, used_mb)
                self.util_samples.append(util_info.gpu)
            except Exception:
                pass

            time.sleep(self.interval)

    def stop(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1)

        handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_id)
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        self.end_memory_mb = mem_info.used / (1024 ** 2)

        pynvml.nvmlShutdown()

        return {
            "start_memory_mb": round(self.start_memory_mb, 2),
            "peak_memory_mb": round(self.peak_memory_mb, 2),
            "end_memory_mb": round(self.end_memory_mb, 2),
            "delta_peak_mb": round(self.peak_memory_mb - self.start_memory_mb, 2),
            "delta_end_mb": round(self.end_memory_mb - self.start_memory_mb, 2),
            "avg_gpu_util_%": round(
                sum(self.util_samples) / len(self.util_samples), 2
            ) if self.util_samples else 0.0,
        }




torch.set_num_threads(1)
log = RankedLogger(__name__, rank_zero_only=True)


@task_wrapper
def run(cfg: DictConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train the model.

    Can additionally evaluate on a testset, using best weights obtained during training.

    This method is wrapped in optional @task_wrapper decorator, that controls
    the behavior during failure. Useful for multiruns, saving info about the
    crash, etc.

    Parameters
    ----------
    cfg : DictConfig
        Configuration composed by Hydra.

    Returns
    -------
    tuple[dict[str, Any], dict[str, Any]]
        A tuple with metrics and dict with all instantiated objects.
    """
    # Set seed for random number generators in pytorch, numpy and python.random
    # if cfg.get("seed"):
    L.seed_everything(cfg.seed, workers=True)
    # Seed for torch
    torch.manual_seed(cfg.seed)
    # Seed for numpy
    np.random.seed(cfg.seed)
    # Seed for python random
    random.seed(cfg.seed)

    start_time = time.time()
    gpu_monitor = None
    if torch.cuda.is_available() and cfg.get("monitor_gpu", True):
        visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
        first_visible_device = visible_devices.split(",", maxsplit=1)[0].strip()
        monitor_device_id = (
            int(first_visible_device) if first_visible_device.isdigit() else 0
        )
        gpu_monitor = GPUMonitor(device_id=monitor_device_id, interval=0.5)
        gpu_monitor.start()
        log.info(
            "Started real-time GPU memory monitoring on physical GPU %s.",
            monitor_device_id,
        )

    # Instantiate and load dataset
    log.info(f"Instantiating loader <{cfg.dataset.loader._target_}>")
    dataset_loader = hydra.utils.instantiate(new_func(cfg))
    dataset, dataset_dir = dataset_loader.load()
    # Preprocess dataset and load the splits
    log.info("Instantiating preprocessor...")
    transform_config = cfg.get("transforms", None)
    preprocessor = PreProcessor(dataset, dataset_dir, transform_config)
    dataset_train, dataset_val, dataset_test = (
        preprocessor.load_dataset_splits(cfg.dataset.split_params)
    )

    # A train=false, test=false invocation is used by experiment scripts solely
    # to materialize reusable transformed datasets. Do not create a model,
    # trainer, logger, checkpoint, or misleading all-zero result for this mode.
    if not cfg.get("train") and not cfg.get("test"):
        if gpu_monitor is not None:
            gpu_monitor.stop()
        log.info("Cache-only preprocessing completed; skipping training and testing.")
        return {}, {
            "cfg": cfg,
            "preprocessor": preprocessor,
            "dataset_train": dataset_train,
            "dataset_val": dataset_val,
            "dataset_test": dataset_test,
        }

    # Prepare datamodule
    log.info("Instantiating datamodule...")
    if cfg.dataset.parameters.task_level in ["node", "graph"]:
        datamodule = TBDataloader(
            dataset_train=dataset_train,
            dataset_val=dataset_val,
            dataset_test=dataset_test,
            **cfg.dataset.get("dataloader_params", {}),
        )
    else:
        raise ValueError("Invalid task_level")

    # Model for us is Network + logic: inputs backbone, readout, losses
    log.info(f"Instantiating model <{cfg.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(
        cfg.model,
        evaluator=cfg.evaluator,
        optimizer=cfg.optimizer,
        loss=cfg.loss,
    )

    log.info("Instantiating callbacks...")
    callbacks: list[Callback] = instantiate_callbacks(cfg.get("callbacks"))

    log.info("Instantiating loggers...")
    logger: list[Logger] = instantiate_loggers(cfg.get("logger"))

    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(
        cfg.trainer,
        callbacks=callbacks,
        logger=logger,
        num_sanity_val_steps=0,
    )

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "callbacks": callbacks,
        "logger": logger,
        "trainer": trainer,
    }

    if logger:
        log.info("Logging hyperparameters!")
        log_hyperparameters(object_dict)

    if cfg.get("train"):
        log.info("Starting training!")
        trainer.fit(
            model=model, datamodule=datamodule, ckpt_path=cfg.get("ckpt_path")
        )

    total_train_time = time.time() - start_time
    gpu_stats = {}
    if gpu_monitor is not None:
        gpu_stats = gpu_monitor.stop()

        log.info(
            "GPU stats | "
            f"start={gpu_stats['start_memory_mb']:.1f} MB | "
            f"peak={gpu_stats['peak_memory_mb']:.1f} MB | "
            f"end={gpu_stats['end_memory_mb']:.1f} MB | "
            f"Δpeak={gpu_stats['delta_peak_mb']:.1f} MB | "
            f"avg util={gpu_stats['avg_gpu_util_%']:.1f}%"
        )

    train_metrics = trainer.callback_metrics

    if cfg.get("test"):
        log.info("Starting testing!")
        test_best_model_path = True
        if cfg.get("ckpt_path"):
            ckpt_path = cfg.ckpt_path
            log.info(
                f"Attempting to load weights from the provided ckpt_path: {ckpt_path}"
            )
            try:
                trainer.test(
                    model=model, datamodule=datamodule, ckpt_path=ckpt_path
                )
                log.info(trainer.test(
                    model=model, datamodule=datamodule, ckpt_path=ckpt_path
                ))
                test_best_model_path = False  # do not test "best model" if a valid ckpt_path is provided
            except FileNotFoundError:
                log.warning(
                    f"No checkpoint file found at the provided ckpt_path: {ckpt_path}."
                )
                log.info("Trying with best model instead...")
        if test_best_model_path:
            ckpt_path = trainer.checkpoint_callback.best_model_path
            if ckpt_path == "":
                log.warning(
                    "Best ckpt not found! Using current weights for testing..."
                )
                ckpt_path = None
            trainer.test(
                model=model, datamodule=datamodule, ckpt_path=ckpt_path
            )
            log.info(trainer.test(
                model=model, datamodule=datamodule, ckpt_path=ckpt_path
            ))

    test_metrics = trainer.callback_metrics

    # Merge train and test metrics
    metric_dict = {**train_metrics, **test_metrics}
    metric_dict["total_train_time_sec"] = total_train_time
    if gpu_stats:
        metric_dict.update({
            "gpu_start_memory_mb": gpu_stats["start_memory_mb"],
            "gpu_peak_memory_mb": gpu_stats["peak_memory_mb"],
            "gpu_end_memory_mb": gpu_stats["end_memory_mb"],
            "gpu_delta_peak_mb": gpu_stats["delta_peak_mb"],    
            "gpu_delta_end_mb": gpu_stats["delta_end_mb"],
            "avg_gpu_util_%": gpu_stats["avg_gpu_util_%"],
            "gpu_delta_peak_gb": gpu_stats["delta_peak_mb"] / 1024,
        })


    log.info("=" * 40)

    
    
    log.info("✅ FINAL TEST METRICS".center(40))
    log.info("=" * 40)
    log.info(f"Accuracy: {test_metrics.get('test/accuracy', 0):.4f}")
    log.info(f"AUROC:    {test_metrics.get('test/auroc', 0):.4f}")
    log.info(
        f"Average Precision: {test_metrics.get('test/average_precision', 0):.4f}"
    )
    log.info(f"Precision: {test_metrics.get('test/precision', 0):.4f}")
    log.info(f"Recall:    {test_metrics.get('test/recall', 0):.4f}")
    log.info(f"Loss:      {test_metrics.get('test/loss', 0):.4f}")
    log.info(f"Total Training Time: {total_train_time:.2f} seconds")
    log.info("=" * 40)




    # -----------------------------
    # Save metrics by dataset & model name from Hydra choices
    # -----------------------------

    backbone_target = cfg.model.backbone.get("_target_", "UnknownBackbone")
    default_model_name = (
        backbone_target.split(".")[-1] if "." in backbone_target else backbone_target
    )
    model_name = cfg.model.get("results_model_name", default_model_name)
    dataset_name = get_result_dataset_name(cfg)
    # transform = cfg.model.transforms.get('transform_name', 'unknown')
    
    
    n_layers = str(get_num_layers(cfg.model.backbone))
    n_heads = str(get_num_heads(cfg.model.backbone))
    d_state = str(get_d_state(cfg.model.backbone))
    # transformer = str(get_d_state(cfg.model.backbone))

    # Use Hydra's current output directory (respects --multirun)

    output_base = cfg.get("results_root", "/public/chenjiawen/HG/TopoBench/results")
    seed_name = f"seed_{cfg.seed}"
    data_seed_name = f"data_seed_{cfg.dataset.split_params.data_seed}"
    metrics_dir = os.path.join(
        output_base,
        dataset_name,
        model_name,
        n_layers,
        n_heads,
        d_state,
        seed_name,
        data_seed_name,
    )
    os.makedirs(metrics_dir, exist_ok=True)



    metrics_path = os.path.join(metrics_dir, "final_metrics.txt")
    with open(metrics_path,"a") as f:
        f.write("FINAL TEST METRICS\n")
        f.write("=" * 50 + "\n")
        f.write(f"Dataset:     {dataset_name}\n")
        f.write(f"Model:       {model_name}\n")
        f.write(f"Layers (n):  {n_layers}\n")
        f.write("-" * 50 + "\n")
        f.write(f"Accuracy:    {test_metrics.get('test/accuracy', 0):.4f}\n")
        f.write(f"AUROC:       {test_metrics.get('test/auroc', 0):.4f}\n")
        f.write(
            "Average Precision: "
            f"{test_metrics.get('test/average_precision', 0):.4f}\n"
        )
        f.write(f"Precision: {test_metrics.get('test/precision', 0):.4f}\n")
        f.write(f"Recall:    {test_metrics.get('test/recall', 0):.4f}\n")
        f.write(f"Loss:      {test_metrics.get('test/loss', 0):.4f}\n")
        f.write(f"Total Training Time: {total_train_time:.2f} seconds\n")

        if gpu_stats:
            f.write(f"GPU Start Memory: {gpu_stats['start_memory_mb']:.1f} MB\n")
            f.write(f"GPU Peak Memory:  {gpu_stats['peak_memory_mb']:.1f} MB\n")
            f.write(f"GPU End Memory:   {gpu_stats['end_memory_mb']:.1f} MB\n")
            f.write(
                f"GPU Delta Peak Memory: {gpu_stats['delta_peak_mb']:.1f} MB "
                f"({gpu_stats['delta_peak_mb'] / 1024:.2f} GB)\n"
            )
            f.write(f"GPU Avg Util:     {gpu_stats['avg_gpu_util_%']:.1f} %\n")
        else:
            f.write("GPU Stats: unavailable\n")

        f.write(f"Seed:        {cfg.seed}\n")
        f.write(f"Data Seed:   {cfg.dataset.split_params.data_seed}\n")
        f.write("=" * 50 + "\n")

        

    log.info(f"✅ Metrics saved to: {metrics_path}")

    
    return metric_dict, object_dict

def new_func(cfg):
    return cfg.dataset.loader


def count_number_of_parameters(
    model: torch.nn.Module, only_trainable: bool = True
) -> int:
    """Count the number of trainable params.

    If all params, specify only_trainable = False.

    Ref:
        - https://discuss.pytorch.org/t/how-do-i-check-the-number-of-parameters-of-a-model/4325/9?u=brando_miranda
        - https://stackoverflow.com/questions/49201236/check-the-total-number-of-parameters-in-a-pytorch-model/62764464#62764464

    Parameters
    ----------
    model : torch.nn.Module
        The model.
    only_trainable : bool, optional
        If True, only count trainable parameters (default: True).

    Returns
    -------
    int
        The number of parameters.
    """
    if only_trainable:
        num_params: int = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
    else:  # counts trainable and none-traibale
        num_params: int = sum(p.numel() for p in model.parameters() if p)
    assert num_params > 0, f"Err: {num_params=}"
    return int(num_params)


@hydra.main(
    version_base="1.3", config_path="../configs", config_name="run.yaml"
)
def main(cfg: DictConfig) -> float | None:
    """Main entry point for training.

    Parameters
    ----------
    cfg : DictConfig
        Configuration composed by Hydra.

    Returns
    -------
    float | None
        Optional[float] with optimized metric value.
    """
    # apply extra utilities
    # (e.g. ask for tags if none are provided in cfg, print cfg tree, etc.)
    extras(cfg)

    # train the model
    metric_dict, _ = run(cfg)

    # safely retrieve metric value for hydra-based hyperparameter optimization
    metric_value = get_metric_value(
        metric_dict=metric_dict, metric_name=cfg.get("optimized_metric")
    )

    # return optimized metric
    return metric_value


if __name__ == "__main__":
    main()
