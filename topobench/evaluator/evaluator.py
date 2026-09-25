"""This module contains the Evaluator class that is responsible for computing the metrics."""

import torch
from torchmetrics import Metric, MetricCollection
from torchmetrics.functional.classification import (
    binary_average_precision,
    binary_auroc,
)

from topobench.evaluator import METRICS, AbstractEvaluator


class MaskedMultilabelMetric(Metric):
    """Macro OGB-style metric that ignores missing labels task by task."""

    full_state_update = False

    def __init__(self, metric_name: str):
        super().__init__()
        self.metric_name = metric_name
        self.add_state("predictions", default=[], dist_reduce_fx="cat")
        self.add_state("targets", default=[], dist_reduce_fx="cat")

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        self.predictions.append(preds.detach())
        self.targets.append(target.detach())

    def compute(self):
        predictions = torch.cat(self.predictions, dim=0)
        targets = torch.cat(self.targets, dim=0)
        values = []
        for task_id in range(targets.size(1)):
            valid = ~torch.isnan(targets[:, task_id])
            task_target = targets[valid, task_id].long()
            task_pred = predictions[valid, task_id]
            if task_target.numel() == 0 or task_target.unique().numel() < 2:
                continue
            if self.metric_name == "auroc":
                value = binary_auroc(task_pred, task_target)
            else:
                value = binary_average_precision(task_pred, task_target)
            values.append(value)
        if not values:
            return torch.tensor(float("nan"), device=predictions.device)
        return torch.stack(values).mean()


class TBEvaluator(AbstractEvaluator):
    r"""Evaluator class that is responsible for computing the metrics.

    Parameters
    ----------
    task : str
        The task type. It can be either "classification" or "regression".
    **kwargs : dict
        Additional arguments for the class. The arguments depend on the task.
        In "classification" scenario, the following arguments are expected:
        - num_classes (int): The number of classes.
        - metrics (list[str]): A list of classification metrics to be computed.
        In "regression" scenario, the following arguments are expected:
        - metrics (list[str]): A list of regression metrics to be computed.
    """

    def __init__(self, task, **kwargs):
        # Define the task
        self.task = task

        # Define the metrics depending on the task
        if kwargs["num_classes"] > 1 and self.task == "classification":
            # Note that even for binary classification, we use multiclass metrics
            # Accoding to the torchmetrics documentation (https://lightning.ai/docs/torchmetrics/stable/classification/accuracy.html#torchmetrics.classification.MulticlassAccuracy)
            # This setup should work correctly
            parameters = {"num_classes": kwargs["num_classes"]}
            parameters["task"] = "multiclass"
            metric_names = kwargs["metrics"]

        elif self.task == "multilabel classification":
            parameters = {"num_classes": kwargs["num_classes"]}
            parameters["task"] = "multilabel"
            parameters["num_labels"] = kwargs["num_classes"]
            metric_names = kwargs["metrics"]

        elif self.task == "regression":
            parameters = {}
            metric_names = kwargs["metrics"]

        else:
            raise ValueError(f"Invalid task {task}")

        metrics = {}
        for name in metric_names:
            if self.task == "multilabel classification" and name in {
                "auroc",
                "average_precision",
            }:
                metrics[name] = MaskedMultilabelMetric(name)
            elif name in ["recall", "precision", "auroc"]:
                metrics[name] = METRICS[name](average="macro", **parameters)

            else:
                metrics[name] = METRICS[name](**parameters)
        self.metrics = MetricCollection(metrics)

        self.best_metric = {}

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(task={self.task}, metrics={self.metrics})"

    def update(self, model_out: dict):
        r"""Update the metrics with the model output.

        Parameters
        ----------
        model_out : dict
            The model output. It should contain the following keys:
            - logits : torch.Tensor
            The model predictions.
            - labels : torch.Tensor
            The ground truth labels.

        Raises
        ------
        ValueError
            If the task is not valid.
        """
        preds = model_out["logits"].cpu()
        target = model_out["labels"].cpu()

        if self.task == "regression":
            self.metrics.update(preds, target.unsqueeze(1))

        elif self.task == "classification":
            if target.dim() > 1 and target.size(-1) == 1:
                target = target.squeeze(-1)
            target = target.long()
            self.metrics.update(preds, target)

        elif self.task == "multilabel classification":
            self.metrics.update(preds, target)

        else:
            raise ValueError(f"Invalid task {self.task}")

    def compute(self):
        r"""Compute the metrics.

        Returns
        -------
        dict
            Dictionary containing the computed metrics.
        """
        return self.metrics.compute()

    def reset(self):
        """Reset the metrics.

        This method should be called after each epoch.
        """
        self.metrics.reset()
