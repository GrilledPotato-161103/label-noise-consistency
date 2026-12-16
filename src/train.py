"""Hydra entry point for training and testing EBOMLC and Phase-1 VAE experiments."""

from typing import Any

import hydra
import lightning as L
import rootutils
from lightning import Callback, LightningDataModule, LightningModule, Trainer
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig

# Register repository root on PYTHONPATH and populate PROJECT_ROOT for Hydra path configs.
rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.utils import (
    RankedLogger,
    extras,
    get_metric_value,
    instantiate_callbacks,
    instantiate_loggers,
    log_hyperparameters,
    task_wrapper,
)

log = RankedLogger(__name__, rank_zero_only=True)


@task_wrapper
def train(cfg: DictConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Lightning training and optional test-set evaluation from a Hydra config.

    Workflow:
    1. Seed all RNGs (`seed_everything`) when `cfg.seed` is set.
    2. Instantiate the datamodule, LightningModule, callbacks, loggers, and Trainer.
    3. Fit the model (`cfg.train=True`), optionally resuming from `cfg.ckpt_path`.
    4. Evaluate on the untouched test split (`cfg.test=True`) using the best validation
       checkpoint (or `cfg.ckpt_path` when `cfg.train=False`).

    Args:
        cfg: Composed Hydra configuration (see `configs/train.yaml`).

    Returns:
        Tuple `(metric_dict, object_dict)` containing logged metrics and instantiated components.
    """
    if cfg.get("seed"):
        L.seed_everything(cfg.seed, workers=True)

    log.info(f"Instantiating datamodule <{cfg.data._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.data)

    log.info(f"Instantiating model <{cfg.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model)

    log.info("Instantiating callbacks...")
    callbacks: list[Callback] = instantiate_callbacks(cfg.get("callbacks"))

    log.info("Instantiating loggers...")
    logger: list[Logger] = instantiate_loggers(cfg.get("logger"))

    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger)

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
        trainer.fit(model=model, datamodule=datamodule, ckpt_path=cfg.get("ckpt_path"))

    train_metrics = trainer.callback_metrics

    if cfg.get("test"):
        log.info("Starting testing!")
        # For train=False runs, honor explicit ckpt_path; otherwise select best val checkpoint.
        ckpt_path = cfg.get("ckpt_path") if not cfg.get("train") else None
        if not ckpt_path and trainer.checkpoint_callback is not None:
            ckpt_path = getattr(trainer.checkpoint_callback, "best_model_path", None)
        if not ckpt_path:
            log.warning("Best ckpt not found! Using current weights for testing...")
            ckpt_path = None
        trainer.test(model=model, datamodule=datamodule, ckpt_path=ckpt_path)
        log.info(f"Best ckpt path: {ckpt_path}")

    test_metrics = trainer.callback_metrics
    metric_dict = {**train_metrics, **test_metrics}
    return metric_dict, object_dict


@hydra.main(version_base="1.3", config_path="../configs", config_name="train.yaml")
def main(cfg: DictConfig) -> float | None:
    """Hydra CLI entry point for training."""
    extras(cfg)
    metric_dict, _ = train(cfg)
    return get_metric_value(metric_dict=metric_dict, metric_name=cfg.get("optimized_metric"))


if __name__ == "__main__":
    main()
