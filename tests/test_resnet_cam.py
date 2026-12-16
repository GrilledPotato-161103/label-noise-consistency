"""Frozen-backbone training, cached split alignment, and live corrector CAM tests."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from hydra import compose, initialize
from lightning import Trainer
from omegaconf import OmegaConf
from torch import nn

from src.data.datamodule.frozen_features import (
    FrozenFeatureCacheCallback,
    FrozenFeatureCIFAR10DataModule,
)
from src.models.components.frozen_resnet import FrozenResNet18Classifier
from src.models.components.label_correction import LabelCorrectionNetwork
from src.models.ebomlc_module import EBOMLCLitModule
from src.models.utils import GradCAM
from src.utils.callback.cam import CAMVisualizerCallback, CorrectorAttributionModel
from tests.test_ebomlc_datamodule import NativeCIFAR


@pytest.fixture(autouse=True)
def single_thread() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(7)


def model() -> EBOMLCLitModule:
    return EBOMLCLitModule(
        net=FrozenResNet18Classifier(weights=None),
        meta_net=LabelCorrectionNetwork(512, 10, embedding_dim=4, hidden_dim=8, dropout=0.3),
        use_classifier_features=True,
    )


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FrozenFeatureCIFAR10DataModule:
    monkeypatch.setattr(
        "src.data.datamodule.ebomlc.CIFAR10",
        lambda root, train, download: NativeCIFAR(train),
    )
    clean = np.asarray(NativeCIFAR(True).targets)
    noisy = (clean + 1) % 10
    path = tmp_path / "labels.npz"
    np.savez(path, sample_index=np.arange(60), clean_labels=clean, noisy_labels=noisy)
    return FrozenFeatureCIFAR10DataModule(
        cache_dir=str(tmp_path / "cache"),
        membership_cache_path=str(path),
        selection_mode="saved",
        batch_size=10,
        extraction_batch_size=20,
        clean_fraction=0.15,
        validation_fraction=0.15,
    )


def test_frozen_backbone_and_live_class_specific_gradients() -> None:
    current = model()
    net = current.net
    signature = net.feature_signature()
    current.train()
    assert net.classifier.training and not net.backbone.training
    assert all(not parameter.requires_grad for parameter in net.backbone.parameters())
    images = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        features = net.extract_features(images)
    torch.testing.assert_close(net(images), net(features))
    assert not current._features(images).requires_grad
    current.eval()
    before = GradCAM(net, net.cam_target_layer).explain(images, 0)
    wrapper = CorrectorAttributionModel(net, current.meta_net, torch.tensor([1, 2]))
    with torch.inference_mode():
        after = GradCAM(wrapper, "net." + net.cam_target_layer).explain(images, 1)
    assert before.heatmaps.shape == after.heatmaps.shape == (2, 1, 32, 32)
    assert before.native_heatmaps.shape == (2, 1, 7, 7)
    assert before.channel_weights.shape == after.channel_weights.shape == (2, 512, 1, 1)
    assert after.channel_weights.abs().sum() > 0
    torch.testing.assert_close(
        wrapper(images).softmax(1), current._correct(features, torch.tensor([1, 2]))
    )
    assert all(parameter.grad is None for parameter in current.parameters())
    assert net.feature_signature() == signature
    assert all(not module._forward_hooks for module in current.modules())
    # Classifier changes do not invalidate the encoder cache.
    with torch.no_grad():
        net.classifier.weight.add_(1)
    assert net.feature_signature() == signature
    live = torch.randn(2, 512, requires_grad=True)
    current.meta_net(live, torch.tensor([1, 2])).sum().backward()
    assert live.grad is None


def test_cache_alignment_reuse_and_partial_resume(
    data: FrozenFeatureCIFAR10DataModule, tmp_path: Path
) -> None:
    current = model()
    with pytest.raises(RuntimeError):
        data.cam_images(torch.tensor([0]))
    with pytest.raises(RuntimeError):
        data.cache_features(current.net, tmp_path)
    data.setup()
    data.cache_features(current.net, tmp_path)
    cached = data.validation.dataset.tensors
    features, clean, observed, indices = cached
    assert features.shape == (60, 512)
    assert torch.equal(observed, (clean + 1) % 10)
    assert torch.equal(indices, torch.arange(60))
    assert len(data.noisy_train) == 40 and len(data.clean_train) == len(data.validation) == 10
    with torch.no_grad():
        torch.testing.assert_close(
            features[:2],
            current.net.extract_features(data.cam_images(torch.tensor([0, 1]))),
            rtol=1e-4,
            atol=1e-5,
        )
    expected = features.clone()
    data.cache_features(current.net, tmp_path)
    cache_files = list(data.cache_dir.glob("*.json"))
    assert len(cache_files) == 1
    progress = json.loads(cache_files[0].read_text())
    assert progress["completed_samples"] == 80
    # Restore raw loaders and resume from the flushed prefix of an interrupted extraction.
    data.features_cached = False
    data.noisy_train = None
    data.setup()
    progress["completed_samples"] = 20
    cache_files[0].write_text(json.dumps(progress))
    data.cache_features(current.net, tmp_path)
    torch.testing.assert_close(data.validation.dataset.tensors[0], expected)
    data.features_cached = False
    data.noisy_train = None
    data.setup()
    progress = json.loads(cache_files[0].read_text())
    progress["identity"]["version"] = -1
    cache_files[0].write_text(json.dumps(progress))
    with pytest.raises(ValueError, match="identity"):
        data.cache_features(current.net, tmp_path)
    current.net.backbone.requires_grad_(True)
    with pytest.raises(ValueError, match="frozen"):
        data.cache_features(current.net, tmp_path)


class FakeWandbLogger:
    def __init__(self) -> None:
        self.images: list[dict[str, Any]] = []
        self.metrics: list[dict[str, Any]] = []

    def log_image(self, **kwargs: Any) -> None:
        self.images.append(kwargs)

    def log_metrics(self, metrics: dict[str, Any], step: int) -> None:
        self.metrics.append(metrics)


def test_validation_callback_logs_both_groups_and_actual_post_cam(
    data: FrozenFeatureCIFAR10DataModule, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("src.utils.callback.cam.WandbLogger", FakeWandbLogger)
    current = model().eval()
    data.setup()
    data.cache_features(current.net, tmp_path)
    with torch.no_grad():
        current.net.classifier.bias[0] = 100
        current.meta_net.net[-1].bias[1] = 100
    logger = FakeWandbLogger()
    trainer: Any = SimpleNamespace(
        sanity_checking=False,
        is_global_zero=True,
        current_epoch=0,
        global_step=4,
        datamodule=data,
        loggers=[logger],
    )
    callback = CAMVisualizerCallback(str(tmp_path / "cams"), samples_per_group=1)
    callback.on_validation_epoch_start(trainer, current)
    features, clean, observed, indices = next(iter(data.val_dataloader()))
    with torch.no_grad():
        output = {
            "classifier_labels": current(features).argmax(1),
            "corrected_labels": current._correct(features, observed).argmax(1),
            "clean_labels": clean,
            "observed_labels": observed,
            "sample_index": indices,
        }
    # Repeated candidates exercise reservoir replacement without accumulating images.
    for _ in range(4):
        callback.on_validation_batch_end(trainer, current, output, None, 0)
    with torch.inference_mode():
        callback.on_validation_epoch_end(trainer, current)
    assert len(logger.images) == 2
    assert all(len(call["images"]) == 1 and call["step"] == 4 for call in logger.images)
    manifest = json.loads((tmp_path / "cams/epoch_0001/manifest.json").read_text())
    assert len(manifest["samples"]) == 2 and all(
        value == 4 for value in manifest["matches"].values()
    )
    for record in manifest["samples"]:
        if record["group"] == "classifier_wrong_corrector_right":
            assert record["clean_label"] == record["corrected_label"] != record["classifier_label"]
        else:
            assert record["clean_label"] == record["classifier_label"] != record["corrected_label"]
        assert record["observed_label"] != record["clean_label"]
        path = tmp_path / "cams/epoch_0001" / record["image"]
        assert path.stat().st_size > 1000
        with np.load(path.with_suffix(".npz")) as arrays:
            assert arrays["corrector_channel_weights"].shape == (1, 512, 1, 1)
            assert np.abs(arrays["corrector_channel_weights"]).sum() > 0
    assert all(parameter.grad is None for parameter in current.parameters())
    trainer.current_epoch = 1
    callback.on_validation_epoch_start(trainer, current)
    callback.on_validation_epoch_end(trainer, current)
    assert len(logger.images) == 2  # Empty groups emit counts without fabricated examples.
    # A near-tie can change a cached candidate's live outcome. It must be
    # excluded with diagnostics rather than mislabeled or stopping training.
    trainer.current_epoch = 2
    callback.on_validation_epoch_start(trainer, current)
    native_zero = int(indices[clean == 0][0])
    from src.utils.callback.cam import GROUPS, _Case

    stale = _Case(native_zero, 0, 1, 1, 0)
    callback.samples[GROUPS[0]] = [stale]
    callback.seen[GROUPS[0]] = 1
    callback.on_validation_epoch_end(trainer, current)
    skipped = json.loads((tmp_path / "cams/epoch_0003/manifest.json").read_text())
    assert len(skipped["skipped_ambiguous"]) == 1 and skipped["samples"] == []
    assert len(logger.images) == 2
    # Wrong-class ties that leave the outcome unchanged use the live class for
    # both the CAM target and its caption.
    trainer.current_epoch = 3
    callback.on_validation_epoch_start(trainer, current)
    native_one = int(indices[clean == 1][0])
    callback.samples[GROUPS[0]] = [
        replace(
            stale,
            sample_index=native_one,
            clean_label=1,
            observed_label=2,
            classifier_label=2,
            corrected_label=1,
        )
    ]
    callback.seen[GROUPS[0]] = 1
    callback.on_validation_epoch_end(trainer, current)
    stable = json.loads((tmp_path / "cams/epoch_0004/manifest.json").read_text())
    assert stable["samples"][0]["classifier_label"] == 0
    assert len(logger.images) == 3
    # A genuinely inconsistent feature cache still fails explicitly.
    data.train_features[native_one].add_(10)
    with pytest.raises(AssertionError):
        callback.on_validation_epoch_end(trainer, current)
    trainer.sanity_checking = True
    callback.on_validation_batch_end(trainer, current, None, None, 0)
    callback.on_validation_epoch_end(trainer, current)
    trainer.sanity_checking = False
    trainer.is_global_zero = False
    callback.on_validation_epoch_end(trainer, current)
    trainer.is_global_zero = True
    with pytest.raises(ValueError, match="native indices"):
        callback.on_validation_batch_end(trainer, current, None, None, 0)


@pytest.mark.parametrize("accelerator", ["cpu", "gpu"])
def test_lightning_trains_heads_with_frozen_encoder(
    data: FrozenFeatureCIFAR10DataModule, tmp_path: Path, accelerator: str
) -> None:
    if accelerator == "gpu" and not torch.cuda.is_available():
        pytest.skip("CUDA-enabled PyTorch required")
    current = model()
    initial = current.net.feature_signature()
    head = current.net.classifier.weight.detach().clone()
    corrector = current.meta_net.embedding.weight.detach().clone()
    callback = CAMVisualizerCallback(str(tmp_path / "cam"), samples_per_group=1)
    trainer = Trainer(
        accelerator=accelerator,
        devices=1,
        max_epochs=1,
        limit_train_batches=2,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        callbacks=[FrozenFeatureCacheCallback(str(tmp_path)), callback],
    )
    trainer.fit(current, datamodule=data)
    assert data.features_cached
    assert current.net.feature_signature() == initial
    assert not torch.equal(current.net.classifier.weight.cpu(), head)
    assert not torch.equal(current.meta_net.embedding.weight.cpu(), corrector)
    assert all(not parameter.requires_grad for parameter in current.net.backbone.parameters())
    assert all(parameter.grad is None for parameter in current.net.backbone.parameters())
    assert len(trainer.optimizers[0].param_groups[0]["params"]) == 2
    frozen_report = json.loads((tmp_path / "frozen_backbone.json").read_text())
    assert (
        frozen_report["backbone_unchanged"] and frozen_report["backbone_trainable_parameters"] == 0
    )
    trainer.test(current, datamodule=data)


def test_invalid_options_and_hydra(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError):
        FrozenResNet18Classifier(num_classes=1, weights=None)
    with pytest.raises(ValueError):
        FrozenResNet18Classifier(weights=None).extract_features(torch.zeros(1, 4))
    with pytest.raises(ValueError):
        FrozenFeatureCIFAR10DataModule(cache_dir="none", extraction_batch_size=0)
    with pytest.raises(ValueError):
        CAMVisualizerCallback("none", samples_per_group=0)
    with pytest.raises(ValueError):
        EBOMLCLitModule(nn.Linear(2, 2), nn.Linear(2, 2), use_classifier_features=True)
    monkeypatch.setenv("PROJECT_ROOT", str(Path(__file__).resolve().parents[1]))
    monkeypatch.setenv("WANDB_RUN_ID", "test-resnet-cam")
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(config_name="train", overrides=["experiment=ebomlc_resnet18_wandb"])
    cfg.paths.output_dir = str(tmp_path)
    cfg.paths.work_dir = str(tmp_path)
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert resolved["trainer"]["accelerator"] == "gpu"
    assert resolved["model"]["meta_net"]["feature_dim"] == 512
    assert resolved["callbacks"]["cam"]["samples_per_group"] == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_cached_and_live_features_agree_without_tf32() -> None:
    net = FrozenResNet18Classifier(weights=None).cuda().eval()
    images = torch.randn(4, 3, 32, 32, device="cuda")
    previous_tf32 = torch.backends.cudnn.allow_tf32
    with torch.no_grad():
        cached = net.extract_features(images)
    live = torch.cat(
        [net.extract_features(image[None].detach().requires_grad_(True)) for image in images]
    )
    torch.testing.assert_close(live, cached, rtol=1e-4, atol=1e-4)
    assert torch.backends.cudnn.allow_tf32 == previous_tf32
    signature = net.feature_signature()
    net.strict_fp32 = False
    assert net.feature_signature() != signature
