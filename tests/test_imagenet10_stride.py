"""Unit and parity tests for Original ImageNet-10, 1/2^n stride selection, and frozen adapter."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet18

from scripts.select_stride_checkpoints import (
    dyadic_target_accuracy,
    select_dyadic_stride_checkpoints,
)
from src.data.components.imagenet10 import (
    CIFAR10_NON_OVERLAPPING_CLASSES,
    CIFAR10_OVERLAPPING_CLASSES,
    ORIGINAL_IMAGENET10_CLASSES,
    ORIGINAL_IMAGENET10_SYNSETS,
    load_imagenet10_datasets,
)
from src.data.datamodule.ebomlc_cifar100 import (
    CIFAR100_FINE_TO_COARSE,
    build_cifar100_noisy_labels,
)
from src.models.components.checkpoint_frozen_resnet import (
    CheckpointFrozenResNet18Classifier,
    apply_cifar_resnet_stem,
    compute_per_coordinate_rms,
)
from src.models.components.label_correction import LabelCorrectionNetwork
from src.models.ebomlc_module import EBOMLCLitModule
from src.models.utils.hook import Breakpoint
from src.models.utils.scoped_breakpoint import ScopedBreakpointSession
from src.models.utils.var import BreakpointContext, BreakpointOutput


def _write_dummy_synset_tree(root: Path, per_class: int) -> None:
    """Create tiny valid PNG files for all 10 canonical ImageNet-10 synsets plus 1 extra synset."""
    rng = np.random.default_rng(0)
    for synset in (*ORIGINAL_IMAGENET10_SYNSETS, "n99999999"):
        folder = root / synset
        folder.mkdir(parents=True, exist_ok=True)
        for idx in range(per_class):
            arr = rng.integers(0, 255, size=(16, 16, 3), dtype=np.uint8)
            Image.fromarray(arr).save(folder / f"img_{idx:03d}.png")


def test_original_imagenet10_metadata_and_loaders(tmp_path: Path) -> None:
    """Verify canonical 10 synsets, CIFAR-10 overlap partition, and both folder layouts."""
    assert len(ORIGINAL_IMAGENET10_CLASSES) == 10
    assert len(set(ORIGINAL_IMAGENET10_SYNSETS)) == 10
    assert len(CIFAR10_OVERLAPPING_CLASSES) == 7
    assert CIFAR10_NON_OVERLAPPING_CLASSES == ("deer", "frog", "horse")

    # Layout 1: explicit train/ and val/ (with an extra unrelated synset ignored automatically).
    explicit_root = tmp_path / "explicit"
    _write_dummy_synset_tree(explicit_root / "train", per_class=3)
    _write_dummy_synset_tree(explicit_root / "val", per_class=2)
    tf = transforms.ToTensor()
    train_ds, val_ds, meta = load_imagenet10_datasets(explicit_root, tf, tf)
    assert meta["layout"] == "explicit_train_val"
    assert len(train_ds) == 30
    assert len(val_ds) == 20

    # Layout 2: single flat folder split deterministically into stratified train + val.
    flat_root = tmp_path / "flat"
    _write_dummy_synset_tree(flat_root, per_class=5)
    train_flat, val_flat, meta_flat = load_imagenet10_datasets(
        flat_root, tf, tf, val_per_class=2, split_seed=7
    )
    assert meta_flat["layout"] == "stratified_single_folder"
    assert len(train_flat) == 30
    assert len(val_flat) == 20


def test_dyadic_stride_checkpoint_selection() -> None:
    """Verify A_target(n) = A_max - (A_max - A_0)/2^n picks first crossing strictly on IN-10 val."""
    # Synthetic monotonic-with-jitter val curve from 0.10 to 0.90 (span = 0.80).
    accs = [0.10, 0.25, 0.34, 0.52, 0.71, 0.81, 0.86, 0.88, 0.90, 0.89]
    records = [
        {
            "tag": f"cand_{i}",
            "checkpoint_path": f"/tmp/cand_{i}.pt",
            "step": i * 10,
            "epoch": i,
            "imagenet10_val_acc": acc,
            "imagenet10_val_loss": 2.0 - acc,
        }
        for i, acc in enumerate(accs)
    ]
    selected, summary = select_dyadic_stride_checkpoints(
        records,
        exponents=(0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, math.inf),
        baseline_acc=0.10,
    )
    assert summary["peak_val_acc_a_max"] == pytest.approx(0.90)
    assert dyadic_target_accuracy(0.10, 0.90, 1.0) == pytest.approx(0.50)
    assert dyadic_target_accuracy(0.10, 0.90, 2.0) == pytest.approx(0.70)
    assert dyadic_target_accuracy(0.10, 0.90, 3.0) == pytest.approx(0.80)

    by_id = {entry["checkpoint_id"]: entry for entry in selected}
    assert by_id["n_0"]["source_tag"] == "cand_0"
    assert by_id["n_0p5"]["source_tag"] == "cand_2"  # target ~0.334 -> first >= is 0.34
    assert by_id["n_1"]["source_tag"] == "cand_3"  # target 0.50 -> 0.52
    assert by_id["n_2"]["source_tag"] == "cand_4"  # target 0.70 -> 0.71
    assert by_id["n_3"]["source_tag"] == "cand_5"  # target 0.80 -> 0.81
    assert by_id["n_4"]["source_tag"] == "cand_6"  # target 0.85 -> 0.86
    assert by_id["n_5"]["source_tag"] == "cand_7"  # target 0.875 -> 0.88
    assert by_id["n_inf"]["source_tag"] == "cand_8"  # peak 0.90


def test_checkpoint_frozen_resnet_strict_loading_parity_and_signatures(tmp_path: Path) -> None:
    """Verify strict key checking, RMS=1 positive-orthant scaling, 32-image parity, and signature."""
    torch.manual_seed(123)
    src_resnet = resnet18(weights=None, num_classes=10).eval()
    # Wrap with `module.backbone.` prefix plus an `fc.` head to test normalization & stripping.
    wrapped_state = {f"module.backbone.{k}": v for k, v in src_resnet.state_dict().items()}
    ckpt_path = tmp_path / "imagenet10_backbone.pt"
    torch.save({"state_dict": wrapped_state}, ckpt_path)

    # Corrupted checkpoint missing a key must fail loudly.
    broken_state = {k: v for k, v in wrapped_state.items() if "layer4.1.conv2" not in k}
    broken_path = tmp_path / "broken.pt"
    torch.save({"state_dict": broken_state}, broken_path)
    with pytest.raises(ValueError, match="strict full-key coverage"):
        CheckpointFrozenResNet18Classifier(checkpoint_path=str(broken_path))

    # Load clean checkpoint and compute Global Per-Coordinate RMS = 1 scalar.
    raw_model = CheckpointFrozenResNet18Classifier(
        checkpoint_path=str(ckpt_path), strict_fp32=True, feature_scale=1.0
    ).eval()
    images = torch.randn(32, 3, 32, 32)
    with torch.inference_mode():
        raw_feats = raw_model.extract_features(images)
    assert bool((raw_feats >= 0).all())
    rms = compute_per_coordinate_rms(raw_feats)
    scale = 1.0 / rms

    # Verify Global Per-Coordinate RMS = 1 preserves Z >= 0 and sets per-coord RMS to 1.0.
    scaled_model = CheckpointFrozenResNet18Classifier(
        checkpoint_path=str(ckpt_path), strict_fp32=True, feature_scale=scale
    ).eval()
    with torch.inference_mode():
        scaled_feats = scaled_model.extract_features(images)
    assert bool((scaled_feats >= 0).all())
    assert compute_per_coordinate_rms(scaled_feats) == pytest.approx(1.0, rel=1e-5)

    # Build a random orthogonal 512x512 rotation matrix (Intervention C) and check parity.
    q_mat, _ = torch.linalg.qr(torch.randn(512, 512))
    proj_path = tmp_path / "rotation_q.npy"
    np.save(proj_path, q_mat.numpy().astype(np.float32))
    proj_model = CheckpointFrozenResNet18Classifier(
        checkpoint_path=str(ckpt_path),
        strict_fp32=True,
        feature_scale=scale,
        projection_path=str(proj_path),
        post_projection_scale=1.0,
    ).eval()

    with torch.inference_mode():
        live_feats = proj_model.extract_features(images)
        cached_passthrough = proj_model.extract_features(live_feats)
        live_logits = proj_model(images)
        cached_logits = proj_model(live_feats)

    # Exact parity between cached 2D features and live 4D RGB pass (zero double-scaling).
    assert float((live_feats - cached_passthrough).abs().max().item()) < 1e-6
    assert float((live_logits - cached_logits).abs().max().item()) < 1e-6

    # Cryptographic feature_signature() must change on scale or projection change.
    sig_raw = raw_model.feature_signature()
    sig_scaled = scaled_model.feature_signature()
    sig_proj = proj_model.feature_signature()
    assert len({sig_raw, sig_scaled, sig_proj}) == 3


def test_as_is_ebomlc_compatibility_and_scoped_breakpoint_cleanup(tmp_path: Path) -> None:
    """Verify untouched EBOMLCLitModule works with CheckpointFrozenResNet18Classifier + clean hooks."""
    torch.manual_seed(7)
    src_resnet = resnet18(weights=None, num_classes=10).eval()
    ckpt_path = tmp_path / "ckpt.pt"
    torch.save({"backbone_state_dict": src_resnet.state_dict()}, ckpt_path)

    net = CheckpointFrozenResNet18Classifier(
        num_classes=10, checkpoint_path=str(ckpt_path), feature_scale=1.25
    )
    meta_net = LabelCorrectionNetwork(feature_dim=512, num_classes=10, hidden_dim=32)
    module = EBOMLCLitModule(net=net, meta_net=meta_net, num_classes=10, use_classifier_features=True)

    # Run untouched EBOMLC optimizer step directly on cached 512-dim features.
    opt = module.configure_optimizers()
    clean_z = torch.rand(8, 512)
    clean_y = torch.arange(8) % 10
    noisy_z = torch.rand(8, 512)
    noisy_y = (torch.arange(8) + 1) % 10

    def upper() -> torch.Tensor:
        logits = module(clean_z)
        corr = module._correct(module._features(clean_z), clean_y)
        mix = module.rho * logits.softmax(dim=-1) + (1 - module.rho) * corr
        return torch.nn.functional.nll_loss(mix.clamp_min(1e-8).log(), clean_y)

    def lower() -> torch.Tensor:
        logits = module(noisy_z)
        corr = module._correct(module._features(noisy_z), noisy_y)
        return -(corr * logits.log_softmax(dim=-1)).sum(dim=-1).mean()

    opt.zero_grad()
    loss = opt.step(closure=upper, lower_closure=lower)
    assert torch.isfinite(loss)
    assert all(not p.requires_grad for p in net.backbone.parameters())

    # Verify ScopedBreakpointSession leaks zero entries even on exception.
    before_keys = set(Breakpoint.list_of_breakpoints.keys())
    captured: list[torch.Tensor] = []

    def capture_cb(ctx: BreakpointContext) -> BreakpointOutput:
        captured.append(ctx.output.detach())
        return BreakpointOutput(fn_name="cap", output=ctx.output, valid=True)

    with pytest.raises(RuntimeError, match="boom"), ScopedBreakpointSession(net) as session:
        session.add("backbone.layer4.1", capture_cb, name="probe")
        with torch.inference_mode():
            _ = net(torch.randn(2, 3, 32, 32))
        raise RuntimeError("boom")

    assert len(captured) == 1
    assert captured[0].shape == (2, 512, 7, 7)
    assert set(Breakpoint.list_of_breakpoints.keys()) == before_keys
    assert len(net.backbone.layer4[1]._forward_hooks) == 0


def test_cifar10_stem_to_cifar100_ebomlc_and_noise_modes(tmp_path: Path) -> None:
    """Verify native 32x32 CIFAR-stem ResNet-18, CIFAR-100 noise modes, and 100-class EBOMLC."""
    torch.manual_seed(99)
    cifar_resnet = apply_cifar_resnet_stem(resnet18(weights=None, num_classes=10)).eval()
    ckpt_path = tmp_path / "cifar10_stem_resnet18.pt"
    torch.save({"backbone_state_dict": cifar_resnet.state_dict()}, ckpt_path)

    net = CheckpointFrozenResNet18Classifier(
        num_classes=100,
        checkpoint_path=str(ckpt_path),
        stem="cifar",
        input_dataset="cifar100",
        backbone_dataset="cifar10",
        strict_fp32=True,
        feature_scale=1.0,
    ).eval()

    # Native 32x32 stem yields 4x4 spatial maps at layer4.1 (no upsampling needed for Grad-CAM).
    captured: list[torch.Tensor] = []

    def cap_cb(ctx: BreakpointContext) -> BreakpointOutput:
        captured.append(ctx.output.detach())
        return BreakpointOutput(fn_name="cap", output=ctx.output, valid=True)

    images = torch.randn(32, 3, 32, 32)
    with ScopedBreakpointSession(net) as session:
        session.add("backbone.layer4.1", cap_cb, name="cifar_probe")
        with torch.inference_mode():
            live_feats = net.extract_features(images)
            cached_feats = net.extract_features(live_feats)
    assert captured[0].shape == (32, 512, 4, 4)
    assert float((live_feats - cached_feats).abs().max().item()) < 1e-6

    # Verify CIFAR-100 symmetric and superclass noise generators.
    clean = np.repeat(np.arange(100, dtype=np.int64), 20)
    sym_obs, sym_info = build_cifar100_noisy_labels(
        clean, noise_type="symmetric", flip_percent=40.0, noise_seed=11
    )
    assert sym_info["actual_noise_rate"] == pytest.approx(0.40)
    assert int(np.sum(sym_obs != clean)) == 800

    sup_obs, sup_info = build_cifar100_noisy_labels(
        clean, noise_type="superclass", flip_percent=30.0, noise_seed=12
    )
    assert sup_info["actual_noise_rate"] == pytest.approx(0.30)
    flipped_idx = np.flatnonzero(sup_obs != clean)
    assert all(
        CIFAR100_FINE_TO_COARSE[int(sup_obs[i])] == CIFAR100_FINE_TO_COARSE[int(clean[i])]
        for i in flipped_idx
    )

    # Verify untouched 100-class EBOMLCLitModule runs cleanly on cached 512-dim features.
    meta_net = LabelCorrectionNetwork(feature_dim=512, num_classes=100, hidden_dim=64)
    module = EBOMLCLitModule(
        net=net, meta_net=meta_net, num_classes=100, use_classifier_features=True
    )
    opt = module.configure_optimizers()
    clean_z = torch.rand(8, 512)
    clean_y = torch.arange(8) * 10
    noisy_z = torch.rand(8, 512)
    noisy_y = (torch.arange(8) * 10 + 1) % 100

    def upper() -> torch.Tensor:
        logits = module(clean_z)
        corr = module._correct(module._features(clean_z), clean_y)
        mix = module.rho * logits.softmax(dim=-1) + (1 - module.rho) * corr
        return torch.nn.functional.nll_loss(mix.clamp_min(1e-8).log(), clean_y)

    def lower() -> torch.Tensor:
        logits = module(noisy_z)
        corr = module._correct(module._features(noisy_z), noisy_y)
        return -(corr * logits.log_softmax(dim=-1)).sum(dim=-1).mean()

    opt.zero_grad()
    loss = opt.step(closure=upper, lower_closure=lower)
    assert torch.isfinite(loss)

