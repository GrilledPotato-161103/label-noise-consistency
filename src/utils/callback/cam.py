"""Log classifier-versus-corrector Grad-CAM for validation disagreement cases."""

import json
import random
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from lightning import Callback, LightningModule, Trainer
from lightning.pytorch.loggers import WandbLogger
from torch import Tensor, nn

from src.data.datamodule.frozen_features import FrozenFeatureCIFAR10DataModule
from src.models.components.frozen_resnet import FrozenResNet18Classifier
from src.models.components.label_correction import LabelCorrectionNetwork
from src.models.utils import (
    GradCAM,
    GradCAMResult,
    cam_bounding_boxes,
    overlay_heatmaps,
)

GROUPS = ("classifier_wrong_corrector_right", "classifier_right_corrector_wrong")


@dataclass(frozen=True)
class _Case:
    sample_index: int
    clean_label: int
    observed_label: int
    classifier_label: int
    corrected_label: int


class CorrectorAttributionModel(nn.Module):
    """Expose corrector logits with a live feature graph for attribution only.

    Training continues to use detached features. No parameter gradient buffers
    are written by GradCAM's autograd.grad call, and the encoder stays frozen.
    """

    observed_labels: Tensor

    def __init__(
        self,
        net: FrozenResNet18Classifier,
        corrector: LabelCorrectionNetwork,
        observed_labels: Tensor,
    ) -> None:
        super().__init__()
        self.net = net
        self.corrector = corrector
        self.register_buffer("observed_labels", observed_labels.detach().clone())

    def forward(self, images: Tensor) -> Tensor:
        """Differentiate corrected scores with the observed label held fixed."""
        return self.corrector.logits(
            self.net.extract_features(images), self.observed_labels, detach_features=False
        )


def render_comparison(
    path: Path,
    image: Tensor,
    before: GradCAMResult,
    after: GradCAMResult,
    case: _Case,
    names: list[str],
    threshold: float,
) -> None:
    """Save RGB, classifier CAM, and actual corrector CAM with relative ROI boxes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    pictures = [image[0].permute(1, 2, 0).cpu().numpy()]
    pictures.extend(
        overlay_heatmaps(image, result.heatmaps)[0].permute(1, 2, 0).cpu().numpy()
        for result in (before, after)
    )
    boxes = [None] + [
        cam_bounding_boxes(result.heatmaps, threshold)[0] for result in (before, after)
    ]
    titles = [
        f"RGB | true: {names[case.clean_label]}\nobserved: {names[case.observed_label]}",
        f"Before: classifier Grad-CAM\n{names[case.classifier_label]} ({before.logits.softmax(1).max():.1%})",
        f"After: corrector Grad-CAM\n{names[case.corrected_label]} ({after.logits.softmax(1).max():.1%})",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), layout="constrained")
    for axis, picture, box, title in zip(axes, pictures, boxes, titles, strict=True):
        axis.imshow(picture, interpolation="nearest")
        axis.set_title(title, fontsize=10)
        axis.set_xticks([])
        axis.set_yticks([])
        if box is not None:
            x0, y0, x1, y1 = box
            axis.add_patch(
                Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0, fill=False, edgecolor="lime")
            )
    fig.suptitle(
        f"Validation sample {case.sample_index} | independent relative CAM scales", fontsize=11
    )
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


class CAMVisualizerCallback(Callback):
    """Reservoir-sample both disagreement directions and log after every validation.

    Ground truth selects diagnostic groups only; observed artifact labels feed
    the corrector. Zero-match epochs log zero counts and no fabricated examples.
    Images and raw channel weights/maps are saved locally; W&B receives images
    and counts. Sanity validation and nonzero ranks do not emit media.
    """

    def __init__(
        self,
        output_dir: str,
        samples_per_group: int = 2,
        target_layer: str = "backbone.layer4.1",
        threshold: float = 0.6,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if samples_per_group < 1 or not 0 < threshold <= 1:
            raise ValueError("Positive sample count and threshold in (0,1] required.")
        self.output_dir = Path(output_dir)
        self.samples_per_group = samples_per_group
        self.target_layer = target_layer
        self.threshold = threshold
        self.seed = seed
        self.seen: dict[str, int] = {}
        self.samples: dict[str, list[_Case]] = {}
        self.rng = random.Random(seed)

    def on_validation_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Reset deterministic reservoirs for this validation epoch."""
        self.seen = dict.fromkeys(GROUPS, 0)
        self.samples = {group: [] for group in GROUPS}
        self.rng = random.Random(self.seed + trainer.current_epoch)

    def on_validation_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Sample uniformly over all matching validation examples, retaining only IDs."""
        if trainer.sanity_checking or not trainer.is_global_zero:
            return
        if not isinstance(outputs, Mapping) or "sample_index" not in outputs:
            raise ValueError(
                "CAM validation requires observed labels and native indices in outputs."
            )
        values = {key: value.detach().cpu().tolist() for key, value in outputs.items()}
        for position, index in enumerate(values["sample_index"]):
            case = _Case(
                index,
                values["clean_labels"][position],
                values["observed_labels"][position],
                values["classifier_labels"][position],
                values["corrected_labels"][position],
            )
            main_right = case.classifier_label == case.clean_label
            correction_right = case.corrected_label == case.clean_label
            if main_right == correction_right:
                continue
            group = GROUPS[0] if correction_right else GROUPS[1]
            self.seen[group] += 1
            reservoir = self.samples[group]
            if len(reservoir) < self.samples_per_group:
                reservoir.append(case)
            else:
                replacement = self.rng.randrange(self.seen[group])
                if replacement < self.samples_per_group:
                    reservoir[replacement] = case

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Recompute pre/post decision graphs without unfreezing or updating parameters."""
        if trainer.sanity_checking or not trainer.is_global_zero:
            return
        dm = cast(FrozenFeatureCIFAR10DataModule, cast(Any, trainer).datamodule)
        net = cast(FrozenResNet18Classifier, pl_module.net)
        corrector = cast(LabelCorrectionNetwork, pl_module.meta_net)
        names = cast(list[str], dm.metadata["class_names"])
        directory = self.output_dir / f"epoch_{trainer.current_epoch + 1:04d}"
        directory.mkdir(parents=True, exist_ok=True)
        records: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        loggers = [logger for logger in trainer.loggers if isinstance(logger, WandbLogger)]
        for group in GROUPS:
            paths, captions = [], []
            group_skipped = 0
            for case in self.samples[group]:
                images = dm.cam_images(torch.tensor([case.sample_index])).to(pl_module.device)
                if dm.train_features is None:
                    raise RuntimeError(
                        "CAM diagnostics require the prepared frozen feature cache."
                    )
                with torch.no_grad():
                    cached_features = dm.train_features[
                        case.sample_index : case.sample_index + 1
                    ].to(pl_module.device)
                    live_features = net.extract_features(images)
                    torch.testing.assert_close(
                        live_features, cached_features, rtol=1e-4, atol=1e-4
                    )
                before = GradCAM(net, self.target_layer).explain(images)
                # Construct outside Lightning's inference context so the observed
                # label buffer is a normal tensor usable by differentiable embedding.
                with torch.inference_mode(False):
                    observed = torch.tensor([case.observed_label], device=pl_module.device)
                    wrapper = CorrectorAttributionModel(net, corrector, observed)
                after = GradCAM(wrapper, "net." + self.target_layer).explain(images)
                live_case = replace(
                    case,
                    classifier_label=int(before.target_classes[0]),
                    corrected_label=int(after.target_classes[0]),
                )
                main_right = live_case.classifier_label == case.clean_label
                corrector_right = live_case.corrected_label == case.clean_label
                live_group = (
                    None
                    if main_right == corrector_right
                    else GROUPS[0]
                    if corrector_right
                    else GROUPS[1]
                )
                if live_group != group:
                    # Finite precision can change an argmax at a class tie even
                    # when the features match. Never mislabel a CAM's outcome or
                    # abort head training over an ambiguous visualization case.
                    skipped.append(
                        {
                            "cached_group": group,
                            **asdict(case),
                            "live_classifier_label": live_case.classifier_label,
                            "live_corrected_label": live_case.corrected_label,
                        }
                    )
                    group_skipped += 1
                    continue
                case = live_case
                rgb = (images * net.input_std + net.input_mean).clamp(0, 1).cpu()
                path = directory / f"{group}_sample_{case.sample_index:05d}.png"
                render_comparison(path, rgb, before, after, case, names, self.threshold)
                np.savez_compressed(
                    path.with_suffix(".npz"),
                    classifier_heatmap=before.heatmaps.cpu().numpy(),
                    corrector_heatmap=after.heatmaps.cpu().numpy(),
                    classifier_native_cam=before.native_heatmaps.cpu().numpy(),
                    corrector_native_cam=after.native_heatmaps.cpu().numpy(),
                    classifier_channel_weights=cast(Tensor, before.channel_weights).cpu().numpy(),
                    corrector_channel_weights=cast(Tensor, after.channel_weights).cpu().numpy(),
                    classifier_logits=before.logits.cpu().numpy(),
                    corrector_logits=after.logits.cpu().numpy(),
                )
                paths.append(str(path))
                captions.append(f"epoch={trainer.current_epoch + 1} | {group} | {asdict(case)}")
                records.append({"group": group, **asdict(case), "image": path.name})
            for logger in loggers:
                logger.log_metrics(
                    {
                        f"cam/{group}/matches": self.seen[group],
                        f"cam/{group}/logged": len(paths),
                        f"cam/{group}/skipped_ambiguous": group_skipped,
                    },
                    step=trainer.global_step,
                )
                if paths:
                    logger.log_image(
                        key=f"cam/{group}",
                        images=paths,
                        caption=captions,
                        step=trainer.global_step,
                    )
        report = {
            "epoch": trainer.current_epoch + 1,
            "target_layer": self.target_layer,
            "threshold": self.threshold,
            "matches": self.seen,
            "samples": records,
            "skipped_ambiguous": skipped,
            "post_cam": "corrector class logit gradient through the same frozen backbone; observed label fixed",
            "channel_weights": "saved in NPZ; per-channel spatial mean of target-logit activation gradients",
        }
        (directory / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(
            f"VALIDATION CAM epoch={trainer.current_epoch + 1} matches={self.seen} logged={len(records)}",
            flush=True,
        )
