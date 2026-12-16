"""Manual Lightning optimization for EBOMLC with clean training anchors."""

from collections.abc import Callable, Mapping, Sequence
from typing import Literal, cast

import torch
import torch.nn.functional as F
from lightning import LightningModule
from lightning.pytorch.core.optimizer import LightningOptimizer
from torch import Tensor, nn
from torch.func import functional_call
from torchmetrics.classification import MulticlassAccuracy

from src.optim.ebomlc import EBOMLC


class EBOMLCLitModule(LightningModule):
    """Learn a classifier and label corrector using the paper's first-order updates.

    Training batches contain ``clean=(inputs, labels)`` and
    ``noisy=(inputs, observed_labels[, diagnostic_clean_labels])``. The optional
    third noisy-batch entry is returned for logging only and never enters a loss.

    Args:
        net: Classifier mapping inputs to class logits.
        meta_net: Corrector mapping detached features and labels to class probabilities.
        num_classes: Number of classification labels.
        optimizer: Optional EBOMLC factory, e.g. a Hydra partial.
        feature_extractor: Frozen feature network. None uses flattened raw inputs,
            which is suitable for smoke tests rather than the paper's benchmark recipe.
        use_classifier_features: Share net.extract_features instead of raw pixels.
            Frozen ResNet runs use this option for both cached and image inputs.
        rho: Main prediction weight in the clean mixture, in [0, 1].
        upper_loss_mode: "probabilities" computes NLL of mixed probabilities
            (paper Eq. 9); "reference_logits" reproduces the repository's mixed
            logits/probabilities upper loss, while retaining the paper's update rule.
    """

    def __init__(
        self,
        net: nn.Module,
        meta_net: nn.Module,
        num_classes: int = 10,
        optimizer: Callable[..., EBOMLC] | None = None,
        feature_extractor: nn.Module | None = None,
        use_classifier_features: bool = False,
        rho: float = 0.2,
        upper_loss_mode: Literal["probabilities", "reference_logits"] = "probabilities",
    ) -> None:
        """Register networks, a frozen feature extractor, and evaluation metrics."""
        super().__init__()
        if num_classes < 2 or not 0 <= rho <= 1:
            raise ValueError("num_classes must be at least two and rho must be in [0, 1].")
        if upper_loss_mode not in ("probabilities", "reference_logits"):
            raise ValueError("Unknown upper_loss_mode.")
        self.save_hyperparameters(
            ignore=["net", "meta_net", "optimizer", "feature_extractor"], logger=False
        )
        self.net = net
        self.meta_net = meta_net
        self.feature_extractor = feature_extractor
        self.use_classifier_features = use_classifier_features
        if use_classifier_features and (
            feature_extractor is not None or not callable(getattr(net, "extract_features", None))
        ):
            raise ValueError(
                "Shared classifier features require net.extract_features and no separate extractor."
            )
        if feature_extractor is not None:
            feature_extractor.requires_grad_(False)
            feature_extractor.eval()
        self.optimizer_factory = optimizer
        self.rho = rho
        self.num_classes = num_classes
        self.upper_loss_mode = upper_loss_mode
        self.automatic_optimization = False
        self.val_acc = MulticlassAccuracy(num_classes=num_classes, average="micro")
        self.test_acc = MulticlassAccuracy(num_classes=num_classes, average="micro")

    def on_fit_start(self) -> None:
        """Reject precision and execution modes requiring additional optimizer integration."""
        if self.trainer.world_size != 1:
            raise NotImplementedError("EBOMLC currently supports single-device training.")
        if self.trainer.precision not in ("32-true", "64-true"):
            raise NotImplementedError("EBOMLC requires full precision; AMP is not supported.")
        if self.trainer.accumulate_grad_batches != 1:
            raise NotImplementedError("EBOMLC requires accumulate_grad_batches=1.")

    def forward(self, inputs: Tensor) -> Tensor:
        """Return main-model logits for inference."""
        return cast(Tensor, self.net(inputs))

    def _features(self, inputs: Tensor) -> Tensor:
        """Compute detached, frozen correction features."""
        if self.use_classifier_features:
            with torch.no_grad():
                extract = cast(Callable[[Tensor], Tensor], self.net.extract_features)
                return extract(inputs).detach()
        if self.feature_extractor is None:
            return inputs.flatten(start_dim=1).detach()
        self.feature_extractor.eval()
        with torch.no_grad():
            return cast(Tensor, self.feature_extractor(inputs)).flatten(start_dim=1).detach()

    @staticmethod
    def _call(
        module: nn.Module, args: tuple[Tensor, ...], isolate_buffers: bool = False
    ) -> Tensor:
        """Evaluate a module, isolating stateful buffers for the temporary lookahead."""
        if isolate_buffers:
            buffers = {name: buffer.clone() for name, buffer in module.named_buffers()}
            return cast(
                Tensor, functional_call(module, (dict(module.named_parameters()), buffers), args)
            )
        return cast(Tensor, module(*args))

    def _correct(self, features: Tensor, labels: Tensor, isolate_buffers: bool = False) -> Tensor:
        """Evaluate and validate categorical label corrections."""
        probabilities = self._call(self.meta_net, (features, labels), isolate_buffers)
        if probabilities.shape != (len(labels), self.num_classes):
            raise ValueError("meta_net must return [batch, num_classes] probabilities.")
        if not bool(torch.isfinite(probabilities).all()) or bool((probabilities < 0).any()):
            raise ValueError("meta_net must return finite nonnegative probabilities.")
        if not torch.allclose(
            probabilities.sum(dim=1), torch.ones_like(labels, dtype=probabilities.dtype), atol=1e-5
        ):
            raise ValueError("meta_net probabilities must sum to one per sample.")
        return probabilities

    def training_step(
        self, batch: Mapping[str, Sequence[Tensor]], batch_idx: int
    ) -> dict[str, Tensor]:
        """Optimize on noisy labels and clean anchors; expose oracle labels only to diagnostics."""
        # Extract clean anchor batch and noisy batch (ignoring optional 3rd oracle entry).
        clean_inputs, clean_labels = batch["clean"]
        noisy_inputs, observed_labels = batch["noisy"][:2]
        # Detached features ensure corrector gradients never update the feature backbone.
        clean_features = self._features(clean_inputs)
        noisy_features = self._features(noisy_inputs)
        corrections: dict[str, Tensor] = {}
        lower_calls = 0

        def upper_closure() -> Tensor:
            """Upper-level clean-anchor mixture loss F(w, a) (Eq. 9)."""
            logits = self(clean_inputs)
            corrected = self._correct(clean_features, clean_labels)
            if self.upper_loss_mode == "reference_logits":
                return F.cross_entropy(
                    self.rho * logits + (1 - self.rho) * corrected, clean_labels
                )
            mixture = self.rho * logits.softmax(dim=-1) + (1 - self.rho) * corrected
            return F.nll_loss(
                mixture.clamp_min(torch.finfo(mixture.dtype).tiny).log(), clean_labels
            )

        def lower_closure() -> Tensor:
            """Lower-level noisy-sample soft cross-entropy G(w, a), called twice per step."""
            nonlocal lower_calls
            # Isolate stateful module buffers (e.g. BatchNorm) on the lookahead second pass.
            isolate = lower_calls > 0
            logits = self._call(self.net, (noisy_inputs,), isolate)
            corrected = self._correct(noisy_features, observed_labels, isolate)
            if lower_calls == 0:
                # Record pre-update corrector predictions for epoch-level diagnostics.
                corrections["probabilities"] = corrected.detach()
            lower_calls += 1
            return -(corrected * logits.log_softmax(dim=-1)).sum(dim=-1).mean()

        optimizer = cast(LightningOptimizer, self.optimizers())
        optimizer.zero_grad()
        optimizer.step(closure=upper_closure, lower_closure=lower_closure)
        raw_optimizer = cast(EBOMLC, optimizer.optimizer)
        for name, value in raw_optimizer.last_step.items():
            self.log(
                f"train/{name}",
                value,
                on_step=True,
                on_epoch=True,
                batch_size=len(observed_labels),
            )
        outputs = {
            "loss": raw_optimizer.last_step["upper_loss"],
            "noisy_labels": observed_labels.detach(),
            "corrected_labels": corrections["probabilities"].argmax(dim=-1),
            "corrected_probabilities": corrections["probabilities"],
        }
        if len(batch["noisy"]) == 3:
            outputs["clean_labels"] = batch["noisy"][2].detach()
        return outputs

    def validation_step(self, batch: Sequence[Tensor], batch_idx: int) -> dict[str, Tensor] | None:
        """Evaluate the main model against held-out clean validation targets."""
        inputs, labels = batch[:2]
        logits = self(inputs)
        self.val_acc(logits.argmax(dim=-1), labels)
        self.log("val/acc", self.val_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/loss", F.cross_entropy(logits, labels), batch_size=len(labels))
        if len(batch) >= 4:
            # Observed labels are supplied independently from the clean targets.
            # The targets only evaluate/select diagnostic examples.
            corrected = self._correct(self._features(inputs), batch[2])
            return {
                "classifier_labels": logits.detach().argmax(1),
                "corrected_labels": corrected.detach().argmax(1),
                "clean_labels": labels.detach(),
                "observed_labels": batch[2].detach(),
                "sample_index": batch[3].detach(),
            }
        return None

    def test_step(self, batch: Sequence[Tensor], batch_idx: int) -> None:
        """Evaluate main-model classification on the untouched test split."""
        inputs, labels = batch
        logits = self(inputs)
        self.test_acc(logits.argmax(dim=-1), labels)
        self.log("test/acc", self.test_acc, on_step=False, on_epoch=True)
        self.log("test/loss", F.cross_entropy(logits, labels), batch_size=len(labels))

    def predict_step(
        self, batch: Sequence[Tensor], batch_idx: int, dataloader_idx: int = 0
    ) -> Tensor:
        """Return main-model probabilities for supplied examples."""
        return cast(Tensor, self(batch[0]).softmax(dim=-1))

    def configure_optimizers(self) -> EBOMLC:
        """Construct one native optimizer owning both trainable model groups."""
        factory = self.optimizer_factory or EBOMLC
        return factory(params=self.net.parameters(), meta_params=self.meta_net.parameters())
