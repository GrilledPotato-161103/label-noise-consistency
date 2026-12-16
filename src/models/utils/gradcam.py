"""Class-specific Grad-CAM implemented with the user's breakpoint-hook controller.

Reference: Selvaraju et al., ICCV 2017, https://arxiv.org/abs/1610.02391.
"""

from dataclasses import dataclass
from typing import Any, cast
from uuid import uuid4

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .hook import Breakpoint, BreakpointController
from .var import BreakpointContext, BreakpointOutput


@dataclass(frozen=True)
class GradCAMResult:
    """Detached evaluation outputs; heatmaps are relative attribution, not probabilities."""

    heatmaps: Tensor
    logits: Tensor
    target_classes: Tensor
    native_heatmaps: Tensor
    layer_name: str
    channel_weights: Tensor | None = None


class _CaptureActivation(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.outputs: list[Tensor] = []

    def forward(self, context: BreakpointContext) -> BreakpointOutput:
        output = context.output
        if not isinstance(output, Tensor) or output.ndim != 4:
            raise ValueError("The Grad-CAM target must produce a Tensor with shape (N,C,H,W).")
        self.outputs.append(output)
        return BreakpointOutput(fn_name="gradcam_capture", output=output, valid=True)


class GradCAM(nn.Module):
    """Return Grad-CAM maps from a classifier using scoped, non-mutating plugin hooks.

    Args:
        model: Image classifier returning differentiable logits (N, classes).
        target_layer: A named spatial layer or a module within model. None selects
            the final Conv2d. Select a post-activation layer explicitly if desired.
        target_call_index: For shared modules called multiple times, choose the
            invocation to explain. None rejects ambiguous repeated invocations.

    forward returns detached maps (N,1,input_H,input_W). explain additionally
    returns logits, targets and native-resolution positive CAMs. Evaluation mode
    is temporary and every module's prior training flag is restored. Parameter
    gradients and requires_grad flags are untouched. Standard batched use assumes
    samples do not interact in the model's evaluation-mode forward pass.
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer: str | nn.Module | None = None,
        target_call_index: int | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        named = dict(model.named_modules())
        if target_layer is None:
            choices = [name for name, module in named.items() if isinstance(module, nn.Conv2d)]
            if not choices:
                raise ValueError("No Conv2d found; supply a named spatial target layer.")
            name = choices[-1]
        elif isinstance(target_layer, str):
            if target_layer not in named:
                raise ValueError(f"Target layer {target_layer!r} is not part of the model.")
            name = target_layer
        elif isinstance(target_layer, nn.Module):
            choices = [name for name, module in named.items() if module is target_layer]
            if not choices:
                raise ValueError("Target module is not part of the model.")
            name = choices[0]
        else:
            raise TypeError("target_layer must be a module name, nn.Module, or None.")
        if target_call_index is not None and (
            isinstance(target_call_index, bool) or not isinstance(target_call_index, int)
        ):
            raise TypeError("target_call_index must be an integer or None.")
        self.layer_name = name  # Do not register the same model layer a second time.
        self.target_call_index = target_call_index

    def forward(self, inputs: Tensor, target_classes: int | Tensor | None = None) -> Tensor:
        """Compute a normalized map for each image's chosen (or predicted) class."""
        return self.explain(inputs, target_classes).heatmaps

    def explain(self, inputs: Tensor, target_classes: int | Tensor | None = None) -> GradCAMResult:
        """Run a fresh differentiable forward even inside no_grad/inference_mode."""
        if (
            inputs.ndim != 4
            or min(inputs.shape) < 1
            or not inputs.is_floating_point()
            or not torch.isfinite(inputs).all()
        ):
            raise ValueError("inputs must be a nonempty finite floating-point (N,C,H,W) tensor.")
        modes = [(module, module.training) for module in self.model.modules()]
        capture = _CaptureActivation()
        controller = cast(Any, BreakpointController)()
        registration = "gradcam_" + uuid4().hex
        breakpoint = cast(Any, Breakpoint)(registration, callback=capture, mutate=False)
        try:
            controller.add_breakpoint(self.model, self.layer_name, breakpoint, position="after")
            self.model.eval()
            with torch.inference_mode(False), torch.enable_grad():
                # A normal leaf clone supports frozen parameters and inference tensors
                # without changing the caller's inputs or their gradient flags.
                images = inputs.detach().clone().requires_grad_(True)
                logits = self.model(images)
                if (
                    not isinstance(logits, Tensor)
                    or logits.ndim != 2
                    or logits.shape[0] != len(images)
                    or logits.shape[1] < 1
                    or not logits.is_floating_point()
                    or not torch.isfinite(logits).all()
                ):
                    raise ValueError(
                        "model must return finite floating-point logits (N, classes)."
                    )
                if target_classes is None:
                    targets = logits.detach().argmax(1)
                elif isinstance(target_classes, int) and not isinstance(target_classes, bool):
                    targets = torch.full(
                        (len(images),), target_classes, dtype=torch.long, device=logits.device
                    )
                elif (
                    isinstance(target_classes, Tensor)
                    and target_classes.shape == (len(images),)
                    and target_classes.dtype
                    in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
                ):
                    targets = target_classes.to(device=logits.device, dtype=torch.long)
                else:
                    raise ValueError(
                        "target_classes must be an integer, integer Tensor (N,), or None."
                    )
                if bool(((targets < 0) | (targets >= logits.shape[1])).any()):
                    raise ValueError("Target class is outside the model's output range.")
                if not capture.outputs:
                    raise ValueError("The target layer was not executed by this forward pass.")
                if self.target_call_index is None and len(capture.outputs) != 1:
                    raise ValueError(
                        "Target layer was called multiple times; set target_call_index explicitly."
                    )
                index = 0 if self.target_call_index is None else self.target_call_index
                if not -len(capture.outputs) <= index < len(capture.outputs):
                    raise ValueError("target_call_index is outside the captured invocation range.")
                activation = capture.outputs[index]
                if not activation.requires_grad:
                    raise ValueError(
                        "The target activation has no differentiable path; remove internal detach/no_grad."
                    )
                score = logits.gather(1, targets[:, None]).sum()
                if not score.requires_grad:
                    raise ValueError(
                        "Selected class scores have no differentiable path; remove internal detach/no_grad."
                    )
                gradient = torch.autograd.grad(score, activation, allow_unused=True)[0]
                if gradient is None:
                    raise ValueError(
                        "Selected class scores do not depend on the target activation."
                    )
                if not torch.isfinite(gradient).all():
                    raise ValueError("Grad-CAM encountered nonfinite activation gradients.")
                weights = gradient.float().mean(dim=(2, 3), keepdim=True)
                native = F.relu((weights * activation.float()).sum(1, keepdim=True))
                if not torch.isfinite(native).all():
                    raise ValueError("Grad-CAM encountered nonfinite weighted activations.")
                expanded = F.interpolate(
                    native, size=inputs.shape[-2:], mode="bilinear", align_corners=False
                )
                minimum = expanded.amin(dim=(2, 3), keepdim=True)
                span = expanded.amax(dim=(2, 3), keepdim=True) - minimum
                heatmap = (expanded - minimum) / span.clamp_min(torch.finfo(expanded.dtype).tiny)
                return GradCAMResult(
                    heatmap.detach(),
                    logits.detach(),
                    targets.detach(),
                    native.detach(),
                    self.layer_name,
                    weights.detach(),
                )
        finally:
            controller.clear()
            capture.outputs.clear()
            breakpoint.trace = None
            Breakpoint.list_of_breakpoints.pop(registration, None)
            for module, training in modes:
                module.training = training
