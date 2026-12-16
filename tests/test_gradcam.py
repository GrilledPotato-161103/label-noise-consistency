"""Analytical class localization, safe hook lifetimes, and plugin integration."""

from typing import Any

import pytest
import torch
from torch import Tensor, nn

from src.models.utils import (
    Breakpoint,
    BreakpointController,
    BreakpointOutput,
    DagBreakpoint,
    DagBreakpointController,
    FxDepthVisualizer,
    GradCAM,
    cam_bounding_boxes,
    overlay_heatmaps,
)


@pytest.fixture(autouse=True)
def registry_cleanup() -> Any:
    yield
    Breakpoint.list_of_breakpoints.clear()
    DagBreakpoint.list_of_breakpoints.clear()


def classifier() -> nn.Sequential:
    """Class 0 scores positive input, class 1 scores negative input."""
    model = nn.Sequential(
        nn.Conv2d(1, 2, 1, bias=False),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(2, 2, bias=False),
    )
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor([1.0, -1.0]).view(2, 1, 1, 1))
        model[4].weight.copy_(torch.eye(2))
    return model


def pattern() -> Tensor:
    image = torch.zeros(2, 1, 6, 8)
    image[:, :, 1:4, 1:3] = 2
    image[:, :, 2:5, 5:7] = -1
    return image


def test_analytical_gradcam_localizes_chosen_class() -> None:
    model = classifier()
    image = pattern()
    explainer = GradCAM(model, "1")
    result = explainer.explain(image, torch.tensor([0, 1]))
    expected = torch.stack([(image[0] > 0), (image[1] < 0)]).float()
    torch.testing.assert_close(result.heatmaps, expected)
    assert result.layer_name == "1" and result.native_heatmaps.shape == (2, 1, 6, 8)
    assert not result.heatmaps.requires_grad and not result.logits.requires_grad
    assert cam_bounding_boxes(result.heatmaps) == [(1, 1, 3, 4), (5, 2, 7, 5)]
    assert isinstance(explainer, nn.Module)
    # Auto target selects the last convolution, and auto class picks argmax.
    automatic = GradCAM(model).explain(image)
    assert automatic.layer_name == "0"
    torch.testing.assert_close(automatic.logits, result.logits)
    torch.testing.assert_close(automatic.target_classes, result.logits.argmax(1))
    torch.testing.assert_close(GradCAM(model, model[1])(image, 0), (image > 0).float())


def test_frozen_and_inference_mode_preserve_gradients_and_state() -> None:
    model = classifier().train()
    model[1].eval()  # Preserve mixed module flags, not only the root flag.
    flags = [module.training for module in model.modules()]
    model.requires_grad_(False)
    gradients = []
    for param in model.parameters():
        param.grad = torch.ones_like(param)
        gradients.append(param.grad.clone())
    before = {key: value.clone() for key, value in model.state_dict().items()}
    registry_size = len(Breakpoint.list_of_breakpoints)
    with torch.inference_mode():
        image = pattern()
        result = GradCAM(model)(image, 1)
    assert torch.isfinite(result).all() and not result.requires_grad
    assert [module.training for module in model.modules()] == flags
    for param, gradient in zip(model.parameters(), gradients):
        assert not param.requires_grad
        torch.testing.assert_close(param.grad, gradient, rtol=0, atol=0)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    assert len(Breakpoint.list_of_breakpoints) == registry_size
    assert all(not module._forward_hooks for module in model.modules())
    with torch.no_grad():
        torch.testing.assert_close(GradCAM(model)(pattern(), 0), (pattern() > 0).float())


def test_repeated_calls_cleanup_and_zero_maps() -> None:
    model = classifier()
    explainer = GradCAM(model)
    for _ in range(5):
        result = explainer(pattern(), 0)
        assert result.shape == (2, 1, 6, 8)
    assert not Breakpoint.list_of_breakpoints
    with torch.no_grad():
        model[4].weight.zero_()
    result = explainer(pattern(), 0)
    assert not result.any()
    assert cam_bounding_boxes(result) == [None, None]


@pytest.mark.parametrize(
    "target", [torch.tensor([1.0, 0.0]), torch.tensor([0]), torch.tensor([-1, 0]), 3, True]
)
def test_bad_targets_leave_no_hooks(target: Any) -> None:
    model = classifier()
    with pytest.raises(ValueError):
        GradCAM(model)(pattern(), target)
    assert not Breakpoint.list_of_breakpoints
    assert all(not module._forward_hooks for module in model.modules())


@pytest.mark.parametrize(
    "image",
    [
        torch.zeros(1, 2, 3),
        torch.zeros(0, 1, 3, 3),
        torch.zeros(1, 1, 3, 3, dtype=torch.long),
        torch.full((1, 1, 3, 3), float("nan")),
    ],
)
def test_bad_inputs(image: Tensor) -> None:
    with pytest.raises(ValueError):
        GradCAM(classifier())(image)


def test_invalid_layers_and_non_spatial_capture() -> None:
    model = classifier()
    for target in ("absent", nn.Conv2d(1, 1, 1)):
        with pytest.raises(ValueError):
            GradCAM(model, target)
    with pytest.raises(TypeError):
        GradCAM(model, 9)
    with pytest.raises(TypeError):
        GradCAM(model, target_call_index=True)
    with pytest.raises(ValueError, match="No Conv2d"):
        GradCAM(nn.Linear(2, 2))
    with pytest.raises(ValueError, match="shape"):
        GradCAM(model, "4")(pattern())


class Repeated(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 1, 1)

    def forward(self, image: Tensor) -> Tensor:
        first = self.conv(image)
        second = self.conv(image * 2)
        return torch.stack([first.mean((1, 2, 3)), second.mean((1, 2, 3))], 1)


def test_reused_target_requires_explicit_invocation() -> None:
    model = Repeated()
    with pytest.raises(ValueError, match="multiple times"):
        GradCAM(model)(pattern(), 0)
    assert GradCAM(model, target_call_index=0)(pattern(), 0).shape == (2, 1, 6, 8)
    with pytest.raises(ValueError, match="invocation range"):
        GradCAM(model, target_call_index=5)(pattern(), 0)
    # Both branches enter the stacked logits, but the unselected branch has zero
    # gradient. A zero map is the correct result, not an unused-module error.
    assert not GradCAM(model, target_call_index=1)(pattern(), 0).any()


def test_missing_detached_and_invalid_outputs() -> None:
    class Branch(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(1, 1, 1)
            self.unused = nn.Conv2d(1, 1, 1)
            self.detach = False
            self.mapping = False
            self.ignore = False

        def forward(self, x: Tensor) -> Any:
            feature = self.conv(x)
            if self.ignore:
                feature = x
            if self.detach:
                feature = feature.detach()
            scores = torch.stack([feature.mean((1, 2, 3)), feature.mean((1, 2, 3))], 1)
            return {"logits": scores} if self.mapping else scores

    model = Branch()
    with pytest.raises(ValueError, match="not executed"):
        GradCAM(model, "unused")(pattern())
    model.ignore = True
    with pytest.raises(ValueError, match="do not depend"):
        GradCAM(model, "conv")(pattern())
    model.ignore = False
    model.detach = True
    with pytest.raises(ValueError, match="no differentiable path"):
        GradCAM(model, "conv")(pattern())
    model.mapping = True
    with pytest.raises(ValueError, match="logits"):
        GradCAM(model, "conv")(pattern())


def test_overlay_and_roi_validation() -> None:
    images = torch.rand(2, 3, 6, 8)
    maps = (pattern() > 0).float()
    before = images.clone()
    overlay = overlay_heatmaps(images, maps)
    assert overlay.shape == images.shape and (overlay >= 0).all() and (overlay <= 1).all()
    torch.testing.assert_close(images, before)
    torch.testing.assert_close(overlay_heatmaps(images, torch.zeros_like(maps)), images)
    torch.testing.assert_close(overlay_heatmaps(images, maps, alpha=0), images)
    for threshold in (0, 2, float("nan")):
        with pytest.raises(ValueError):
            cam_bounding_boxes(maps, threshold)
    for invalid in (maps * 2, maps[:, 0], maps.long()):
        with pytest.raises(ValueError):
            overlay_heatmaps(images, invalid)
    with pytest.raises(ValueError):
        overlay_heatmaps(images - 2, maps)
    with pytest.raises(ValueError):
        overlay_heatmaps(images, maps, alpha=2)


def test_nonfinite_attribution_is_rejected_and_hooks_removed() -> None:
    class UndefinedGradient(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(1, 1, 1, bias=False)
            nn.init.zeros_(self.conv.weight)

        def forward(self, image: Tensor) -> Tensor:
            return self.conv(image).mean((2, 3)).sqrt()

    model = UndefinedGradient()
    with pytest.raises(ValueError, match="nonfinite activation gradients"):
        GradCAM(model)(pattern(), 0)
    assert not model.conv._forward_hooks
    extreme = nn.Sequential(
        nn.Conv2d(1, 1, 1, bias=False),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(1, 1, bias=False),
    ).double()
    with torch.no_grad():
        extreme[0].weight.fill_(1e30)
        extreme[3].weight.fill_(1e20)
    with pytest.raises(ValueError, match="nonfinite weighted activations"):
        GradCAM(extreme)(torch.ones(1, 1, 4, 4, dtype=torch.float64), 0)
    assert not extreme[0]._forward_hooks and not Breakpoint.list_of_breakpoints


def test_user_basic_hooks_metadata_and_kwargs() -> None:
    model = nn.Sequential(nn.Identity())
    first, second = Breakpoint("first"), Breakpoint("second")
    first.kwargs["test"] = 1
    assert second.kwargs == {}
    controller = BreakpointController()

    def add_one(context: Any) -> BreakpointOutput:
        return BreakpointOutput("add_one", output=context.output + 1, valid=True)

    bp = Breakpoint(
        "prediction", callback=add_one, mutate=True, valid=True, kwargs={"color": "red"}
    )
    controller.add_breakpoint(model, "0", bp)
    assert model(torch.tensor(2)).item() == 3
    assert controller.list_breakpoints()[0]["kwargs"] == {"color": "red"}
    assert controller.gather()[0][1][1] is True
    state = controller.state_dict()
    controller.clear()
    restored, details = BreakpointController.load_from_state_dict(model, state)
    assert len(details["loaded"]) == 1
    assert restored.list_breakpoints()[0]["kwargs"] == {"color": "red"}
    assert restored.list_breakpoints()[0]["valid"]
    assert model(torch.tensor(2)).item() == 3
    restored.clear()
    assert model(torch.tensor(2)).item() == 2


def test_user_dag_dataflow_and_fx_viewer() -> None:
    model = nn.Sequential(nn.Identity(), nn.Identity())
    source = DagBreakpoint("source")

    def merge(context: Any) -> BreakpointOutput:
        return BreakpointOutput("merge", output=sum(context.collected.values()), valid=True)

    sink = DagBreakpoint("sink", callback=merge, mutate=True, data_sources=[source.name, "input"])
    controller = DagBreakpointController()
    controller.add_breakpoint_by_name(model, "0", source)
    controller.add_breakpoint_by_module(model, model[1], sink)
    controller.wire()
    assert model(torch.tensor(3)).item() == 6
    with controller.phase("visualize"):
        assert controller.state["_phase"] == "visualize"
    assert controller.state["_phase"] == "default"
    controller.clear()
    assert model(torch.tensor(3)).item() == 3
    visualizer = FxDepthVisualizer(classifier())
    graph = visualizer.trace(pattern())
    assert "Conv2d" in visualizer.to_text_tree(graph)
