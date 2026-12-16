# Adapted from GrilledPotato-161103/vhsc_multimodal_vhsc; see UPSTREAM.json.
"""
This file contains only variable and dataclass 
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Callable, Iterable, Tuple, Union, Literal, List
import torch
from torch import nn


def _indent(text: str, spaces: int = 2) -> str:
    prefix = " " * spaces
    return "\n".join(prefix + line if line else line for line in text.splitlines())

def _format_tensor(x: torch.Tensor) -> str:
    return (
        f"Tensor(shape={tuple(x.shape)}, "
        f"dtype={x.dtype}, "
        f"device={x.device}, "
        f"requires_grad={x.requires_grad})"
    )


def _format_value(value: Any, indent: int = 0) -> str:
    space = " " * indent

    if value is None:
        return "None"

    if isinstance(value, torch.Tensor):
        return _format_tensor(value)

    if isinstance(value, nn.Module):
        # Use builtin print representation of nn.Module
        return f"\n{_indent(str(value), indent + 2)}"

    if isinstance(value, dict):
        if not value:
            return "{}"
        lines = []
        for k, v in value.items():
            formatted_v = _format_value(v, indent + 2)
            if "\n" in formatted_v:
                lines.append(f"{space}{k}:")
                lines.append(_indent(formatted_v.strip("\n"), 2))
            else:
                lines.append(f"{space}{k}: {formatted_v}")
        return "\n".join(lines)

    if isinstance(value, list):
        if not value:
            return "[]"
        lines = []
        for item in value:
            formatted_item = _format_value(item, indent + 2)
            if "\n" in formatted_item:
                lines.append(f"{space}-")
                lines.append(_indent(formatted_item.strip("\n"), 2))
            else:
                lines.append(f"{space}- {formatted_item}")
        return "\n".join(lines)

    if isinstance(value, tuple):
        if not value:
            return "()"
        lines = []
        for i, item in enumerate(value):
            formatted_item = _format_value(item, indent + 2)
            if "\n" in formatted_item:
                lines.append(f"{space}[{i}]:")
                lines.append(_indent(formatted_item.strip("\n"), 2))
            else:
                lines.append(f"{space}[{i}]: {formatted_item}")
        return "\n".join(lines)

    return repr(value)


def _format_dataclass(obj: Any, title: str, fields: Dict[str, Any]) -> str:
    lines = [f"{title}("]
    for key, value in fields.items():
        formatted = _format_value(value, indent=2)
        if "\n" in formatted:
            lines.append(f"  {key}=")
            lines.append(_indent(formatted.strip("\n"), 4))
        else:
            lines.append(f"  {key}={formatted}")
    lines.append(")")
    return "\n".join(lines)


# To store Breakpoint runtime context
@dataclass
class BreakpointConfig:
    target: str
    pos: str
    breakpoint: Any


@dataclass
class BreakpointContext:
    name: str
    layer: str
    position: str   # "before" or "after"
    module: nn.Module
    inputs: tuple
    bp_kwargs: dict
    kwargs: dict
    output: Any = None
    state: Optional[Dict[str, Any]] = None
    collected: Dict[str, Any] = field(default_factory=dict)  # data from upstream data_sources

    def __str__(self) -> str:
        return _format_dataclass(
            self,
            "BreakpointContext",
            {
                "name": self.name,
                "layer": self.layer,
                "position": self.position,
                "module": self.module,
                "inputs": self.inputs,
                "bp_kwargs": self.bp_kwargs,
                "kwargs": self.kwargs,
                "output": self.output,
                "state": self.state,
                "collected": self.collected,
            },
        )

    __repr__ = __str__


# Specification for an endpoint in the aggregation system
@dataclass
class EndpointSpec:
    module: Optional[nn.Module] = None
    mode: str = "full"                       # "full" or "eager"
    required_keys: Tuple[str, ...] = ()      # keys needed before firing (full mode)
    pack_fn: Optional[Callable] = None       # packs collected dict into (args, kwargs)
    key: str = ""                            # key in collected dict / endpoint identifier
    transform: Optional[Callable] = None     # data transform applied before buffering (eager mode)
    position: str = "after"                  # "before" or "after" (target mode injection point)
    input_key: Optional[str] = None          # target kwarg name for "before" injection


# To store Breakpoint Output
@dataclass
class BreakpointOutput:    
    fn_name: str
    context: BreakpointContext | None = None
    output: Dict | List[torch.Tensor] | torch.Tensor | None = None
    trace: Dict | List[torch.Tensor] | torch.Tensor | None = None
    valid: bool = False 

    def __str__(self) -> str:
        return _format_dataclass(
            self,
            "BreakpointOutput",
            {
                "fn_name": self.fn_name,
                "context": self.context,
                "output": self.output,
                "trace": self.trace,
                "valid": self.valid
            },
        )

    __repr__ = __str__