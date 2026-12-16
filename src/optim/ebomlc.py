"""First-order EBOMLC updates from arXiv:2605.17833, Algorithm 2.

The optimizer follows equations (8), (11), (12), (13), and (14). It does not
convert gradients into signed SGD displacements as the reference code does.
"""

from collections.abc import Callable, Iterable
from math import isfinite
from typing import Any, Literal

import torch
from torch import Tensor
from torch.optim import Optimizer

LossClosure = Callable[[], Tensor]


class EBOMLC(Optimizer):
    """
    Optimize disjoint main and meta parameter groups using first-order closures.

    ``step(upper_closure, lower_closure=lower_closure)`` evaluates the upper
    objective once and the lower objective twice. Closures return scalar losses
    without calling backward. The second lower evaluation uses a temporary,
    detached one-step SGD lookahead; original parameters are restored even if
    evaluation fails. No higher-order graph is constructed.

    The main group uses SGD with optional momentum and weight decay. The meta
    group uses Adam/AMSGrad by default, matching the paper's experimental recipe,
    or plain SGD. Both groups and their buffers use normal Optimizer state_dict
    serialization. Learning-rate schedulers can operate on their respective lrs.

    Args:
        params: Trainable main-model parameters.
        meta_params: Trainable label-corrector parameters, disjoint from params.
        lr: Main outer SGD learning rate.
        meta_lr: Meta outer learning rate.
        inner_lr: Lookahead learning rate; None uses the current main group lr.
        delta: Nonnegative dynamic barrier scale.
        xi: Barrier direction multiplier, in [0, 1].
        momentum: Main SGD momentum, in [0, 1).
        weight_decay: Nonnegative main SGD L2 penalty; excluded from the inner step.
        meta_update: Adam or SGD for the meta group.
        betas: Adam exponential averaging factors.
        eps: Positive numerical stabilization constant.
        amsgrad: Use AMSGrad for the meta Adam update.
        max_grad_norm: Optional norm bound for the main lookahead gradient and
            each final parameter-group direction, before momentum/weight decay.
            None retains the unclipped paper equations.

    Only one device and real floating-point dense gradients are supported. AMP,
    distributed gradient synchronization and gradient accumulation require an
    explicit integration; the supplied Lightning module guards these modes.
    Closures must not mutate parameters or optimizer state. Stateful module
    buffers should be isolated during the second lower evaluation. Torch random
    draws are replayed for that evaluation without consuming a second RNG stream.
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        meta_params: Iterable[Tensor],
        lr: float = 0.1,
        meta_lr: float = 3e-4,
        inner_lr: float | None = None,
        delta: float = 0.25,
        xi: float = 0.5,
        momentum: float = 0.9,
        weight_decay: float = 5e-4,
        meta_update: Literal["adam", "sgd"] = "adam",
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        amsgrad: bool = True,
        max_grad_norm: float | None = None,
    ) -> None:
        """Validate parameters and register two native optimizer parameter groups."""
        for name, value in (("lr", lr), ("meta_lr", meta_lr), ("eps", eps)):
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if max_grad_norm is not None and (not isfinite(max_grad_norm) or max_grad_norm <= 0):
            raise ValueError("max_grad_norm must be finite and positive, or None.")

        if inner_lr is not None and (not isfinite(inner_lr) or inner_lr <= 0):
            raise ValueError("inner_lr must be finite and positive, or None.")

        for name, value in (("delta", delta), ("weight_decay", weight_decay)):
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")

        if not 0 <= xi <= 1 or not 0 <= momentum < 1:
            raise ValueError("xi must be in [0, 1] and momentum in [0, 1).")

        if len(betas) != 2 or any(not 0 <= beta < 1 for beta in betas):
            raise ValueError("betas must contain two values in [0, 1).")

        if meta_update not in ("adam", "sgd"):
            raise ValueError("meta_update must be 'adam' or 'sgd'.")

        main = [param for param in params if param.requires_grad]
        meta = [param for param in meta_params if param.requires_grad]
        all_params = main + meta

        if not main or not meta:
            raise ValueError("Both main and meta groups need trainable parameters.")

        if len({id(param) for param in all_params}) != len(all_params):
            raise ValueError("Main and meta parameters must be unique and disjoint.")

        if len({param.device for param in all_params}) != 1:
            raise ValueError("All parameters must be on the same device.")

        if any(not param.is_floating_point() for param in all_params):
            raise ValueError("Parameters must be real floating-point tensors.")

        defaults = {
            "delta": delta,
            "xi": xi,
            "eps": eps,
            "inner_lr": inner_lr,
            "max_grad_norm": max_grad_norm,
        }
        groups: list[dict[str, Any]] = [
            {
                "params": main,
                "role": "main",
                "lr": lr,
                "momentum": momentum,
                "weight_decay": weight_decay,
            },
            {
                "params": meta,
                "role": "meta",
                "lr": meta_lr,
                "update": meta_update,
                "betas": betas,
                "amsgrad": amsgrad,
            },
        ]

        super().__init__(groups, defaults)
        self.last_step: dict[str, Tensor] = {}

    @staticmethod
    def _gradients(loss: Tensor, params: list[Tensor]) -> tuple[Tensor | None, ...]:
        """Validate a scalar objective and take ordinary first-order derivatives."""
        if not isinstance(loss, Tensor):
            raise TypeError("Closures must return differentiable scalar tensors.")

        if loss.ndim != 0 or not bool(torch.isfinite(loss)):
            raise ValueError("Closures must return finite scalar losses.")

        gradients = torch.autograd.grad(loss, params, allow_unused=True, create_graph=False)

        if any(gradient is not None and gradient.is_sparse for gradient in gradients):
            raise RuntimeError("EBOMLC does not support sparse gradients.")
        if any(
            gradient is not None and not bool(torch.isfinite(gradient).all())
            for gradient in gradients
        ):
            raise ValueError(
                "EBOMLC closure produced non-finite gradients; parameters were not updated."
            )

        return gradients

    @staticmethod
    def _clip_gradients(
        gradients: list[Tensor | None], max_norm: float | None
    ) -> list[Tensor | None]:
        """Bound a whole parameter group's norm using float64 accumulation."""
        if max_norm is None:
            return gradients
        active = [gradient for gradient in gradients if gradient is not None]
        if not active:
            return gradients
        norm = torch.stack([gradient.double().square().sum() for gradient in active]).sum().sqrt()
        scale = (max_norm / (norm + 1e-6)).clamp(max=1.0)
        return [
            gradient * scale.to(gradient.dtype) if gradient is not None else None
            for gradient in gradients
        ]

    @torch.no_grad()
    def step(
        self, closure: Callable[[], Any] | None = None, *, lower_closure: LossClosure | None = None
    ) -> Any:
        """Apply one EBOMLC update and return the detached upper loss.

        Args:
            closure: Recomputes the clean mixed upper objective at current parameters.
            lower_closure: Recomputes the noisy soft-label objective. Called twice.

        Returns:
            Upper loss before the update. Detached diagnostics are in last_step.
        """
        if closure is None or lower_closure is None:
            raise ValueError("EBOMLC.step requires upper and lower loss closures.")

        main_group, meta_group = self.param_groups
        main: list[Tensor] = main_group["params"]
        meta: list[Tensor] = meta_group["params"]
        params = main + meta

        # 1. Evaluate upper loss F(w, a) on clean anchors and lower loss G(w, a) on noisy data.
        #    Capture CPU/CUDA RNG state right before lower_closure() so the lookahead pass
        #    replays identical stochastic draws (e.g., Dropout masks).
        with torch.enable_grad():
            upper = closure()
            df = self._gradients(upper, params)
            cpu_rng = torch.random.get_rng_state()
            device = main[0].device
            cuda_devices = [device.index or 0] if device.type == "cuda" else []
            cuda_rng = torch.cuda.get_rng_state(device) if cuda_devices else None
            lower = lower_closure()
            dg = self._gradients(lower, params)

        # 2. Construct temporary one-step lookahead weights: w1 = w - inner_lr * grad_w G(w, a).
        #    Original parameters are always restored in `finally`, even if lookahead fails.
        original = [param.detach().clone() for param in main]
        inner_lr = main_group["inner_lr"] or main_group["lr"]
        main_cap = main_group.get("max_grad_norm", self.defaults["max_grad_norm"])
        meta_cap = meta_group.get("max_grad_norm", self.defaults["max_grad_norm"])
        lookahead_grads = self._clip_gradients(list(dg[: len(main)]), main_cap)

        try:
            for param, gradient in zip(main, lookahead_grads):
                if gradient is not None:
                    param.add_(gradient, alpha=-inner_lr)

            # 3. Re-evaluate lower loss G(w1, a) with replayed RNG state (first-order only).
            with torch.random.fork_rng(devices=cuda_devices), torch.enable_grad():
                torch.random.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, device)

                lookahead = lower_closure()
                dg_new = self._gradients(lookahead, params)

        finally:
            for param, saved in zip(main, original):
                param.copy_(saved)

        # 4. First-order constraint surrogate dQ = grad G(w, a) - grad G(w1, a) (Eq. 8).
        zero = [torch.zeros_like(param) for param in params]
        dq = [
            (before if before is not None else empty) - (after if after is not None else empty)
            for before, after, empty in zip(dg, dg_new, zero)
        ]

        upper_grads = [
            gradient if gradient is not None else empty for gradient, empty in zip(df, zero)
        ]

        # 5. Dynamic barrier coefficient beta (Eq. 11), accumulated in float64 so large
        #    finite float32 gradients cannot overflow ||dQ||^2 to inf / NaN.
        norm_sq = torch.stack([gradient.double().square().sum() for gradient in dq]).sum()

        # Alignment dot product uses main-parameter components only, matching Eq. (11).
        alignment = torch.stack(
            [
                (left.double() * right.double()).sum()
                for left, right in zip(upper_grads[: len(main)], dq[: len(main)])
            ]
        ).sum()

        beta = main_group["xi"] * torch.relu(
            (main_group["delta"] * norm_sq - alignment) / (norm_sq + main_group["eps"])
        )

        # 6. Combine outer descent directions d = grad F + beta * dQ (Eqs. 13-14) and apply
        #    optional per-group norm clipping before outer SGD / Adam updates.
        directions = [
            left.double() + beta * right.double() for left, right in zip(upper_grads, dq)
        ]
        bounded = self._clip_gradients(directions[: len(main)], main_cap) + self._clip_gradients(
            directions[len(main) :], meta_cap
        )
        gradients = [
            gradient.to(param.dtype)
            for gradient, param in zip(bounded, params)
            if gradient is not None
        ]
        if any(not bool(torch.isfinite(gradient).all()) for gradient in gradients):
            raise ValueError("EBOMLC produced non-finite gradients; parameters were not updated.")

        for index, (param, gradient) in enumerate(zip(params, gradients)):
            active = any(items[index] is not None for items in (df, dg, dg_new))
            param.grad = gradient if active else None

        self._update_group(main_group)
        self._update_group(meta_group)

        self.last_step = {
            "upper_loss": upper.detach(),
            "lower_loss": lower.detach(),
            "lookahead_loss": lookahead.detach(),
            "value_gap": (lower - lookahead).detach(),
            "beta": beta.detach(),
            "q_norm_sq": norm_sq.detach(),
            "main_alignment": alignment.detach(),
        }
        return upper.detach()

    @torch.no_grad()
    def _update_group(self, group: dict[str, Any]) -> None:
        """Apply a standard SGD or Adam/AMSGrad step using native optimizer state."""
        for param in group["params"]:
            if param.grad is None:
                continue

            gradient = param.grad
            state = self.state[param]

            if group["role"] == "main":
                gradient = gradient.add(param, alpha=group["weight_decay"])
                if group["momentum"]:
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = gradient.clone()
                    else:
                        state["momentum_buffer"].mul_(group["momentum"]).add_(gradient)
                    gradient = state["momentum_buffer"]
                param.add_(gradient, alpha=-group["lr"])
            elif group["update"] == "sgd":
                param.add_(gradient, alpha=-group["lr"])
            else:
                if not state:
                    state.update(
                        step=0, exp_avg=torch.zeros_like(param), exp_avg_sq=torch.zeros_like(param)
                    )
                    if group["amsgrad"]:
                        state["max_exp_avg_sq"] = torch.zeros_like(param)
                state["step"] += 1
                beta1, beta2 = group["betas"]
                state["exp_avg"].lerp_(gradient, 1 - beta1)
                state["exp_avg_sq"].mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
                variance = state["exp_avg_sq"]

                if group["amsgrad"]:
                    torch.maximum(state["max_exp_avg_sq"], variance, out=state["max_exp_avg_sq"])
                    variance = state["max_exp_avg_sq"]

                denominator = (variance / (1 - beta2 ** state["step"])).sqrt().add_(group["eps"])
                step_size = group["lr"] / (1 - beta1 ** state["step"])
                param.addcdiv_(state["exp_avg"], denominator, value=-step_size)
