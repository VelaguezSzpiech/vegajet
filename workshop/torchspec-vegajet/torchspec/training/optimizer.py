# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import logging
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from torchspec.training.lr_scheduler import LRSchedulerWithWarmup
from torchspec.utils.logging import print_on_rank0

_logger = logging.getLogger(__name__)


def _is_expert_param(name: str) -> bool:
    return (
        ".experts." in name
        or ".w13_weight" in name
        or ".w2_weight" in name
        or ".routed_experts." in name
    )


def _is_router_param(name: str) -> bool:
    return name.endswith(".mlp.gate.weight") or ".router.weight" in name


def _copy_tensors_(destinations, sources):
    has_dtensor = any(isinstance(tensor, DTensor) for tensor in destinations) or any(
        isinstance(tensor, DTensor) for tensor in sources
    )
    if has_dtensor:
        for destination, source in zip(destinations, sources, strict=True):
            destination.copy_(source)
        return
    torch._foreach_copy_(destinations, sources)


class BF16Optimizer:
    def __init__(
        self,
        model,
        lr,
        weight_decay=0.0,
        max_grad_norm=0.5,
        total_steps=800_000,
        warmup_ratio=0.015,
        decay_style="cosine",
        min_lr=0.0,
        wsd_decay_steps=None,
        wsd_decay_style=None,
        expert_lr_multiplier: float = 1.0,
        freeze_router: bool = False,
        fused: bool | None = None,
    ):
        self.model = model
        if freeze_router:
            for name, p in model.named_parameters():
                if _is_router_param(name):
                    p.requires_grad = False
            for m in model.modules():
                if hasattr(m, "update_rate") and hasattr(m, "e_score_correction_bias"):
                    m.update_rate = 0.0

        if expert_lr_multiplier >= 20.0:
            _logger.warning(
                "expert_lr_multiplier=%.1f >= 20.0 diverged in TorchSpec v2 MoE ablations "
                "(recommended: 10.0).",
                expert_lr_multiplier,
            )

        named_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self.model_params = [p for _, p in named_trainable]
        self.max_grad_norm = max_grad_norm
        self.fp32_params = [p.detach().clone().to(torch.float32) for p in self.model_params]
        self.fp32_grads = [torch.zeros_like(mp) for mp in self.fp32_params]
        for mp in self.fp32_params:
            mp.requires_grad = True

        base_params = []
        expert_params = []
        for (name, _), mp in zip(named_trainable, self.fp32_params, strict=True):
            if expert_lr_multiplier != 1.0 and _is_expert_param(name):
                expert_params.append(mp)
            else:
                base_params.append(mp)

        param_groups = [{"params": base_params, "lr": lr, "max_lr": lr, "min_lr": min_lr}]
        if expert_params:
            exp_lr = lr * float(expert_lr_multiplier)
            exp_min_lr = min_lr * float(expert_lr_multiplier)
            param_groups.append(
                {
                    "params": expert_params,
                    "lr": exp_lr,
                    "max_lr": exp_lr,
                    "min_lr": exp_min_lr,
                }
            )

        # On ROCm/CPU or when fused AdamW is unavailable, cleanly fall back to unfused AdamW.
        is_rocm = getattr(torch.version, "hip", None) is not None
        on_gpu = bool(self.fp32_params) and self.fp32_params[0].device.type == "cuda"
        use_fused = (on_gpu and not is_rocm) if fused is None else bool(fused)
        self._fused = False
        if use_fused:
            try:
                opt = torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay, fused=True)
                if getattr(opt, "_step_supports_amp_scaling", False):
                    self.optimizer = opt
                    self._fused = True
                else:
                    self.optimizer = torch.optim.AdamW(
                        param_groups, lr=lr, weight_decay=weight_decay, fused=False
                    )
            except (RuntimeError, ValueError):
                self.optimizer = torch.optim.AdamW(
                    param_groups, lr=lr, weight_decay=weight_decay, fused=False
                )
        else:
            self.optimizer = torch.optim.AdamW(
                param_groups, lr=lr, weight_decay=weight_decay, fused=False
            )

        self.scheduler = LRSchedulerWithWarmup(
            self.optimizer,
            max_lr=lr,
            total_steps=total_steps,
            warmup_steps=int(warmup_ratio * total_steps),
            decay_style=decay_style,
            min_lr=min_lr,
            wsd_decay_steps=wsd_decay_steps,
            wsd_decay_style=wsd_decay_style,
        )

    def step(self, closure=None):
        """Perform optimizer step with gradient clipping.

        Args:
            closure: Ignored, for compatibility with PyTorch optimizer interface.

        Returns:
            grad_norm: The gradient norm before clipping (for logging).
        """
        with torch.no_grad():
            grad_destinations = []
            grad_sources = []
            for p, mp, g in zip(self.model_params, self.fp32_params, self.fp32_grads):
                if p.grad is not None:
                    grad_destinations.append(g)
                    grad_sources.append(p.grad)
                    mp.grad = g
                else:
                    mp.grad = None
            if grad_destinations:
                _copy_tensors_(grad_destinations, grad_sources)

        grad_norm = torch.nn.utils.clip_grad_norm_(self.fp32_params, self.max_grad_norm)

        found_inf = (~torch.isfinite(grad_norm)).to(dtype=torch.float32)
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            collective_found_inf = (
                found_inf.to_local() if isinstance(found_inf, DTensor) else found_inf
            )
            dist.all_reduce(collective_found_inf, op=dist.ReduceOp.MAX)

        if self._fused:
            self.optimizer.found_inf = found_inf
            self.optimizer.step()
            updated = True
        else:
            updated = not bool(found_inf.item())
            if updated:
                self.optimizer.step()

        self.optimizer.zero_grad()
        self.scheduler.step()
        with torch.no_grad():
            if updated:
                _copy_tensors_(self.model_params, self.fp32_params)
            for p in self.model_params:
                p.grad = None

        return grad_norm

    def zero_grad(self, set_to_none=True):
        self.optimizer.zero_grad(set_to_none=set_to_none)
        for p in self.model_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def load_state_dict(self, state_dict):
        self.optimizer.load_state_dict(state_dict)
        print_on_rank0("Successfully loaded optimizer state_dict.")

    def sync_fp32_params_from_model(self):
        """Reinitialize fp32_params from model params. Call after loading model checkpoint."""
        with torch.no_grad():
            _copy_tensors_(self.fp32_params, self.model_params)

    def state_dict(self):
        return self.optimizer.state_dict()

    def get_learning_rate(self):
        return self.optimizer.param_groups[0]["lr"]

    @property
    def state(self):
        return self.optimizer.state

    @property
    def param_groups(self):
        return self.optimizer.param_groups

    @property
    def lr_scheduler(self):
        return self.scheduler
