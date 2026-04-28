"""Spherical linear interpolation."""

from __future__ import annotations

import torch


def slerp(
    v0: torch.Tensor,
    v1: torch.Tensor,
    t: float | torch.Tensor,
    dot_threshold: float = 0.9995,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Spherical linear interpolation between equal-shaped tensors.

    Inputs are flattened per leading batch item when batched. Near-parallel,
    antipodal, or near-zero vectors fall back to LERP to avoid unstable angles.
    """
    if v0.shape != v1.shape:
        raise ValueError(f"SLERP inputs must have equal shape, got {v0.shape} and {v1.shape}")

    original_shape = v0.shape
    batched = v0.ndim > 1
    x0 = v0.reshape(v0.shape[0], -1) if batched else v0.reshape(1, -1)
    x1 = v1.reshape(v1.shape[0], -1) if batched else v1.reshape(1, -1)

    t_tensor = torch.as_tensor(t, dtype=v0.dtype, device=v0.device)
    if t_tensor.ndim == 0:
        t_tensor = t_tensor.reshape(1, 1)
    elif t_tensor.ndim == 1:
        t_tensor = t_tensor.reshape(-1, 1)

    n0 = torch.linalg.vector_norm(x0, dim=-1, keepdim=True)
    n1 = torch.linalg.vector_norm(x1, dim=-1, keepdim=True)
    lerp = (1.0 - t_tensor) * x0 + t_tensor * x1

    zero_norm = (n0 < eps) | (n1 < eps)
    x0_unit = x0 / torch.clamp(n0, min=eps)
    x1_unit = x1 / torch.clamp(n1, min=eps)
    dot = torch.sum(x0_unit * x1_unit, dim=-1, keepdim=True).clamp(-1.0, 1.0)
    unstable = zero_norm | (dot.abs() > dot_threshold)

    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)
    s0 = torch.sin((1.0 - t_tensor) * omega) / torch.clamp(sin_omega, min=eps)
    s1 = torch.sin(t_tensor * omega) / torch.clamp(sin_omega, min=eps)
    out = s0 * x0 + s1 * x1
    out = torch.where(unstable, lerp, out)

    return out.reshape(original_shape)
