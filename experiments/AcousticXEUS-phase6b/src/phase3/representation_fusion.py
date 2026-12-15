"""Minimal masked representation fusion infrastructure for Phase 3B."""

from __future__ import annotations

import torch
from torch import nn


class RepresentationFusion(nn.Module):
  def __init__(
    self,
    input_dims: dict[str, int],
    output_dim: int,
    *,
    method: str = "concat",
    residual_source: str | None = "final",
    layer_norm: bool = True,
    detach_inputs: bool = True,
    temporal_kernel_size: int | None = None,
    temporal_dropout: float = 0.0,
  ):
    super().__init__()
    if (
      not input_dims
      or output_dim < 1
      or any(value < 1 for value in input_dims.values())
    ):
      raise ValueError("Representation dimensions must be positive")
    if method not in {"concat", "scalar", "gated"}:
      raise ValueError(f"Unknown representation fusion method {method!r}")
    if temporal_kernel_size is not None and (
      temporal_kernel_size < 1 or temporal_kernel_size % 2 == 0
    ):
      raise ValueError("Temporal kernel size must be a positive odd integer")
    if not 0 <= temporal_dropout < 1:
      raise ValueError("Temporal dropout must be in [0, 1)")
    self.layers = tuple(input_dims)
    self.method = method
    self.detach_inputs = detach_inputs
    self.projections = nn.ModuleDict(
      {name: nn.Linear(size, output_dim) for name, size in input_dims.items()}
    )
    self.concat = (
      nn.Linear(output_dim * len(input_dims), output_dim)
      if method == "concat"
      else None
    )
    self.layer_scores = (
      nn.Parameter(torch.zeros(len(input_dims))) if method == "scalar" else None
    )
    self.gate = (
      nn.Linear(output_dim * len(input_dims), len(input_dims))
      if method == "gated"
      else None
    )
    if residual_source is not None and residual_source not in input_dims:
      raise ValueError("Residual source must be one of the configured layers")
    self.residual_source = residual_source
    self.norm = nn.LayerNorm(output_dim) if layer_norm else nn.Identity()
    self.temporal = (
      nn.Sequential(
        nn.Conv1d(
          output_dim,
          output_dim,
          temporal_kernel_size,
          padding=temporal_kernel_size // 2,
          groups=output_dim,
        ),
        nn.GELU(),
        nn.Conv1d(output_dim, output_dim, 1),
        nn.Dropout(temporal_dropout),
      )
      if temporal_kernel_size is not None
      else None
    )

  def forward(
    self,
    representations: dict[str, torch.Tensor],
    mask: torch.Tensor | None = None,
    *,
    frame_timestamps: dict[str, torch.Tensor] | None = None,
  ) -> torch.Tensor:
    if set(representations) != set(self.layers):
      raise ValueError("Representation inputs do not match configured layers")
    shapes = {value.shape[:2] for value in representations.values()}
    if len(shapes) != 1 or any(value.ndim != 3 for value in representations.values()):
      raise ValueError("Representations must align as [batch, frame, dimension]")
    valid = None
    if mask is not None:
      if mask.shape != next(iter(shapes)) or mask.dtype != torch.bool:
        raise ValueError("Fusion mask must be boolean and batch/frame aligned")
      valid = mask.unsqueeze(-1)
    if frame_timestamps is not None:
      shape = next(iter(shapes))
      if set(frame_timestamps) != set(self.layers) or any(
        values.shape != shape for values in frame_timestamps.values()
      ):
        raise ValueError("Provide one batch/frame timestamp grid per input layer")
      grids = [
        values[mask] if mask is not None else values
        for values in frame_timestamps.values()
      ]
      if not torch.isfinite(grids[0]).all() or any(
        not torch.allclose(grids[0], grid, rtol=0, atol=1e-7) for grid in grids[1:]
      ):
        raise ValueError(
          "Align representation timestamps to a common grid before fusion"
        )
    projected = []
    for name in self.layers:
      values = representations[name]
      if self.detach_inputs:
        values = values.detach()
      if valid is not None:
        values = values.masked_fill(~valid, 0)
      projected.append(self.projections[name](values))
    if self.method == "concat":
      assert self.concat is not None
      output = self.concat(torch.cat(projected, dim=-1))
    elif self.method == "scalar":
      assert self.layer_scores is not None
      weights = self.layer_scores.softmax(dim=0)
      output = sum(
        weight * value for weight, value in zip(weights, projected, strict=True)
      )
    else:
      assert self.gate is not None
      weights = self.gate(torch.cat(projected, dim=-1)).softmax(dim=-1)
      output = sum(
        weights[..., index : index + 1] * value for index, value in enumerate(projected)
      )
    if self.residual_source is not None:
      output = output + projected[self.layers.index(self.residual_source)]
    output = self.norm(output)
    if self.temporal is not None:
      temporal_input = output if valid is None else output.masked_fill(~valid, 0)
      refined = self.temporal(temporal_input.transpose(1, 2)).transpose(1, 2)
      output = output + refined
    if valid is not None:
      output = output.masked_fill(~valid, 0)
    return output

  @property
  def trainable_parameters(self) -> int:
    return sum(
      parameter.numel() for parameter in self.parameters() if parameter.requires_grad
    )

  def estimated_activation_bytes(
    self, batch: int, frames: int, dtype_bytes: int = 4
  ) -> int:
    width = next(iter(self.projections.values())).out_features
    # Estimate logical tensor storage, excluding masks, allocator and autograd.
    projected = len(self.layers) * width
    joined = projected if self.method in {"concat", "gated"} else 0
    gate = 2 * len(self.layers) if self.method == "gated" else 0
    return batch * frames * (projected + joined + width + gate) * dtype_bytes
