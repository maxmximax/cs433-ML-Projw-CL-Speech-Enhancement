"""External progressive-depth forward pass for NeMo's NCSN++ estimator.

This module does not modify NeMo's installed source files or model parameters.
It replaces only the *instance* forward method of the NCSN++ core at runtime.
Same as NeMo's NCSN++ forward, except: (1) down path runs only the first K blocks per resolution,
(2) up path runs only the last K blocks per group. At K=3 it is identical to the original.
"""
from types import MethodType
from typing import Optional

import math
import torch
import torch.nn.functional as F

from nemo.collections.common.parts.utils import mask_sequence_tensor


def _progressive_ncsnpp_forward(
    self,
    *,
    input: torch.Tensor,
    input_length: Optional[torch.Tensor] = None,
    condition: Optional[torch.Tensor] = None,
):
    """NCSN++ forward pass using the first K input blocks and matching output blocks.

    The original model allocates ``num_res_blocks`` blocks at each resolution.
    This implementation keeps all of them (and their pretrained weights), but
    executes only ``active_res_blocks`` at each resolution.
    Instead of executing all three residual blocks, execute only the first K blocks on the downsampling path 
    and their corresponding blocks on the upsampling path.
    """
    if input.shape[1] != self.in_channels:
        raise RuntimeError(
            f"Unexpected input channel size {input.shape[1]}, expected {self.in_channels}"
        )
    # max is 3 blocks per resolution (full model)
    max_blocks = int(self.num_res_blocks) 
    # active_blocks = K, set by the callback; defaults to 3
    active_blocks = int(getattr(self, "active_res_blocks", max_blocks)) 
    if not 1 <= active_blocks <= max_blocks:
        raise ValueError(
            f"active_res_blocks must be in [1, {max_blocks}], got {active_blocks}"
        )

    # Preserve original input dimensions for cropping after padding.
    _, _, original_dim, original_time = input.shape
    input = self.pad_input(input=input)

    if input_length is None:
        input_length = torch.full(
            (input.shape[0],),
            input.shape[-1],
            dtype=torch.long,
            device=input.device,
        )
    lengths = input_length

    if condition is not None:
        if condition.ndim != 1:
            raise ValueError(
                f"Expected condition to be 1-D, got shape {tuple(condition.shape)}"
            )
        if condition.shape[0] != input.shape[0]:
            raise ValueError(
                f"Condition batch {condition.shape[0]} does not match input batch {input.shape[0]}"
            )
        condition = self.time_embedding(torch.log(condition))

    # Input pyramid: one projected input for each resolution.
    pyramid = [input]
    for _ in range(self.num_resolutions - 1):
        pyramid.append(self.downsample(pyramid[-1]))
    pyramid = [
        projection(image)
        for image, projection in zip(pyramid, self.input_pyramid)
    ]

    # Down path. Input blocks are stored resolution-by-resolution, shallow to deep.
    history = []
    hidden = torch.zeros_like(pyramid[0])

    for resolution, image in enumerate(pyramid):
        hidden = (hidden + image) / math.sqrt(2.0)
        hidden = mask_sequence_tensor(hidden, lengths)
        
        # CHANGED: original ran all 3 blocks with next(iter). Now we index the flat list directly
        first_block = resolution * max_blocks       # where this resolution's group starts (0, 3, 6)
        for block_offset in range(active_blocks):   # only the first K blocks of the group
            block = self.input_blocks[first_block + block_offset]
            hidden = block(hidden, condition)
            hidden = mask_sequence_tensor(hidden, lengths)
            history.append(hidden) # saved for skip connection: K per resolution now

        if resolution != self.num_resolutions - 1:
            hidden = self.downsample(hidden)
            lengths = (lengths / 2).ceil().long()

    
    # CHANGED: original used all of self.output_blocks.
    # Output blocks are stored deep -> shallow, 3 per group.
    # From each group take the LAST K, so the count matches the K saved tensors in history.
    selected_output_blocks = []
    for group_index in range(self.num_resolutions):
        group_start = group_index * max_blocks
        selected_output_blocks.extend(
            self.output_blocks[
                group_start + (max_blocks - active_blocks): # skip the first (3-K) blocks of the group
                group_start + max_blocks                    # up to the end of the group
            ]
        )

    # Up path with the original skip-connection and projection logic.
    to_project = []
    for residual, block in zip(reversed(history), selected_output_blocks):
        if hidden.shape != residual.shape:
            to_project.append(hidden)
            hidden = self.upsample(hidden)
            lengths = (lengths * 2).long()

        hidden = (hidden + residual) / math.sqrt(2.0)
        hidden = block(hidden, condition)
        hidden = mask_sequence_tensor(hidden, lengths)

    to_project.append(hidden)

    if len(to_project) != self.num_resolutions:
        raise RuntimeError(
            "Unexpected number of U-Net projection tensors: "
            f"{len(to_project)} (expected {self.num_resolutions})"
        )

    images = []
    for tensor, projection in zip(to_project, reversed(self.projection_blocks)):
        projected = projection(tensor)
        images.append(F.interpolate(projected, size=input.shape[-2:]))

    result = sum(images)
    if result.shape[-2:] != input.shape[-2:]:
        raise RuntimeError(
            f"Unexpected output spatial shape {tuple(result.shape[-2:])}; "
            f"expected {tuple(input.shape[-2:])}"
        )

    result = result[:, :, :original_dim, :original_time]
    return result, input_length


def install_model_curriculum(estimator):
    """Patch the NCSN++ core inside a NeMo spectrogram estimator.

    Expected hierarchy:
        estimator (SpectrogramNoiseConditionalScoreNetworkPlusPlus)
            .ncsnpp (NoiseConditionalScoreNetworkPlusPlus)
    """
    core = getattr(estimator, "ncsnpp", None)
    if core is None:
        raise TypeError(
            "Expected estimator.ncsnpp. The configured estimator does not match "
            "SpectrogramNoiseConditionalScoreNetworkPlusPlus."
        )

    required = (
        "num_res_blocks",
        "num_resolutions",
        "input_blocks",
        "output_blocks",
        "input_pyramid",
        "projection_blocks",
        "pad_input",
        "downsample",
        "upsample",
    )
    missing = [name for name in required if not hasattr(core, name)]
    if missing:
        raise TypeError(f"Unsupported NCSN++ implementation; missing: {missing}")

    if not getattr(core, "_model_curriculum_installed", False):
        core.active_res_blocks = int(core.num_res_blocks)
        core.forward = MethodType(_progressive_ncsnpp_forward, core)
        core._model_curriculum_installed = True

    return core


def set_active_res_blocks(estimator, active_blocks: int) -> int:
    """Set the number of residual blocks executed at every resolution."""
    core = install_model_curriculum(estimator)
    active_blocks = int(active_blocks)
    if not 1 <= active_blocks <= int(core.num_res_blocks):
        raise ValueError(
            f"active_blocks must be in [1, {core.num_res_blocks}], got {active_blocks}"
        )
    core.active_res_blocks = active_blocks
    return active_blocks
