"""Progressive-depth forward pass for NeMo's NCSN++ U-Net (Model Curriculum).

Instead of editing NeMo's source files, we swap the `forward` method of
`estimator.ncsnpp` at runtime. All 3 residual blocks per resolution still exist
in memory; we just choose how many (`K = active_res_blocks`) actually run:
  - Down path: run the FIRST K blocks of each resolution.
  - Up path:   run the LAST  K blocks of each resolution.

Why this works cleanly when K increases from 1 -> 2 -> 3 (from scratch):
  1. Channel sizes stay valid: on the down path only the first block of a level
     can change channels (128 -> 256), and on the up path only the last block
     changes them back (256 -> 128). Keeping first K down and last K up means
     those channel-changing blocks are always active from K=1.
  2. Untrained blocks don't add random noise: each ResNet block computes
     `(x + h) / sqrt(2)`, where `x` is the skip input and `h`'s last conv starts
     with tiny weights (`1e-5`, basically 0). So a newly activated block starts
     by passing `x` through (`~x / sqrt(2)`) and learns gradually from there.
  3. At K=3, this runs the exact same forward pass as original NeMo.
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

    # Down path: 4 resolutions (full -> 1/2 -> 1/4 -> 1/8), 3 blocks each in a flat list.
    # At each resolution we only run the FIRST K blocks:
    #   - block 0 handles any channel change (128 -> 256 at res 1), so it must always run.
    #   - blocks 1 and 2 keep the same channels, so skipping them keeps all shapes valid.
    # Every active block saves its output in `history` for the U-Net skip connections.
    history = []
    hidden = torch.zeros_like(pyramid[0])

    for resolution, image in enumerate(pyramid):
        hidden = (hidden + image) / math.sqrt(2.0)
        hidden = mask_sequence_tensor(hidden, lengths)

        first_block = resolution * max_blocks       # start index of this resolution (0, 3, 6, 9)
        for block_offset in range(active_blocks):   # only run blocks 0 .. K-1 (skip the rest)
            block = self.input_blocks[first_block + block_offset]
            hidden = block(hidden, condition)
            hidden = mask_sequence_tensor(hidden, lengths)
            history.append(hidden)                  # K skip tensors saved for this resolution

        if resolution != self.num_resolutions - 1:
            hidden = self.downsample(hidden)
            lengths = (lengths / 2).ceil().long()

    # Up path: mirror of the down path (deep -> shallow, 4 groups of 3 blocks).
    # We take the LAST K blocks of each group because:
    #   - the last block does the channel drop back down (256 -> 128), so it must always run.
    #   - taking K blocks per group matches the K skip tensors saved per level in `history`.
    selected_output_blocks = []
    for group_index in range(self.num_resolutions):
        group_start = group_index * max_blocks
        selected_output_blocks.extend(
            self.output_blocks[
                group_start + (max_blocks - active_blocks):  # skip the first (3 - K) blocks
                group_start + max_blocks                     # keep the last K blocks
            ]
        )

    # Walk back up the U-Net, pairing each saved skip tensor (deepest first) with its up block.
    # When the next skip has a bigger spatial size, we finished this resolution:
    # save `hidden` for the final multi-scale sum, then upsample by 2x.
    to_project = []
    for residual, block in zip(reversed(history), selected_output_blocks):
        if hidden.shape != residual.shape:
            to_project.append(hidden)
            hidden = self.upsample(hidden)
            lengths = (lengths * 2).long()

        hidden = (hidden + residual) / math.sqrt(2.0)  # U-Net skip connection
        hidden = block(hidden, condition)
        hidden = mask_sequence_tensor(hidden, lengths)

    to_project.append(hidden)  # full-resolution (last) output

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
