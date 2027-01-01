"""Shape contract helpers for the vendored Turbo-VAED video decoder."""

from __future__ import annotations


TEMPORAL_UPSCALE = 8
SPATIAL_UPSCALE = 32


def decoded_video_shape(
    latent_frames: int,
    latent_height: int,
    latent_width: int,
) -> tuple[int, int, int]:
    """Return decoded (frames, height, width) for a latent video tensor.

    Turbo-VAED's decoder upsamples time by 8 and each spatial axis by 32.
    The batch and channel dimensions are intentionally excluded.
    """
    dimensions = (latent_frames, latent_height, latent_width)
    if any(type(value) is not int or value <= 0 for value in dimensions):
        raise ValueError("Latent frame count, height, and width must be positive integers.")

    return (
        latent_frames * TEMPORAL_UPSCALE,
        latent_height * SPATIAL_UPSCALE,
        latent_width * SPATIAL_UPSCALE,
    )
