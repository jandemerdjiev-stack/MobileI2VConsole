"""Fail-closed validation for partially loaded model checkpoints."""


def validate_checkpoint_coverage(missing_keys, unexpected_keys=(), allow_missing_pos_embed=False):
    """Reject checkpoints that would leave model parameters randomly initialized.

    A positional embedding may be omitted only when the converter explicitly
    detected and skipped a positional-embedding shape mismatch.
    """
    missing = set(missing_keys)
    if allow_missing_pos_embed:
        missing.discard("pos_embed")

    unexpected = set(unexpected_keys)
    if missing or unexpected:
        details = []
        if missing:
            details.append("missing model weights: " + ", ".join(sorted(missing)))
        if unexpected:
            details.append("unexpected model weights: " + ", ".join(sorted(unexpected)))
        raise RuntimeError(
            "Checkpoint is incompatible with the exported architecture; "
            + "; ".join(details)
            + ". Refusing to export a partially initialized model."
        )
