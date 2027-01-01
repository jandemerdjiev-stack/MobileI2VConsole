import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.checkpoint_validation import validate_checkpoint_coverage


class CheckpointCoverageTests(unittest.TestCase):
    def test_complete_checkpoint_is_accepted(self):
        validate_checkpoint_coverage([], [])

    def test_missing_parameter_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "missing model weights"):
            validate_checkpoint_coverage(["blocks.0.attn.qkv.weight"])

    def test_unexpected_parameter_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "unexpected model weights"):
            validate_checkpoint_coverage([], ["blocks.0.cross_attn.weight"])

    def test_only_explicitly_skipped_pos_embed_may_be_missing(self):
        validate_checkpoint_coverage(
            ["pos_embed"], [], allow_missing_pos_embed=True
        )

    def test_pos_embed_is_not_allowed_when_not_skipped(self):
        with self.assertRaises(RuntimeError):
            validate_checkpoint_coverage(["pos_embed"])


if __name__ == "__main__":
    unittest.main()
