import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.video_shape import decoded_video_shape


class TurboVAEDShapeTests(unittest.TestCase):
    def test_converter_default_ltx_dummy_shape(self):
        self.assertEqual(decoded_video_shape(5, 23, 40), (40, 736, 1280))

    def test_current_android_latent_shape_is_not_app_output_contract(self):
        # Android currently expects 17 x 720 x 1280 decoded frames.
        self.assertEqual(decoded_video_shape(17, 64, 64), (136, 2048, 2048))
        self.assertNotEqual(decoded_video_shape(17, 64, 64), (17, 720, 1280))

    def test_rejects_non_positive_dimensions(self):
        for dimensions in ((0, 23, 40), (5, -1, 40), (5, 23, 0)):
            with self.subTest(dimensions=dimensions):
                with self.assertRaises(ValueError):
                    decoded_video_shape(*dimensions)

    def test_rejects_non_integer_dimensions(self):
        with self.assertRaises(ValueError):
            decoded_video_shape(5, 23.5, 40)


if __name__ == "__main__":
    unittest.main()
