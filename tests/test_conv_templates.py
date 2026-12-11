"""Check convolution routing against reference models without importing CUDA."""
import unittest
from pathlib import Path

from prompts import seed_templates as templates


class ConvolutionRoutes(unittest.TestCase):
    def test_reference_routes(self):
        root = Path(__file__).resolve().parents[1] / "KernelBench"
        for level, number, expected in [
            (1, 50, templates.LOW_CHANNEL_CONV),
            (1, 55, templates.CONV),
            (1, 74, templates.TRANSPOSE),
            (1, 76, templates.CONV1D),
            (2, 5, templates.TRANSPOSE),
            (2, 23, templates.CONV_GROUP_MEAN),
            (2, 24, templates.CONV_MIN_SOFTMAX),
            (2, 58, templates.TRANSPOSE_LSE),
            (2, 65, templates.CONV_AVG_POOL),
            (2, 72, templates.TRANSPOSE_POOL),
            (2, 74, templates.TRANSPOSE_POOL),
            (2, 89, templates.TRANSPOSE_POOL),
            (2, 96, templates.TRANSPOSE_POOL),
            (2, 27, templates.CONV_GROUP_MEAN),
            (2, 32, templates.CONV_REDUCTION),
            (2, 79, templates.LOW_CHANNEL_CONV),
        ]:
            with self.subTest(level=level, number=number):
                path, = (root / f"level{level}").glob(f"{number}_*.py")
                model = "fusion" if level == 2 else "single"
                self.assertEqual(templates.select_template(path, model), expected)
                self.assertEqual(templates.select_template(path, "network"), "")

    def test_recurrent_networks(self):
        root = Path(__file__).resolve().parents[1] / "KernelBench" / "level3"
        for number in (34, 35, 36, 37, 40):
            with self.subTest(number=number):
                path, = root.glob(f"{number}_*.py")
                self.assertEqual(templates.select_template(path, "network"), templates.RECURRENT)
        self.assertEqual(templates.select_template(next(root.glob("3_*.py")), "network"), templates.MLP)
