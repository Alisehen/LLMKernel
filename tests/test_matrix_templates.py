"""Check that routing follows shape, layout and operations, not task IDs."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from prompts import seed_templates as t


class MatrixRoutes(unittest.TestCase):
    def test_reference_routes(self):
        root = Path(__file__).resolve().parents[1] / "KernelBench" / "level1"
        for expected, numbers in (
            (t.MATMUL, [1, 2, 4, 8, 10, 13]),
            (t.BATCHED_MM, [3]),
            (t.LONG_K_MM, [6]),
            (t.SHORT_K_MM, [7, 9]),
            (t.TRIANGULAR_MM, [14, 15]),
            (t.TRANSPOSED_MM, [16, 17, 18]),
            (t.LOG_SOFTMAX, [24]),
        ):
            for number in numbers:
                with self.subTest(number=number):
                    path, = root.glob(f"{number}_*.py")
                    self.assertEqual(t.select_template(path, "single"), expected)

    def test_unresolved_shape_keeps_generic_template(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "6_large_K.py"
            path.write_text("""class Model:
    def forward(self, x, y):
        return torch.matmul(x, y)
def get_inputs():
    k = runtime_dimension()
    x = torch.rand(64, k)
    y = torch.rand(k, 64)
    return [x, y]
""")
            self.assertEqual(t.select_template(path, "single"), t.MATMUL)
