"""The comparator must reject wrong outputs."""
import pathlib
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
from compare import compare  # noqa: E402


class CompareTests(unittest.TestCase):
    def check(self, want, got, exact):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for name, values in (("want", want), ("got", got)):
                path = pathlib.Path(folder) / name
                header = struct.pack("<4sIIIQQ", b"BMLD", 1, 0, 0, 1, len(values))
                path.write_bytes(header + struct.pack(f"<{len(values)}d", *values))
                paths.append(path)
            return compare(*paths, exact=exact)

    def test_identical(self):
        self.assertEqual(self.check([1.0, 2.0], [1.0, 2.0], True), "identical")

    def test_last_bit_fails_exact_but_passes_tolerance(self):
        self.assertTrue(self.check([1.0], [1.0 + 2**-52], True).startswith("FAIL"))
        self.assertEqual(self.check([1.0], [1.0 + 2**-52], False), "within tolerance")

    def test_wrong_value_length_and_nan_fail(self):
        for got in ([1.0, 2.1], [1.0], [1.0, float("nan")]):
            self.assertTrue(self.check([1.0, 2.0], got, False).startswith("FAIL"), got)


if __name__ == "__main__":
    unittest.main()
