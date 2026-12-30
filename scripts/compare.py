"""Compare two BMLD output files."""
import array
import math

HEADER_LEN = 32
RELATIVE_TOLERANCE = 1e-9


def read_values(path):
    raw = path.read_bytes()
    if raw[:4] != b"BMLD":
        raise ValueError(f"{path}: not a BMLD file")
    values = array.array("d")
    values.frombytes(raw[HEADER_LEN:])
    return values


def compare(expected, actual, exact):
    """Return "identical", "within tolerance", or a string starting with "FAIL"."""
    if expected.read_bytes() == actual.read_bytes():
        return "identical"
    want, got = read_values(expected), read_values(actual)
    if len(want) != len(got):
        return f"FAIL: {len(got)} values, expected {len(want)}"
    if exact:
        at = next(i for i in range(len(want)) if want[i] != got[i] or math.isnan(want[i]))
        return f"FAIL: value {at} is {got[at]!r}, expected {want[at]!r} (exact match required)"
    for i, (w, g) in enumerate(zip(want, got)):
        if not math.isclose(w, g, rel_tol=RELATIVE_TOLERANCE, abs_tol=1e-12):
            return f"FAIL: value {i} is {g!r}, expected {w!r}"
    return "within tolerance"
