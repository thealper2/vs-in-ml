"""Reader and writer for the BMLD binary format (see datasets/generate.py)."""
import array
import struct
import sys

HEADER = struct.Struct("<4sIIIQQ")


def read_matrix(path):
    """Return the matrix as a list of row lists."""
    with open(path, "rb") as handle:
        header = handle.read(HEADER.size)
        payload = handle.read()
    if len(header) != HEADER.size or header[:4] != b"BMLD":
        raise ValueError(f"{path}: not a BMLD file")
    _, version, dtype, _, rows, cols = HEADER.unpack(header)
    if version != 1 or dtype != 0:
        raise ValueError(f"{path}: unsupported version or dtype")
    if len(payload) != rows * cols * 8:
        raise ValueError(f"{path}: payload size does not match its header")
    values = array.array("d")
    values.frombytes(payload)
    if sys.byteorder != "little":
        values.byteswap()
    return [values[i * cols:(i + 1) * cols].tolist() for i in range(rows)]


def to_bytes(values):
    out = array.array("d", values)
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def write_vector(path, values):
    with open(path, "wb") as handle:
        handle.write(HEADER.pack(b"BMLD", 1, 0, 0, 1, len(values)))
        handle.write(to_bytes(values))
