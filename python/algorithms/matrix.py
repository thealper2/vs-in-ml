"""Dense matrix products over lists of row lists."""


def matmul(a, b):
    """a * b with the i-k-j loop order."""
    cols = len(b[0])
    out = []
    for a_row in a:
        out_row = [0.0] * cols
        for x, b_row in zip(a_row, b, strict=True):
            out_row = [o + x * y for o, y in zip(out_row, b_row)]
        out.append(out_row)
    return out


def matvec(a, v):
    out = []
    for row in a:
        total = 0.0
        for x, y in zip(row, v):
            total += x * y
        out.append(total)
    return out
