"""exp and ln written the same way in all three languages, so that
standard-library differences can be separated from language differences."""
import math

LN2_HIGH = 6.931471803691238e-1
LN2_LOW = 1.9082149292705877e-10
INV_LN2 = 1.4426950408889634

# 1/13!, 1/12!, ..., 1/0!
EXP_TERMS = (
    1.6059043836821613e-10, 2.08767569878681e-09, 2.505210838544172e-08, 2.755731922398589e-07,
    2.7557319223985893e-06, 2.48015873015873e-05, 0.0001984126984126984, 0.001388888888888889,
    0.008333333333333333, 0.041666666666666664, 0.16666666666666666, 0.5, 1.0, 1.0,
)
# 1/23, 1/21, ..., 1/1
LN_TERMS = (
    0.043478260869565216, 0.047619047619047616, 0.05263157894736842, 0.058823529411764705,
    0.06666666666666667, 0.07692307692307693, 0.09090909090909091, 0.1111111111111111,
    0.14285714285714285, 0.2, 0.3333333333333333, 1.0,
)


def horner(terms, x):
    total = 0.0
    for term in terms:
        total = total * x + term
    return total


def exp(x):
    """e^x for finite x. Inputs beyond +-700 are clamped."""
    if x > 700.0:
        x = 700.0
    elif x < -700.0:
        x = -700.0
    k = math.floor(x * INV_LN2 + 0.5)
    r = (x - k * LN2_HIGH) - k * LN2_LOW
    return math.ldexp(horner(EXP_TERMS, r), k)


def ln(x):
    """Natural logarithm for positive normal x."""
    m, e = math.frexp(x)
    m *= 2.0
    e -= 1
    if m > 1.4142135623730951:
        m *= 0.5
        e += 1
    s = (m - 1.0) / (m + 1.0)
    return e * LN2_HIGH + (e * LN2_LOW + 2.0 * s * horner(LN_TERMS, s * s))
