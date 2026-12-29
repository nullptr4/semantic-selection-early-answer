"""Finite Berry--Esseen stop from the whole-key transcript game."""
from fractions import Fraction as F
from functools import lru_cache
from math import factorial, isqrt

from .tilt import GRID


@lru_cache(maxsize=251)
def cdf_lower(i):
    """Certified lower bound at i/100 from integrated odd Taylor truncation."""
    if not 0 <= i <= 250:
        raise ValueError("normal CDF table range")
    x = F(i, 100)
    integral = sum(x*(-x*x/2)**j / (factorial(j)*(2*j+1)) for j in range(16))
    return F(1, 2) + F(39894, 100000)*max(0, integral)


def check(t, g, h, u, v, cube):
    """Internal residual statistics are exact nonnegative integers from decide."""
    gap = (2*t+g)*g*h - t*t*u
    if gap <= 0 or v <= 0:
        return None
    k = (GRID*gap)//(2*t*(t+g)*v)
    if k**3*cube > GRID**3:
        return None
    # x²=4*(k/GRID)²*s*V, s=4*t*(t+g)/(2*t+g)²
    i = min(250, isqrt(160000*k*k*t*(t+g)*v)//((2*t+g)*GRID))
    if i < 165:
        return None
    room = cdf_lower(i)-F(19, 20)
    if room <= 0:
        return None
    # ratio = (2-tau)^2/(b*tau^2)
    ratio = F((2*t+g)**2*(t+g), t**3)
    if room**2*v**3 >= F(7, 100)**2*ratio**3*cube**2:
        return "moment", k
    return None
