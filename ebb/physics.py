"""Bubble acoustics in SI units. Everything the synth knows about water lives here.

All functions accept scalars or NumPy arrays.
"""

import numpy as np

RHO_W = 998.0  # water density, kg/m^3
P_ATM = 101325.0  # Pa
GAMMA = 1.4  # ratio of specific heats of air
SIGMA = 0.0728  # surface tension of water, N/m
MU = 1.0e-3  # dynamic viscosity of water, Pa s
C_W = 1481.0  # speed of sound in water, m/s
RHO_AIR = 1.204  # kg/m^3
C_AIR = 343.0  # m/s
G = 9.81
P_REF = 20e-6  # 0 dB SPL, Pa


def minnaert_freq(a, depth=0.0):
    """Resonance (Hz) of a bubble of radius a (m), with the surface-tension correction."""
    p0 = P_ATM + RHO_W * G * depth
    s = 2 * SIGMA / a
    return np.sqrt((3 * GAMMA * (p0 + s) - s) / RHO_W) / (2 * np.pi * a)


def radius_for_freq(f):
    """Inverse of minnaert_freq, ignoring surface tension (<0.1% error when audible)."""
    return np.sqrt(3 * GAMMA * P_ATM / RHO_W) / (2 * np.pi * f)


def surface_shift(a, depth):
    """Pitch rise of a bubble whose centre is `depth` below a free surface.

    The surface acts as a negative image source that takes away some of the water the
    bubble has to move (Strasberg 1953). First-order in a/depth, so only rough once
    depth ~ a.
    """
    return 1 / np.sqrt(1 - a / (2 * np.maximum(depth, a)))


def damping_constant(a, f):
    """Dimensionless damping (1/Q) at frequency f: radiation + viscous + thermal.

    The thermal term is Medwin's fit to Devin (1959), good below ~100 kHz.
    """
    w = 2 * np.pi * f
    radiation = w * a / C_W
    viscous = 4 * MU / (RHO_W * w * a * a)
    thermal = 4.4e-4 * np.sqrt(f)
    return radiation + viscous + thermal


def decay_rate(a, f):
    """Amplitude decay rate (1/s): the ring is exp(-beta t) sin(2 pi f t)."""
    return np.pi * f * damping_constant(a, f)


def hinze_radius(dissipation):
    """Largest bubble (m) that turbulence of the given dissipation rate (W/kg) cannot
    tear apart. Critical Weber number 4.7 (Deane & Stokes 2002)."""
    return 2 ** (-8 / 5) * dissipation ** (-2 / 5) * (SIGMA * 4.7 / RHO_W) ** (3 / 5)


def air_pressure_amplitude(a, f, eps, r):
    """Peak pressure (Pa) in air at distance r from a bubble pulsing with fractional
    radius amplitude eps, before the depth filter.

    The bubble's volume change passes straight through the water to the surface,
    which radiates as a baffled piston: p = rho_air V'' / (2 pi r), with
    V'' = 4 pi a^3 eps w^2.
    """
    w = 2 * np.pi * f
    return 2 * RHO_AIR * eps * a**3 * w * w / r


def depth_filter_rate(f, sin_theta):
    """Exponent rate (1/m) of the depth filter exp(-rate * depth).

    The patch of surface moved by a bubble at depth d has velocity profile
    d / (s^2 + d^2)^(3/2), whose far-field directivity is exp(-k d sin(theta)), theta
    measured from vertical. Deep bubbles lose their highs for a listener who is not
    directly overhead.
    """
    return 2 * np.pi * f / C_AIR * sin_theta


def mean_exp(rate, d0, d1):
    """Mean of exp(-rate * d) for d uniform in [d0, d1]."""
    span = rate * (d1 - d0)
    safe = np.maximum(span, 1e-9)
    ranged = (np.exp(-rate * d0) - np.exp(-rate * d1)) / safe
    return np.where(span < 1e-6, np.exp(-rate * d0), ranged)


# Size distribution of freshly entrained bubbles (Deane & Stokes 2002): number density
# ~ a^(-3/2) below the Hinze radius and a^(-10/3) above it.


def _power_integral(x0, x1, q):
    """Integral of a^(q-1) from x0 to x1."""
    return (x1**q - x0**q) / q


def size_weight(lo, hi, k, a_hinze):
    """Unnormalised integral of density * a^k over [lo, hi]."""
    hi = np.maximum(hi, lo)
    knee = np.clip(a_hinze, lo, hi)
    below = a_hinze**1.5 * _power_integral(lo, knee, k - 1 / 2)
    above = a_hinze ** (10 / 3) * _power_integral(knee, hi, k - 7 / 3)
    return below + above


def sample_radius(lo, hi, a_hinze, u):
    """Radii drawn from the distribution restricted to [lo, hi], given u uniform in [0, 1)."""
    hi = np.maximum(hi, lo)
    knee = np.clip(a_hinze, lo, hi)
    c1 = a_hinze**1.5
    c2 = a_hinze ** (10 / 3)
    w1 = c1 * _power_integral(lo, knee, -1 / 2)
    w2 = c2 * _power_integral(knee, hi, -7 / 3)
    t = u * (w1 + w2)
    tiny = 1e-300
    below = np.maximum(lo**-0.5 - t / (2 * c1), tiny) ** -2
    above = np.maximum(knee ** (-7 / 3) - (7 / 3) * (t - w1) / c2, tiny) ** (-3 / 7)
    return np.clip(np.where(t < w1, below, above), lo, hi)


class SizeDist:
    """The distribution on [a_min, a_max] for one Hinze radius."""

    def __init__(self, a_min, a_hinze, a_max):
        self.a_min = a_min
        self.a_max = max(a_max, a_min * 1.0001)
        self.a_hinze = a_hinze
        self.total = float(size_weight(self.a_min, self.a_max, 0, a_hinze))
        third_moment = float(size_weight(self.a_min, self.a_max, 3, a_hinze))
        self.mean_volume = 4 / 3 * np.pi * third_moment / self.total

    def mass(self, lo, hi):
        """Fraction of bubbles with radius in [lo, hi]."""
        lo = np.clip(lo, self.a_min, self.a_max)
        hi = np.clip(hi, self.a_min, self.a_max)
        return size_weight(lo, hi, 0, self.a_hinze) / self.total

    def sample(self, lo, hi, u):
        lo = np.clip(lo, self.a_min, self.a_max)
        hi = np.clip(hi, self.a_min, self.a_max)
        return sample_radius(lo, hi, self.a_hinze, u)
