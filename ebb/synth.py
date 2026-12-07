"""Bubble synth core: NumPy only, no audio device.

The output is the sum of every bubble's ring, in pascals at the listener. Bubbles are
born at random (Poisson) times at rates set by each emitter's air flux. Two paths
produce the same sum:

  voices  the largest bubbles, one decaying chirped sine each. Individually audible.
  noise   the smaller, far more numerous bubbles, replaced by Gaussian noise with the
          spectrum their rings would add up to. Exact once many rings overlap.

The split radius between the two moves so the expected number of live voices stays
near `target_active`.
"""

from dataclasses import dataclass, replace

import numpy as np

from .physics import (
    C_AIR,
    RHO_AIR,
    SizeDist,
    decay_rate,
    hinze_radius,
    mean_exp,
    minnaert_freq,
    radius_for_freq,
    sample_radius,
    surface_shift,
)

CELLS = 64  # log-spaced radius cells
A_LO = 1e-4  # m
A_HI = 5e-2  # m
NFFT = 1024
HOP = NFFT // 2
RING_OUT = np.log(1000)  # voices live until -60 dB
EPS_SIGMA = 0.5  # log-normal spread of excitation strength between bubbles
FLUX_TAU = 0.02  # s, smoothing of incoming flux changes
PAN_WIDTH = 0.8
SUB_BLOCK = 128  # samples
# A hard largest-bubble size would put a cliff in the spectrum. Each emitter is rendered
# as equally likely populations whose cutoffs scatter around a_max (log-normal, sigma 0.3).
CUTOFF_SPREAD = np.exp(0.3 * np.array([-1.28, -0.52, 0.0, 0.52, 1.28]))
# The kick that starts a bubble ringing lasts about ONSET / (2 pi) of a period.
ONSET = 1.0

# Columns of the voice table.
AGE, LIFE, AMP, BETA, FREQ, SLOPE, GLIDE, GAIN_L, GAIN_R, PHASE = range(10)


@dataclass(frozen=True)
class Emitter:
    """A patch of water entraining air. SI units."""

    x: float
    y: float
    flux: float  # air entrained, m^3/s
    dissipation: float  # turbulent dissipation rate, W/kg; sets the Hinze radius
    a_max: float  # typical largest bubble radius, m
    depth_min: float  # depth range bubbles are born in, m
    depth_max: float
    rise: float  # mean vertical speed toward the surface, m/s
    eps: float  # median fractional radius excitation


@dataclass(frozen=True)
class Scene:
    listener: tuple  # (x, y, z); z is height above the water, facing +y
    emitters: tuple


class BubbleSynth:
    def __init__(self, sample_rate, seed=1, max_voices=1024, target_active=96):
        self.fs = sample_rate
        self.max_voices = max_voices
        self.target_active = target_active
        self.rng = np.random.default_rng(seed)

        self.listener = None
        self._keys = []
        self._resize(0)
        self.split = CELLS  # cells at or above this index are voiced
        self.dropped = 0
        self.bubble_rate = 0.0
        self.voice_rate = 0.0

        self._init_grid()
        self.voices = np.zeros((max_voices, 10))
        self.nv = 0
        self._init_noise()

    # ---- setup ----

    def _init_grid(self):
        self.edges = A_LO * (A_HI / A_LO) ** (np.arange(CELLS + 1) / CELLS)
        self.a_c = np.sqrt(self.edges[:-1] * self.edges[1:])
        self.f_c = minnaert_freq(self.a_c)
        self.beta_c = decay_rate(self.a_c, self.f_c)
        self.life_c = RING_OUT / self.beta_c
        self.bw_c = minnaert_freq(self.edges[:-1]) - minnaert_freq(self.edges[1:])
        # Smallest cell that rings below Nyquist.
        self.first_cell = int(np.argmax(self.f_c < 0.45 * self.fs))

    def _init_noise(self):
        self.ola = np.zeros((NFFT, 2))
        self.hop_pos = HOP
        self.window = np.sin(np.pi * (np.arange(NFFT) + 0.5) / NFFT)
        # Each FFT bin reads the per-cell spectrum at a fractional cell index.
        k = np.arange(1, NFFT // 2)
        u = np.log(radius_for_freq(k * self.fs / NFFT) / self.a_c[0]) / np.log(
            self.edges[1] / self.edges[0]
        )
        valid = (u >= 0) & (u <= CELLS - 1)
        self.bins = k[valid]
        self.bin_cell = np.minimum(CELLS - 2, np.floor(u[valid]).astype(int))
        self.bin_frac = u[valid] - self.bin_cell

    def _resize(self, n):
        self.flux = np.zeros(n)
        self.flux_target = np.zeros(n)
        self.mean_volume = np.ones(n)
        self.share = np.zeros((n, CELLS))  # fraction of an emitter's bubbles per cell
        self.power = np.zeros((n, CELLS))  # mean-square Pa per unit birth rate
        self.em = np.zeros((n, 9))  # r, sin_theta, gl, gr, a_hinze, a_max, d_min, d_max, rise
        self.eps = np.zeros(n)
        self.flux_share = np.zeros(n)  # split of an emitter's flux between its rows

    # ---- scene ----

    def set_scene(self, scene):
        """Replace the scene. Emitters are matched to the previous scene by index, and
        flux changes are smoothed."""
        per = len(CUTOFF_SPREAD)
        fresh = len(scene.emitters) != len(self._keys)
        if fresh:
            self._resize(len(scene.emitters) * per)
            self._keys = [None] * len(scene.emitters)
        moved = scene.listener != self.listener
        self.listener = scene.listener
        for i, em in enumerate(scene.emitters):
            rows = slice(i * per, (i + 1) * per)
            key = replace(em, flux=0.0)
            if moved or key != self._keys[i]:
                self._keys[i] = key
                for j, factor in enumerate(CUTOFF_SPREAD):
                    self._configure(i * per + j, em, em.a_max * factor)
                # Equal birth rates across the rows.
                self.flux_share[rows] = self.mean_volume[rows] / self.mean_volume[rows].sum()
            self.flux_target[rows] = em.flux * self.flux_share[rows]
        if fresh:
            self.flux[:] = self.flux_target

    def _configure(self, i, em, a_max):
        lx, ly, lz = self.listener
        dx, dy = em.x - lx, em.y - ly
        flat = np.hypot(dx, dy)
        dist = np.hypot(flat, lz)
        r = max(0.1, dist)
        sin_theta = flat / dist if dist > 0 else 0.0
        pan = PAN_WIDTH * dx / flat if flat > 0 else 0.0
        gl = np.cos((pan + 1) * np.pi / 4)
        gr = np.sin((pan + 1) * np.pi / 4)

        a_max = min(max(a_max, 2 * A_LO), A_HI)
        d_min = em.depth_min
        d_max = max(em.depth_max, d_min)
        dist_a = SizeDist(A_LO, hinze_radius(em.dissipation), a_max)
        self.mean_volume[i] = dist_a.mean_volume
        self.share[i] = dist_a.mass(self.edges[:-1], self.edges[1:])
        self.em[i] = (r, sin_theta, gl, gr, dist_a.a_hinze, a_max, d_min, d_max, em.rise)
        self.eps[i] = em.eps

        # Ring energy of one bubble per cell, A^2 / (4 beta), averaged over excitation
        # strength and over the depth filter.
        w = 2 * np.pi * self.f_c
        amp = 2 * RHO_AIR * self.a_c**3 * w * w / r
        eps2 = em.eps**2 * np.exp(2 * EPS_SIGMA**2)
        d0 = np.maximum(d_min, self.a_c)
        d1 = np.maximum(d_max, d0)
        depth = mean_exp(2 * w * sin_theta / C_AIR, d0, d1)
        self.power[i] = amp * amp * eps2 * depth / (4 * self.beta_c)

    # ---- per block ----

    def _update_split(self, births):
        """Voice the largest cells, as many as fit in the expected-live-voices budget."""
        live = np.cumsum((births.sum(axis=0) * self.life_c)[::-1])
        fit = int(np.searchsorted(live, self.target_active, side="right"))
        self.split = max(CELLS - fit, self.first_cell)

    def _spawn(self, counts, block):
        idx = np.repeat(np.arange(len(counts)), counts)
        room = self.max_voices - self.nv
        if idx.size > room:
            self.dropped += idx.size - room
            idx = self.rng.permutation(idx)[:room]
        m = idx.size
        if m == 0:
            return
        rng = self.rng
        r, sin_theta, gl, gr, a_hinze, a_max, d_min, d_max, rise = self.em[idx].T

        a = sample_radius(self.edges[self.split], a_max, a_hinze, rng.random(m))
        d = np.maximum(a, d_min + rng.random(m) * (d_max - d_min))
        f_free = minnaert_freq(a, d)
        f0 = f_free * surface_shift(a, d)
        beta = decay_rate(a, f0)
        life = RING_OUT / beta
        w = 2 * np.pi * f0
        eps = self.eps[idx] * np.exp(EPS_SIGMA * rng.standard_normal(m))
        amp = 2 * RHO_AIR * eps * a**3 * w * w / r * np.exp(-w / C_AIR * d * sin_theta)
        amp *= rng.choice((-1.0, 1.0), m)

        # Pitch glide as the bubble moves toward or away from the surface, linearised
        # over the stretch of the ring during which it is still moving.
        v = rise * (0.5 + rng.random(m))
        rising = v > 0
        glide = np.where(rising, np.minimum(life, (d - a) / np.where(rising, v, 1.0)), life)
        f1 = np.minimum(f_free * surface_shift(a, d - v * glide), 0.48 * self.fs)
        glides = (v != 0) & (glide > 1e-4) & (np.abs(f1 - f0) > 1e-3 * f0)
        slope = np.where(glides, (f1 - f0) / np.where(glides, glide, 1.0), 0.0)
        glide = np.where(glides, glide, 0.0)

        # Pressure follows the bubble's volume acceleration, so a ring has no net
        # impulse. A finite-length kick gives sin(wt + phase) minus a short transient
        # that starts the ring from zero; this phase makes the two integrate to zero.
        phase = np.arctan2(w, ONSET / w * (beta * beta + w * w) - beta)

        age = -rng.integers(0, block, m).astype(float)  # start somewhere in this block
        rows = np.column_stack((age, life, amp, beta, f0, slope, glide, gl, gr, phase))
        rows = rows[f0 < 0.47 * self.fs]
        self.voices[self.nv : self.nv + len(rows)] = rows
        self.nv += len(rows)

    def _render_voices(self, out):
        if self.nv == 0:
            return
        n = len(out)
        v = self.voices[: self.nv]
        # Single precision is ample (phases stay under ~1e3 rad) and twice as fast.
        f32 = np.float32
        t = ((v[:, AGE, None] + np.arange(n)) / self.fs).astype(f32)
        sounding = (t >= 0) & (t < v[:, LIFE, None].astype(f32))
        phase = (2 * np.pi * v[:, FREQ, None]).astype(f32) * t
        gliding = v[:, SLOPE] != 0
        if gliding.any():
            tg = np.minimum(t[gliding], v[gliding, GLIDE, None].astype(f32))
            bend = (2 * np.pi * v[gliding, SLOPE, None]).astype(f32)
            phase[gliding] += bend * (tg * t[gliding] - f32(0.5) * tg * tg)
        np.maximum(t, 0, out=t)
        start = v[:, PHASE, None].astype(f32)
        phase += start
        ring = np.sin(phase, out=phase)
        ring *= np.exp(-v[:, BETA, None].astype(f32) * t)
        ring -= np.sin(start) * np.exp((-2 * np.pi / ONSET * v[:, FREQ, None]).astype(f32) * t)
        ring *= sounding
        ring *= v[:, AMP, None].astype(f32)
        out[:, 0] += v[:, GAIN_L].astype(f32) @ ring
        out[:, 1] += v[:, GAIN_R].astype(f32) @ ring

        v[:, AGE] += n
        alive = v[:, AGE] < v[:, LIFE] * self.fs
        kept = int(alive.sum())
        self.voices[:kept] = v[alive]
        self.nv = kept

    def _noise_frame(self, births):
        """One overlap-add frame of Gaussian noise shaped to the summed spectrum of
        every bubble below the split. Left and right share noise in proportion to how
        much of each band's power comes from the same emitters."""
        self.ola[:HOP] = self.ola[HOP:]
        self.ola[HOP:] = 0
        cells = slice(self.first_cell, self.split)
        density = births[:, cells] * self.power[:, cells] / self.bw_c[cells]  # Pa^2/Hz
        if not density.any():
            return
        gl, gr = self.em[:, 2], self.em[:, 3]
        psd = np.zeros((3, CELLS))
        psd[0, cells] = (gl * gl) @ density
        psd[1, cells] = (gr * gr) @ density
        psd[2, cells] = (gl * gr) @ density
        i, frac = self.bin_cell, self.bin_frac
        sl, sr, sx = psd[:, i] + frac * (psd[:, i + 1] - psd[:, i])

        scale = self.fs / (2 * NFFT)
        both = (sl > 0) & (sr > 0)
        rho = np.where(both, np.minimum(1, sx / np.sqrt(np.where(both, sl * sr, 1))), 0)
        z = self.rng.standard_normal((4, len(i))) * np.sqrt(0.5)
        z1 = z[0] + 1j * z[1]
        z2 = z[2] + 1j * z[3]
        spec = np.zeros((2, NFFT // 2 + 1), dtype=complex)
        spec[0, self.bins] = np.sqrt(sl * scale) * z1
        spec[1, self.bins] = np.sqrt(sr * scale) * (rho * z1 + np.sqrt(1 - rho * rho) * z2)
        frame = np.fft.irfft(spec, NFFT, axis=1) * NFFT
        self.ola += (frame * self.window).T

    def process(self, n):
        """Return the next n samples as an (n, 2) array, in pascals at the listener."""
        out = np.zeros((n, 2))
        if len(self._keys) == 0:
            return out
        # Short internal blocks: most rings last a few milliseconds, and a voice costs
        # a full block of samples however briefly it sounds.
        for start in range(0, n, SUB_BLOCK):
            self._block(out[start : start + SUB_BLOCK])
        return out

    def _block(self, out):
        n = len(out)
        self.flux += (self.flux_target - self.flux) * (1 - np.exp(-n / (self.fs * FLUX_TAU)))
        rate = self.flux / self.mean_volume
        births = rate[:, None] * self.share  # bubbles per second, emitter x cell
        self._update_split(births)
        voiced = births[:, self.split :].sum(axis=1)
        self.bubble_rate = float(rate.sum())
        self.voice_rate = float(voiced.sum())

        if self.split < CELLS:
            self._spawn(self.rng.poisson(voiced * n / self.fs), n)
        self._render_voices(out)

        i = 0
        while i < n:
            if self.hop_pos == HOP:
                self._noise_frame(births)
                self.hop_pos = 0
            run = min(n - i, HOP - self.hop_pos)
            out[i : i + run] += self.ola[self.hop_pos : self.hop_pos + run]
            i += run
            self.hop_pos += run

    @property
    def split_radius(self):
        """Radius above which bubbles are individual voices; inf if none are."""
        return self.edges[self.split] if self.split < CELLS else np.inf
