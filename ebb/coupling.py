"""Turn the state of the fluid sim into what the synth hears.

Two routes, matching the synth's two kinds of input:

  emitters  air the sim cannot resolve, entrained where the surface churns. Summed over
            fixed stretches of the stream; each stretch is one emitter.
  bubbles   air pockets the sim does resolve. When water closes over one, it rings
            once at the pitch its size implies.
"""

import numpy as np
from scipy import ndimage

from .sim import AIR, FLUID, THICKNESS
from .synth import Emitter, Scene

POCKET_CORE = np.ones((2, 2), dtype=bool)  # thinner gaps are noise between particles
QUIET_FRAMES = 20
BUBBLE_RISE = 0.25  # m/s, terminal rise speed of millimetre-to-centimetre bubbles
# A trapped tube of air breaks up into bubbles about nine tube-radii apart
# (Rayleigh-Plateau), each roughly as wide as the tube.
BREAKUP_SPACING = 9.0


def _steps(value, step):
    return np.round(value / step) * step


class Coupling:
    def __init__(self, river, distance=1.5, height=1.0, eps=0.02):
        self.river = river
        # The listener: along the stream from the middle of the slice, toward the
        # viewer from the slice, and above the water. Metres.
        self.along = 0.0
        self.distance = distance
        self.height = height
        self.eps = eps  # fractional radius excitation of a new bubble
        # Largest bubble radius on each route, m. Fine bubbles are ones the sim cannot
        # resolve; pocket bubbles larger than a few centimetres would in reality wobble
        # apart before ringing as one. These two set how deep the stream can sound:
        # 15 mm rings near 220 Hz and 30 mm near 110 Hz.
        self.fine_cap = 0.015
        self.pocket_cap = 0.03
        self.rng = np.random.default_rng(11)
        self._age = np.zeros((river.nx, river.nz), dtype=int)  # frames each pocket cell has been sealed
        self._quiet = np.zeros((river.nx, river.nz), dtype=int)  # frames until a spot may ring again
        self.air_flux = 0.0  # m^3/s over the whole slice, for display
        self.water = np.zeros(river.bins)  # depth of water in each stretch of stream, m
        self.pockets = 0  # pockets closed in the last update

    def update(self):
        """Call once per display frame. Returns (Scene, bubbles); bubbles is None or a
        dict of arrays for BubbleSynth.add_bubbles."""
        self.kind = self.river.cells()  # kept for whoever else needs this frame's grid
        return self._scene(self.kind), self._pockets(self.kind)

    def _scene(self, kind):
        river = self.river
        air, dissipation, sink = river.read_bins()
        self.air_flux = float(air.sum())
        columns = (kind == FLUID).sum(axis=1) * river.dx  # water depth per column, m
        water = self.water = columns.reshape(river.bins, -1).mean(axis=1)

        # Rounded so that a stretch's settings repeat from frame to frame and the synth
        # can reuse its tables; flux is the only thing that changes continuously.
        dissipation = 2.0 ** _steps(np.log2(np.clip(dissipation, 0.1, 300)), 1)
        reach = np.clip(_steps(0.5 * water, 0.02), 0.02, 0.32)
        rise = np.clip(_steps(BUBBLE_RISE + sink, 0.1), -0.3, 0.5)
        centre = (np.arange(river.bins) + 0.5) * river.length / river.bins - river.length / 2
        emitters = tuple(
            Emitter(
                x=float(centre[b]),
                y=self.distance,
                flux=float(air[b]),
                dissipation=float(dissipation[b]) if air[b] > 0 else 1.0,
                a_max=self.fine_cap,
                depth_min=1e-3,
                depth_max=float(reach[b]),
                rise=float(rise[b]) if air[b] > 0 else BUBBLE_RISE,
                eps=self.eps,
            )
            for b in range(river.bins)
        )
        return Scene(listener=(self.along, 0.0, self.height), emitters=emitters)

    def _pockets(self, kind):
        river = self.river
        self.pockets = 0
        labels, count = ndimage.label(kind == AIR)
        sky = np.zeros(count + 1, dtype=bool)
        sky[labels[:, river.nz - 2]] = True
        sky[0] = True  # not air at all
        enclosed = ndimage.binary_opening(~sky[labels], structure=POCKET_CORE)

        # Ring a pocket once, on the second frame it has been sealed (a gap that lasts
        # one frame is noise), and then leave that spot quiet for a moment: the sim has
        # no air in it, so a sealed pocket flickers as particles fill it in.
        older = ndimage.grey_dilation(self._age, size=(5, 5))
        self._quiet = np.maximum(self._quiet - 1, 0)
        labels, count = ndimage.label(enclosed)
        if count == 0:
            self._age[:] = 0
            return None
        index = np.arange(1, count + 1)
        age = 1 + ndimage.maximum(older, labels, index).astype(int)
        quiet = ndimage.maximum(self._quiet, labels, index)
        self._age = np.concatenate(([0], age))[labels]
        size = np.bincount(labels.ravel(), minlength=count + 1)
        new = index[(age == 2) & (quiet == 0)]
        if len(new) == 0:
            return None
        self._quiet[ndimage.binary_dilation(np.isin(labels, new), iterations=4)] = QUIET_FRAMES

        centres = np.array(ndimage.center_of_mass(enclosed, labels, new)) + 0.5  # cells
        x, radius, depth, delay = [], [], [], []
        for (ci, cj), cells in zip(centres, size[new]):
            tube = min(np.sqrt(cells * river.dx**2 / np.pi), self.pocket_cap)
            n = max(1, round(THICKNESS / (BREAKUP_SPACING * tube)))
            wet = np.flatnonzero(kind[int(ci)] == FLUID)
            surface = (wet[-1] + 1) if len(wet) else cj
            x += [ci * river.dx - river.length / 2] * n
            radius += list(tube * self.rng.uniform(0.7, 1.1, n))
            depth += [max((surface - cj) * river.dx, tube)] * n
            delay += list(self.rng.uniform(0, 0.03, n))
        self.pockets = len(new)
        return dict(
            x=np.array(x), y=self.distance, radius=np.array(radius), depth=np.array(depth),
            eps=self.eps, rise=BUBBLE_RISE, delay=np.array(delay),
        )
