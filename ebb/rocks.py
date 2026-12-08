"""The rocks in the stream: free-form shapes painted onto the sim's grid.

Each rock owns its shape as a small array of how much material is left in each cell,
so it can be dragged, worn away, and (later) moved by the water as a body of its own.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

# x, height of the centre above the bed, radius; metres
DEFAULT_ROCKS = [(0.45, -0.01, 0.06), (1.15, 0.0, 0.05), (1.6, -0.01, 0.04)]


@dataclass
class Rock:
    material: np.ndarray  # (columns, rows); a cell is rock while its value is above 0
    column: int  # grid column of the array's left edge
    lift: int  # rows from the bed, under the rock's middle, up to the array's bottom edge

    @property
    def shape(self):
        return self.material > 0


class Rocks:
    def __init__(self, river):
        self.river = river
        self.rocks = []
        self._stroke = None  # the shape being painted, on the whole grid
        self._last = None  # where the brush last was, in cells

    # ---- where things are ----

    def _bed_row(self, column):
        river = self.river
        return round(river.bed_height((column + 0.5) * river.dx) / river.dx)

    def _row(self, rock):
        """Grid row of the bottom edge of the rock's array."""
        return self._bed_row(rock.column + rock.material.shape[0] // 2) + rock.lift

    def _overlap(self, rock):
        """Slices pairing the part of the rock that is on the grid with its grid cells."""
        river = self.river
        w, h = rock.material.shape
        i0, j0 = rock.column, self._row(rock)
        a, b = max(i0, 0), min(i0 + w, river.nx)
        c, d = max(j0, 0), min(j0 + h, river.nz)
        if a >= b or c >= d:
            return None
        return (slice(a - i0, b - i0), slice(c - j0, d - j0)), (slice(a, b), slice(c, d))

    def mask(self):
        """Every rock, and the stroke in progress, as an (nx, nz) boolean array."""
        river = self.river
        mask = np.zeros((river.nx, river.nz), dtype=bool)
        for rock in self.rocks:
            overlap = self._overlap(rock)
            if overlap:
                local, grid = overlap
                mask[grid] |= rock.shape[local]
        if self._stroke is not None:
            mask |= self._stroke
        return mask

    def update(self):
        """Hand the current shapes to the sim."""
        self.river.set_rocks(self.mask())

    def rock_at(self, x, z):
        """Index of the rock covering the point (metres), or None."""
        i, j = int(x / self.river.dx), int(z / self.river.dx)
        for k in reversed(range(len(self.rocks))):
            rock = self.rocks[k]
            li, lj = i - rock.column, j - self._row(rock)
            w, h = rock.material.shape
            if 0 <= li < w and 0 <= lj < h and rock.material[li, lj] > 0:
                return k
        return None

    # ---- making and removing ----

    def _add(self, mask):
        """Turn a shape on the whole grid into a rock."""
        if not mask.any():
            return
        columns = np.flatnonzero(mask.any(axis=1))
        rows = np.flatnonzero(mask.any(axis=0))
        i0, i1, j0, j1 = columns[0], columns[-1] + 1, rows[0], rows[-1] + 1
        material = mask[i0:i1, j0:j1].astype(np.float32)
        self.rocks.append(Rock(material, int(i0), int(j0) - self._bed_row(i0 + (i1 - i0) // 2)))

    def _disc(self, x, z, radius):
        river = self.river
        i, j = np.meshgrid(np.arange(river.nx), np.arange(river.nz), indexing="ij")
        return np.hypot((i + 0.5) * river.dx - x, (j + 0.5) * river.dx - z) < max(radius, river.dx)

    def add_circle(self, x, lift, radius):
        """A round rock whose centre is `lift` metres above the bed."""
        self._add(self._disc(x, self.river.bed_height(x) + lift, radius))
        self.update()

    def set_circles(self, circles):
        self.rocks = []
        for x, lift, radius in circles:
            self._add(self._disc(x, self.river.bed_height(x) + lift, radius))
        self.update()

    def paint(self, x, z, radius):
        """Drag the brush to (x, z). Starts a new stroke if none is in progress."""
        if self._stroke is None:
            self._stroke = np.zeros((self.river.nx, self.river.nz), dtype=bool)
            self._last = (x, z)
        x0, z0 = self._last
        steps = max(1, int(np.hypot(x - x0, z - z0) / (0.5 * radius)))
        for t in np.linspace(0, 1, steps + 1)[1:] if steps > 1 else [1.0]:
            self._stroke |= self._disc(x0 + t * (x - x0), z0 + t * (z - z0), radius)
        self._last = (x, z)
        self.update()

    @property
    def painting(self):
        return self._stroke is not None

    def finish_stroke(self):
        """Lift the brush: the stroke becomes a rock, with any outline filled in."""
        if self._stroke is not None:
            self._add(ndimage.binary_fill_holes(self._stroke))
            self._stroke = None
            self.update()

    def move(self, k, column, row):
        """Put rock k's bottom-left corner at the given grid cell."""
        rock = self.rocks[k]
        w, h = rock.material.shape
        column = int(np.clip(column, 1 - w, self.river.nx - 1))
        lift = int(row) - self._bed_row(column + w // 2)
        if (column, lift) != (rock.column, rock.lift):
            rock.column, rock.lift = column, lift
            self.update()

    def corner(self, k):
        """Grid cell of rock k's bottom-left corner."""
        return self.rocks[k].column, self._row(self.rocks[k])

    def remove(self, k):
        del self.rocks[k]
        self.update()

    def clear(self):
        self.rocks = []
        self._stroke = None
        self.update()

    # ---- wearing away ----

    def wear(self, amount):
        """Take `amount` (an (nx, nz) array, in cells' worth of material) off the rocks.
        Cells that run out are gone; rocks that run out are removed."""
        changed = False
        for rock in self.rocks:
            overlap = self._overlap(rock)
            if overlap is None:
                continue
            local, grid = overlap
            before = rock.shape[local]
            rock.material[local] = np.maximum(rock.material[local] - amount[grid], 0)
            changed |= bool((before != rock.shape[local]).any())
        kept = [rock for rock in self.rocks if rock.shape.any()]
        if changed or len(kept) != len(self.rocks):
            self.rocks = kept
            self.update()

    def erode(self):
        """Apply the wear the water has done since the last call."""
        self.wear(self.river.read_wear())
