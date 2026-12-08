"""A side-on 2D slice of a stream: incompressible water as particles on a grid (FLIP).

Water enters on the left at a set speed, runs down a tilted bed under real gravity, and
leaves over the right-hand edge. Whatever leaves is let back in on the left, so the
amount of water stays fixed. SI units, so tempos and bubble sizes mean what they say.
"""

import math
import os

import numpy as np
import taichi as ti
from scipy import ndimage

AIR, FLUID, SOLID = 0, 1, 2
G = 9.81
RHO = 998.0
SIGMA = 0.0728
PPC = 4  # particles per cell at rest
FULL = 4 * PPC  # particles in a cell at which the inflow stops pushing more into it
CROWD = 6 * PPC  # particles a cell may hold; any more are taken away
MAX_BODIES = 32  # rocks
SWEEPS = 8  # pressure sweeps per kernel call
SOR = 1.7
BED_FRICTION = 0.04  # quadratic drag coefficient of a gravel bed (Manning n ~ 0.04)
DRIFT_TIME = 0.1  # s, how quickly over-packed cells are allowed to spread back out
RENDER_SCALE = 2  # image pixels per cell

# Sub-grid air entrainment (after Hirt 2003): where the churning of the surface, energy
# K_TURB * (dx * strain rate)^2 per unit mass, beats what gravity and surface tension can
# hold flat over one cell, the excess throws air in at C_AIR * area * sqrt(2 * excess).
# Both constants are tuned by ear, not measured.
K_TURB = 0.5
C_AIR = 0.005
THICKNESS = 0.3  # m, how far the slice extends toward the viewer

# Erosion is a time-lapse: at a rate of 1, water passing at 1 m/s wears away one cell of
# rock in this many seconds. Wear goes as speed squared, like the drag on the surface.
ERODE_TIME = 3.0

_started = False


def start(arch=None):
    """Initialise Taichi once. arch: 'gpu' (default) or 'cpu'; EBB_ARCH overrides."""
    global _started
    if not _started:
        name = arch or os.environ.get("EBB_ARCH", "gpu")
        ti.init(arch=getattr(ti, name), default_fp=ti.f32, log_level=ti.WARN)
        _started = True


@ti.data_oriented
class River:
    def __init__(self, length=2.0, height=0.5, headroom=0.125, dx=0.00625, bins=16, arch=None,
                 max_height=None):
        start(arch)
        self.dx = dx
        self.nx = 2 * round(length / dx / 2)
        # The slice you see and can put rocks in is `height` tall. Above it is unseen
        # headroom, so that water backed up behind a rock always has a way over it.
        # The picture can be made taller later, up to `max_height`; see set_view.
        self.max_view_nz = round(max(height, max_height or 0.0) / dx)
        self.view_nz = round(height / dx)
        self.nz = self.max_view_nz + round(headroom / dx)
        self.length = self.nx * dx
        self.view_height = self.view_nz * dx
        self.height = self.nz * dx
        self.base = 2 * dx  # bed height at the downstream end
        self.bins = bins
        self.bin_cells = self.nx // bins
        nx, nz = self.nx, self.nz
        self.capacity = nx * nz * PPC  # enough to flood the lot

        self.px = ti.Vector.field(2, float, self.capacity)
        self.pv = ti.Vector.field(2, float, self.capacity)
        self.alive = ti.field(int, self.capacity)
        self.spawned = ti.field(int, ())
        self.crowd = ti.field(int, (nx, nz))  # particles in each cell
        # Staggered grid: u on the left face of each cell (plus the outflow face at the
        # far right), w on the bottom face.
        self.u = ti.field(float, (nx + 1, nz))
        self.w = ti.field(float, (nx, nz + 1))
        self.u_old = ti.field(float, (nx + 1, nz))
        self.w_old = ti.field(float, (nx, nz + 1))
        self.u_wt = ti.field(float, (nx + 1, nz))
        self.w_wt = ti.field(float, (nx, nz + 1))
        self.kind = ti.field(int, (nx, nz))
        self.open = ti.field(int, (nx, nz))  # 0 where solid
        self.density = ti.field(float, (nx, nz))  # particles per cell, smoothed
        self.p = ti.field(float, (nx, nz))  # pressure * dt / (rho dx), m/s
        self.air = ti.field(float, (nx, nz))  # entrained air this step, m^3/s
        # Above 0: a cell of rock number (value - 1). Below 0: open, with rock number
        # (-value - 1) the nearest. 0: no rock anywhere near.
        self.rock = ti.field(int, (nx, nz))
        # How each rock is moving: x, z of its centre, its velocity, its spin (rad/s).
        self.body = ti.field(float, (MAX_BODIES, 5))
        # The water's push on each rock, summed over steps: force x, z and torque, per
        # metre of the slice's thickness. Buoyancy is left out; see Rocks.
        self.body_push = ti.field(float, (MAX_BODIES, 3))
        self.column_top = ti.field(int, nx)  # highest water cell in each column
        self.rock_distance = ti.field(float, (nx, nz))  # m to the rock surface, negative inside
        self.wear = ti.field(float, (nx, nz))  # cells' worth of rock worn off since last read
        # Per stretch of stream, summed over the steps since the last read. Columns:
        # air (m^3), then dissipation (W/kg) and vertical water speed (m/s), both
        # weighted by air. One field, so reading it back is one trip to the GPU.
        self.bin_sums = ti.field(float, (bins, 3))
        self.bin_time = 0.0
        self.image = ti.Vector.field(3, float, (nx * RENDER_SCALE, self.max_view_nz * RENDER_SCALE))
        self.splat = ti.Vector.field(2, float, (nx * RENDER_SCALE, self.max_view_nz * RENDER_SCALE))

        self.grade = 0.02  # bed drop per metre run
        self.inflow_speed = 0.5  # m/s
        # The inflow is a pipe in the left wall: its bottom this far above the bed, and
        # this deep. With the speed, the depth sets how much water comes in.
        self.inflow_lift = 0.0  # m
        self.inflow_depth = 0.08  # m
        self._owed = 0.0  # fraction of a particle the inflow has yet to let in
        self.time = 0.0
        self.eroding = False
        self._rock_ids = np.zeros((nx, nz), dtype=np.int32)
        self.pushing = False  # whether to work out the water's push on the rocks
        self._pushes = 0  # steps summed in body_push
        self.erosion_rate = 1.0  # multiplies the wear; see ERODE_TIME
        self.rock_distance.fill(1.0)
        self.reset()

    # ---- setup ----

    def bed_height(self, x):
        """Height of the bed at x; it falls from left to right."""
        return self.base + self.grade * (self.length - x)

    @ti.func
    def _bed(self, x, grade):
        return self.base + grade * (self.length - x)

    def set_view(self, height):
        """Make the picture this tall, m, within what there is room for. Returns whether
        that changed it. Rocks are kept to the picture, so tell them: Rocks.reframe."""
        rows = min(max(round(height / self.dx), 8), self.max_view_nz)
        changed = rows != self.view_nz
        self.view_nz, self.view_height = rows, rows * self.dx
        return changed

    def reset(self):
        """Refill the channel with an even layer of water, as deep and as fast as the
        inflow."""
        dx = self.dx
        rows = self._rows()
        rng = np.random.default_rng(0)
        i, j, k = np.meshgrid(np.arange(self.nx), np.arange(rows), np.arange(PPC), indexing="ij")
        sub = np.stack([k % 2, k // 2], axis=-1) * 0.5 + rng.random(k.shape + (2,)) * 0.5
        pos = ((np.stack([i, j], axis=-1) + sub) * dx).reshape(-1, 2)[: self.capacity]
        pos[:, 1] += self.bed_height(pos[:, 0])
        n = len(pos)
        full = np.zeros((self.capacity, 2), dtype=np.float32)
        full[:n] = pos
        self.px.from_numpy(full)
        full[:] = 0
        full[:n, 0] = self.inflow_speed
        self.pv.from_numpy(full)
        alive = np.zeros(self.capacity, dtype=np.int32)
        alive[:n] = 1
        self.alive.from_numpy(alive)
        self.p.fill(0)
        self.time = 0.0
        self.bin_time = 0.0
        self._owed = 0.0
        self._build_solids(self.grade)
        self._clear_bins()

    def _rows(self):
        return max(1, round(self.inflow_depth / self.dx))

    def inflow(self):
        """Heights of the bottom and top of the inflow pipe, m. It stays between the bed
        and the top of the picture, and at least a cell deep."""
        ceiling = self.view_height - self.dx
        low = min(self.bed_height(0.0) + max(self.inflow_lift, 0.0), ceiling - self.dx)
        return low, min(max(low + self.inflow_depth, low + self.dx), ceiling)

    def set_inflow(self, low, high):
        """Put the pipe's bottom and top at these heights, as near as they can go."""
        bed = self.bed_height(0.0)
        self.inflow_lift = max(low - bed, 0.0)
        self.inflow_depth = max(high - bed - self.inflow_lift, self.dx)
        low, high = self.inflow()
        self.inflow_lift, self.inflow_depth = low - bed, high - low

    def set_rocks(self, ids):
        """ids: (nx, nz) integer array, 0 where there is no rock and k + 1 in the cells
        of rock k. (A boolean array works for a single rock.)"""
        ids = np.asarray(ids).astype(np.int32)
        self._rock_ids = ids
        mask = ids > 0
        if mask.any():
            outside, nearest = ndimage.distance_transform_edt(~mask, return_indices=True)
            # Inside a rock, the way out is toward open water, never down into the bed
            # it sits on, or water caught at its edge would be pressed underneath.
            i, j = np.meshgrid(np.arange(self.nx), np.arange(self.nz), indexing="ij")
            bed = (j + 0.5) * self.dx < self.bed_height((i + 0.5) * self.dx)
            inside = ndimage.distance_transform_edt(mask | bed)
            distance = np.where(mask, 0.5 - inside, outside - 0.5) * self.dx
            near = np.where(distance < 4 * self.dx, -ids[nearest[0], nearest[1]], 0)
            field = np.where(mask, ids, near)
        else:
            distance = np.ones(mask.shape)
            field = ids
        self.rock.from_numpy(field.astype(np.int32))
        self.rock_distance.from_numpy(np.minimum(distance, 4 * self.dx).astype(np.float32))
        self._build_solids(self.grade)

    def set_bodies(self, motion):
        """motion: (MAX_BODIES, 5) array of each rock's x, z, velocity x, z and spin."""
        self.body.from_numpy(np.asarray(motion, dtype=np.float32))

    @ti.func
    def _body_velocity(self, b, pos):
        """Velocity of the surface of rock b at a point."""
        spin = self.body[b, 4]
        return ti.Vector([
            self.body[b, 2] - spin * (pos.y - self.body[b, 1]),
            self.body[b, 3] + spin * (pos.x - self.body[b, 0]),
        ])

    @ti.func
    def _rock_at(self, i, j):
        """Number of the rock occupying a cell, or -1."""
        result = -1
        if i >= 0 and i < self.nx and j >= 0 and j < self.nz:
            result = max(self.rock[i, j], 0) - 1
        return result

    def set_grade(self, grade):
        """Tilt the bed."""
        self.grade = grade
        self.set_rocks(self._rock_ids)

    @ti.func
    def _to_rock(self, pos):
        """Distance from a point to the nearest rock surface (negative inside) and the
        direction away from it, as (distance, x, z)."""
        g = pos / self.dx - 0.5
        i = ti.math.clamp(int(ti.floor(g.x)), 0, self.nx - 2)
        j = ti.math.clamp(int(ti.floor(g.y)), 0, self.nz - 2)
        tx = ti.math.clamp(g.x - i, 0.0, 1.0)
        tz = ti.math.clamp(g.y - j, 0.0, 1.0)
        a, b = self.rock_distance[i, j], self.rock_distance[i + 1, j]
        c, d = self.rock_distance[i, j + 1], self.rock_distance[i + 1, j + 1]
        distance = (a * (1 - tx) + b * tx) * (1 - tz) + (c * (1 - tx) + d * tx) * tz
        away = ti.Vector([(b - a) * (1 - tz) + (d - c) * tz, (c - a) * (1 - tx) + (d - b) * tx])
        length = away.norm()
        away = away / length if length > 1e-9 else ti.Vector([0.0, 1.0])
        return ti.Vector([distance, away.x, away.y])

    @ti.kernel
    def _build_solids(self, grade: float):
        for i, j in self.open:
            centre = ti.Vector([i + 0.5, j + 0.5]) * self.dx
            solid = (
                centre.y < self._bed(centre.x, grade) or j >= self.nz - 1 or self.rock[i, j] > 0
            )
            self.open[i, j] = 0 if solid else 1

    @ti.kernel
    def _clear_bins(self):
        for I in ti.grouped(self.bin_sums):
            self.bin_sums[I] = 0.0

    # ---- boundaries: a wall on the left, open air past the right-hand edge ----

    @ti.func
    def _open_at(self, i, j):
        result = 1
        if i < 0:
            result = 0
        elif i < self.nx:
            result = self.open[i, j]
        return result

    @ti.func
    def _fluid_at(self, i, j):
        result = False
        if i >= 0 and i < self.nx:
            result = self.kind[i, j] == FLUID
        return result

    # ---- one step ----

    @ti.kernel
    def _let_in(self, need: int, width: float, bottom: float, top: float, speed: float,
                grade: float):
        """Add up to `need` particles in the strip of the given width that the inflow has
        just pushed clear of the left wall. None go in where a rock covers the pipe or
        the water in front of it has nowhere to go."""
        self.spawned[None] = 0
        for q in range(self.capacity):  # kept at the top level so it runs in parallel
            if self.alive[q] == 0:
                if ti.atomic_add(self.spawned[None], 1) < need:
                    z = bottom + ti.random() * (top - bottom)
                    j = ti.math.clamp(int(z / self.dx), 0, self.nz - 2)
                    if self.open[0, j] == 0 and self.open[0, j + 1] == 1 and z >= self._bed(0.0, grade):
                        # Just above the bed's line, but in a cell the grid counts as bed.
                        j += 1
                        z = (j + ti.random() * 0.5) * self.dx
                    if self.open[0, j] == 1 and self.crowd[0, j] < FULL:
                        self.px[q] = ti.Vector([ti.random() * width, z])
                        self.pv[q] = ti.Vector([speed, 0.0])
                        self.alive[q] = 1

    @ti.kernel
    def _to_grid(self, dt: float, inflow_speed: float, inflow_bottom: float, inflow_top: float):
        nx, nz = self.nx, self.nz
        for I in ti.grouped(self.kind):
            self.density[I] = 0.0
            self.crowd[I] = 0
            self.kind[I] = AIR if self.open[I] == 1 else SOLID
        for I in ti.grouped(self.u):
            self.u[I] = 0.0
            self.u_wt[I] = 0.0
        for I in ti.grouped(self.w):
            self.w[I] = 0.0
            self.w_wt[I] = 0.0
        for q in range(self.capacity):
            if self.alive[q] == 0:
                continue
            x = self.px[q] / self.dx
            v = self.pv[q]
            ci = ti.math.clamp(int(ti.floor(x.x)), 0, nx - 1)
            cj = ti.math.clamp(int(ti.floor(x.y)), 0, nz - 1)
            self.crowd[ci, cj] += 1
            if self.open[ci, cj] == 1:
                self.kind[ci, cj] = FLUID
            # u lives at (i, j + 1/2), w at (i + 1/2, j), density at (i + 1/2, j + 1/2).
            ui, uj = int(ti.floor(x.x)), int(ti.floor(x.y - 0.5))
            wi, wj = int(ti.floor(x.x - 0.5)), int(ti.floor(x.y))
            for a, b in ti.static(ti.ndrange(2, 2)):
                tx, tz = x.x - ui, x.y - 0.5 - uj
                wt = (tx if a else 1 - tx) * (tz if b else 1 - tz)
                i, j = ti.math.clamp(ui + a, 0, nx), ti.math.clamp(uj + b, 0, nz - 1)
                self.u[i, j] += wt * v.x
                self.u_wt[i, j] += wt

                tx, tz = x.x - 0.5 - wi, x.y - wj
                wt = (tx if a else 1 - tx) * (tz if b else 1 - tz)
                i, j = ti.math.clamp(wi + a, 0, nx - 1), ti.math.clamp(wj + b, 0, nz)
                self.w[i, j] += wt * v.y
                self.w_wt[i, j] += wt

                tx, tz = x.x - 0.5 - wi, x.y - 0.5 - uj
                wt = (tx if a else 1 - tx) * (tz if b else 1 - tz)
                i, j = ti.math.clamp(wi + a, 0, nx - 1), ti.math.clamp(uj + b, 0, nz - 1)
                self.density[i, j] += wt

        for i, j in self.u:
            value = 0.0
            before = 0.0
            if i == 0:
                # The inflow: the part of the left wall, between the pipe's bottom and
                # top, that pushes water in at a fixed speed. The rest is plain wall, and
                # so is the pipe where the cell in front of it is already packed full:
                # water cannot be pushed into a space it has no way out of.
                low = (inflow_bottom - j * self.dx) / self.dx
                high = (inflow_top - j * self.dx) / self.dx
                covered = ti.math.clamp(high, 0.0, 1.0) - ti.math.clamp(low, 0.0, 1.0)
                if self.open[0, j] == 1 and self.crowd[0, j] < FULL:
                    value = inflow_speed * covered
                    before = value
            elif self._rock_at(i - 1, j) >= 0 or self._rock_at(i, j) >= 0:
                # The face of a rock moves with the rock.
                b = max(self._rock_at(i - 1, j), self._rock_at(i, j))
                value = self._body_velocity(b, ti.Vector([i, j + 0.5]) * self.dx).x
                before = value
            elif self._open_at(i - 1, j) == 1 and self._open_at(i, j) == 1 and self.u_wt[i, j] > 0:
                before = self.u[i, j] / self.u_wt[i, j]
                value = before
                if self._open_at(i - 1, j - 1) == 0 or self._open_at(i, j - 1) == 0:
                    value /= 1 + dt * BED_FRICTION * abs(value) / self.dx
            self.u[i, j] = value
            self.u_old[i, j] = before
        for i, j in self.w:
            solid = j == 0 or j >= nz
            if not solid:
                solid = self.open[i, j] == 0 or self.open[i, j - 1] == 0
            if j > 0 and j < nz and (self._rock_at(i, j - 1) >= 0 or self._rock_at(i, j) >= 0):
                b = max(self._rock_at(i, j - 1), self._rock_at(i, j))
                value = self._body_velocity(b, ti.Vector([i + 0.5, j]) * self.dx).y
                self.w[i, j] = value
                self.w_old[i, j] = value
            elif solid or self.w_wt[i, j] == 0:
                self.w[i, j] = 0.0
                self.w_old[i, j] = 0.0
            else:
                value = self.w[i, j] / self.w_wt[i, j]
                self.w_old[i, j] = value
                self.w[i, j] = value - dt * G
        for I in ti.grouped(self.p):
            if self.kind[I] != FLUID:
                self.p[I] = 0.0

    @ti.func
    def _relax(self, i, j):
        neighbours = (
            self._open_at(i - 1, j) + self._open_at(i + 1, j)
            + self.open[i, j - 1] + self.open[i, j + 1]
        )
        if neighbours > 0:
            div = self.u[i + 1, j] - self.u[i, j] + self.w[i, j + 1] - self.w[i, j]
            crowding = ti.math.clamp(self.density[i, j] / PPC - 1, 0.0, 1.0)
            div -= crowding * self.dx / DRIFT_TIME
            total = 0.0
            if self._fluid_at(i - 1, j):
                total += self.p[i - 1, j]
            if self._fluid_at(i + 1, j):
                total += self.p[i + 1, j]
            if self.kind[i, j - 1] == FLUID:
                total += self.p[i, j - 1]
            if self.kind[i, j + 1] == FLUID:
                total += self.p[i, j + 1]
            self.p[i, j] += SOR * ((total - div) / neighbours - self.p[i, j])

    @ti.kernel
    def _pressure(self):
        for _ in ti.static(range(SWEEPS)):
            for i, j in self.p:
                if (i + j) % 2 == 0 and self.kind[i, j] == FLUID:
                    self._relax(i, j)
            for i, j in self.p:
                if (i + j) % 2 == 1 and self.kind[i, j] == FLUID:
                    self._relax(i, j)

    @ti.kernel
    def _project(self):
        nx = self.nx
        for i, j in self.u:
            if i == nx:
                if self.kind[nx - 1, j] == FLUID:
                    self.u[i, j] += self.p[nx - 1, j]  # zero pressure outside
            elif i > 0:
                wet = self.kind[i, j] == FLUID or self.kind[i - 1, j] == FLUID
                if wet and self.open[i, j] == 1 and self.open[i - 1, j] == 1:
                    self.u[i, j] -= self.p[i, j] - self.p[i - 1, j]
        for i, j in self.w:
            if j > 0 and j < self.nz:
                wet = self.kind[i, j] == FLUID or self.kind[i, j - 1] == FLUID
                if wet and self.open[i, j] == 1 and self.open[i, j - 1] == 1:
                    self.w[i, j] -= self.p[i, j] - self.p[i, j - 1]

    @ti.kernel
    def _to_particles(self, dt: float, flip: float, grade: float):
        nx, nz = self.nx, self.nz
        radius = 0.25 * self.dx
        lid = (nz - 1) * self.dx - radius
        bed_normal = ti.Vector([grade, 1.0]).normalized()
        for q in range(self.capacity):
            if self.alive[q] == 0:
                continue
            x = self.px[q] / self.dx
            ui, uj = int(ti.floor(x.x)), int(ti.floor(x.y - 0.5))
            wi, wj = int(ti.floor(x.x - 0.5)), int(ti.floor(x.y))
            new = ti.Vector([0.0, 0.0])
            change = ti.Vector([0.0, 0.0])
            for a, b in ti.static(ti.ndrange(2, 2)):
                tx, tz = x.x - ui, x.y - 0.5 - uj
                wt = (tx if a else 1 - tx) * (tz if b else 1 - tz)
                i, j = ti.math.clamp(ui + a, 0, nx), ti.math.clamp(uj + b, 0, nz - 1)
                new.x += wt * self.u[i, j]
                change.x += wt * (self.u[i, j] - self.u_old[i, j])

                tx, tz = x.x - 0.5 - wi, x.y - wj
                wt = (tx if a else 1 - tx) * (tz if b else 1 - tz)
                i, j = ti.math.clamp(wi + a, 0, nx - 1), ti.math.clamp(wj + b, 0, nz)
                new.y += wt * self.w[i, j]
                change.y += wt * (self.w[i, j] - self.w_old[i, j])
            v = flip * (self.pv[q] + change) + (1 - flip) * new
            pos = self.px[q] + dt * v

            # Particles driven into a corner can bunch up without limit, all in one
            # spot, which adds nothing but work. Thin a crowded cell back down.
            ci = ti.math.clamp(int(x.x), 0, nx - 1)
            cj = ti.math.clamp(int(x.y), 0, nz - 1)
            if self.crowd[ci, cj] > CROWD and ti.random() * self.crowd[ci, cj] > CROWD:
                self.alive[q] = 0
                continue

            if pos.x >= self.length:  # over the edge and gone
                self.alive[q] = 0
                continue
            if pos.x < 0:
                pos.x = 0.0
                v.x = max(v.x, 0.0)
            near = self._to_rock(pos)
            if near.x < radius:
                normal = ti.Vector([near.y, near.z])
                pos += normal * (radius - near.x)
                # Bounce off the rock as it moves, not as if it were still.
                ri = ti.math.clamp(int(pos.x / self.dx), 0, nx - 1)
                rj = ti.math.clamp(int(pos.y / self.dx), 0, nz - 1)
                b = abs(self.rock[ri, rj]) - 1
                surface = ti.Vector([0.0, 0.0])
                if b >= 0:
                    surface = self._body_velocity(b, pos)
                relative = v - surface
                v = surface + relative - normal * min(relative.dot(normal), 0.0)
            # Water rests on the bed's line, or on the top of the grid's bed cells where
            # those stand a little above it: a particle inside a bed cell would be stuck.
            column = ti.math.clamp(int(pos.x / self.dx), 0, nx - 1)
            bed_rows = ti.ceil(self._bed((column + 0.5) * self.dx, grade) / self.dx - 0.5)
            floor = max(self._bed(pos.x, grade), bed_rows * self.dx) + radius
            if pos.y < floor:
                pos.y = floor
                v -= bed_normal * min(v.dot(bed_normal), 0.0)
            if pos.y > lid:
                pos.y = lid
                v.y = min(v.y, 0.0)
            self.px[q] = pos
            self.pv[q] = v

    @ti.func
    def _centre_velocity(self, i, j):
        return ti.Vector(
            [0.5 * (self.u[i, j] + self.u[i + 1, j]), 0.5 * (self.w[i, j] + self.w[i, j + 1])]
        )

    @ti.func
    def _gradient(self, lo, here, hi, has_lo, has_hi):
        """Difference across water cells only; velocities in air mean nothing."""
        g = ti.Vector([0.0, 0.0])
        if has_lo and has_hi:
            g = (hi - lo) / (2 * self.dx)
        elif has_hi:
            g = (hi - here) / self.dx
        elif has_lo:
            g = (here - lo) / self.dx
        return g

    @ti.func
    def _is_sky(self, i, j):
        return self.kind[i, j] == AIR and self.density[i, j] < 0.25 * PPC

    @ti.kernel
    def _entrain(self, dt: float):
        dx = self.dx
        hold = G * dx + SIGMA / (RHO * dx)  # what keeps the surface flat, m^2/s^2
        for i, j in self.kind:
            self.air[i, j] = 0.0
            # The first and last columns are the inflow and the edge, not stream.
            if self.kind[i, j] != FLUID or i < 1 or i > self.nx - 2 or j < 1 or j > self.nz - 2:
                continue
            # Only the real free surface counts: not a stray gap between particles deep
            # in the water, and not a film of water sliding over a rock.
            at_surface = (
                self._is_sky(i - 1, j) or self._is_sky(i + 1, j)
                or self._is_sky(i, j + 1) or self._is_sky(i, j - 1)
            )
            on_solid = (
                self.kind[i - 1, j] == SOLID or self.kind[i + 1, j] == SOLID
                or self.kind[i, j - 1] == SOLID
            )
            if not at_surface or on_solid:
                continue
            here = self._centre_velocity(i, j)
            ddx = self._gradient(
                self._centre_velocity(i - 1, j), here, self._centre_velocity(i + 1, j),
                self.kind[i - 1, j] == FLUID, self.kind[i + 1, j] == FLUID,
            )
            ddz = self._gradient(
                self._centre_velocity(i, j - 1), here, self._centre_velocity(i, j + 1),
                self.kind[i, j - 1] == FLUID, self.kind[i, j + 1] == FLUID,
            )
            strain2 = 2 * (ddx.x**2 + ddz.y**2) + (ddz.x + ddx.y) ** 2
            energy = K_TURB * dx * dx * strain2
            if energy > hold:
                flux = C_AIR * dx * THICKNESS * ti.sqrt(2 * (energy - hold))
                self.air[i, j] = flux
                b = i // self.bin_cells
                self.bin_sums[b, 0] += flux * dt
                self.bin_sums[b, 1] += flux * dt * energy**1.5 / dx
                self.bin_sums[b, 2] += flux * dt * here.y

    @ti.kernel
    def _erode(self, dt: float, rate: float):
        for i, j in self.rock:
            if self.rock[i, j] > 0 and i > 0 and i < self.nx - 1 and j > 0 and j < self.nz - 1:
                fastest = 0.0
                for di, dj in ti.static(((-1, 0), (1, 0), (0, -1), (0, 1))):
                    if self.kind[i + di, j + dj] == FLUID:
                        fastest = max(fastest, self._centre_velocity(i + di, j + dj).norm())
                self.wear[i, j] += dt * rate * fastest * fastest / ERODE_TIME

    @ti.kernel
    def _push(self, dt: float):
        """Add up the water's push on each rock from the pressure on its wetted faces.
        On top and bottom faces the weight of the water above is left out, because
        buoyancy is handled apart (see Rocks); on side faces it is kept, so water
        standing higher on one side of a rock than the other pushes it along."""
        for i in range(self.nx):
            self.column_top[i] = -1
        for i, j in self.kind:
            if self.kind[i, j] == FLUID:
                ti.atomic_max(self.column_top[i], j)
        to_pascals = RHO * self.dx / dt
        for i, j in self.rock:
            if self.rock[i, j] > 0 and i > 0 and i < self.nx - 1 and j > 0 and j < self.nz - 1:
                b = self.rock[i, j] - 1
                centre = ti.Vector([self.body[b, 0], self.body[b, 1]])
                for di, dj in ti.static(((-1, 0), (1, 0), (0, -1), (0, 1))):
                    if self.kind[i + di, j + dj] == FLUID:
                        depth = (self.column_top[i + di] - (j + dj) + 0.5) * self.dx
                        pressure = self.p[i + di, j + dj] * to_pascals
                        if dj != 0:
                            pressure -= RHO * G * depth
                        force = -pressure * self.dx * ti.Vector([di, dj])
                        arm = ti.Vector([i + 0.5 + 0.5 * di, j + 0.5 + 0.5 * dj]) * self.dx - centre
                        self.body_push[b, 0] += force.x
                        self.body_push[b, 1] += force.y
                        self.body_push[b, 2] += arm.x * force.y - arm.y * force.x

    def step(self, dt, flip=0.95, pressure_calls=4):
        # The inflow is a stretch of the left wall, from the bed up, that pushes water in
        # at a set speed however much is already in the channel. Each step it clears a
        # strip `width` wide, and that strip is filled with new water.
        width = self.inflow_speed * dt
        bottom, top = self.inflow()
        self._owed += PPC * width * (top - bottom) / self.dx**2
        need = int(self._owed)
        self._owed -= need
        if need > 0:
            self._let_in(need, width, bottom, top, self.inflow_speed, self.grade)
        self._to_grid(dt, self.inflow_speed, bottom, top)
        for _ in range(pressure_calls):
            self._pressure()
        self._project()
        self._entrain(dt)
        if self.eroding:
            self._erode(dt, self.erosion_rate)
        if self.pushing:
            self._push(dt)
            self._pushes += 1
        self._to_particles(dt, flip, self.grade)
        self.time += dt
        self.bin_time += dt

    # ---- reading the state ----

    def read_bins(self):
        """Average entrainment per stretch of stream since the last call.

        Returns (air flux m^3/s, dissipation W/kg, vertical water speed m/s), each an
        array of length `bins`; the last two are averages weighted by air flux.
        """
        air, dissipation, sink = self.bin_sums.to_numpy().T
        weight = np.maximum(air, 1e-30)
        elapsed = max(self.bin_time, 1e-9)
        self._clear_bins()
        self.bin_time = 0.0
        return air / elapsed, dissipation / weight, sink / weight

    def read_rock_forces(self):
        """The water's push on each rock, averaged over the steps since the last call:
        (MAX_BODIES, 3) of force x, z (N) and torque (N m) per metre of thickness."""
        if self._pushes == 0:
            return np.zeros((MAX_BODIES, 3))
        push = self.body_push.to_numpy() / self._pushes
        self.body_push.fill(0)
        self._pushes = 0
        return push

    def read_wear(self):
        """Rock worn off each cell since the last call, in cells' worth, as (nx, nz)."""
        wear = self.wear.to_numpy()
        self.wear.fill(0)
        return wear

    def cells(self):
        """Cell kinds as an (nx, nz) array of AIR / FLUID / SOLID."""
        return self.kind.to_numpy()

    def particles(self):
        """Positions and velocities of the water particles, each (n, 2)."""
        alive = self.alive.to_numpy() == 1
        return self.px.to_numpy()[alive], self.pv.to_numpy()[alive]

    @ti.kernel
    def _draw(self, air_white: float, grade: float, rows: int):
        s = RENDER_SCALE
        for I in ti.grouped(self.splat):
            self.splat[I] = ti.Vector([0.0, 0.0])
        for q in range(self.capacity):
            if self.alive[q] == 1:
                pix = int(self.px[q] / self.dx * s)
                pix.x = ti.math.clamp(pix.x, 0, self.nx * s - 1)
                pix.y = ti.math.clamp(pix.y, 0, rows * s - 1)
                self.splat[pix] += ti.Vector([1.0, self.pv[q].norm()])
        for x, y in self.image:
            if y >= rows * s:
                continue
            i, j = x // s, y // s
            at = ti.Vector([x + 0.5, y + 0.5]) * self.dx / s
            sky = ti.Vector([0.07, 0.08, 0.10]) + 0.05 * y / (rows * s)
            colour = sky
            total = ti.Vector([0.0, 0.0])
            for a, b in ti.static(ti.ndrange((-1, 2), (-1, 2))):
                xa = ti.math.clamp(x + a, 0, self.nx * s - 1)
                yb = ti.math.clamp(y + b, 0, rows * s - 1)
                total += self.splat[xa, yb]
            if total.x > 0:
                speed = total.y / total.x
                t = ti.math.clamp(speed / 2.0, 0.0, 1.0)
                water = ti.Vector([0.10, 0.32, 0.55]) * (1 - t) + ti.Vector([0.55, 0.80, 0.92]) * t
                foam = ti.math.clamp(self.air[i, j] / air_white, 0.0, 1.0)
                water = water * (1 - foam) + ti.Vector([1.0, 1.0, 1.0]) * foam
                cover = ti.math.clamp(total.x / (0.5 * PPC), 0.0, 1.0)
                colour = sky * (1 - cover) + water * cover
            if self._to_rock(at).x < 0:
                colour = ti.Vector([0.30, 0.29, 0.27])
            if at.y < self._bed(at.x, grade):
                colour = ti.Vector([0.16, 0.15, 0.14])
            self.image[x, y] = colour

    def draw(self):
        """The slice as an (rows, columns, 3) float image, top row first. Faster water
        is paler; white marks where air is being entrained."""
        self._draw(C_AIR * self.dx * THICKNESS * 0.5, self.grade, self.view_nz)
        image = self.image.to_numpy()[:, : self.view_nz * RENDER_SCALE]
        return np.ascontiguousarray(image.transpose(1, 0, 2)[::-1])

    def water_volume_cells(self):
        return int((self.cells() == FLUID).sum())

    def mean_speed(self):
        """Mean downstream speed of the water, m/s."""
        _, velocity = self.particles()
        return float(velocity[:, 0].mean()) if len(velocity) else 0.0


def normal_speed(grade, depth):
    """Speed at which bed friction alone balances the slope, m/s."""
    return math.sqrt(G * grade * depth / BED_FRICTION)
