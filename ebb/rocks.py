"""The rocks in the stream: free-form shapes that can be painted, dragged, worn away,
and, with physics on, pushed around by the water.

Each rock owns its shape as a small array of how much material is left in each cell,
plus where that shape sits in the slice and how it is turned.
"""

from dataclasses import dataclass, field

import numpy as np
import pymunk
from scipy import ndimage

from .sim import FLUID, G, MAX_BODIES, RHO

# x, height of the centre above the bed, radius; metres
# The first is big enough to dam the stream: water backs up behind it and plunges over.
DEFAULT_ROCKS = [(1.4, -0.04, 0.26), (2.6, -0.02, 0.1), (3.3, -0.02, 0.08)]

ROCK_DENSITY = 2650.0  # kg/m^3
FRICTION = 0.8
PHYSICS_STEPS = 4  # rigid-body steps per frame
FORCE_SMOOTHING = 0.15  # share of each frame's water force taken up; the rest carries over
# The water's push on a rock is capped at this fraction of the rock's weight. Water
# squeezed between rocks gives pressure spikes that would otherwise throw them into the
# air; with buoyancy at 0.38 of the weight, this cap means water alone never lifts one.
MAX_PUSH = 0.6
SPIN_DRAG = 2.0  # 1/s, for a rock wholly under water: the water's resistance to its spinning
# Resistance to rolling, as a fraction of the rock's weight on the bed. Stands in for the
# bed being rough and rocks not being round: a stone has to pivot up and over its
# neighbours to move, at an angle of 25 to 45 degrees for natural gravel. This is the
# tangent of the low end. Without it a round rock rolls off down any slope. It acts at
# the rock's half-thickness (see Rock.girth), so it holds a round rock in place but
# barely props up a thin one standing on end.
ROLLING_RESISTANCE = 0.5
MAX_SPEED = 4.5  # m/s


@dataclass(eq=False)  # two rocks are the same only if they are the same rock
class Rock:
    material: np.ndarray  # (columns, rows); a cell is rock while its value is above 0
    x: float  # where the shape's centre of mass is in the slice, m
    z: float
    angle: float = 0.0  # radians, anticlockwise
    anchor: np.ndarray = None  # the centre of mass within the array, m from its corner
    body: pymunk.Body = None  # set while physics is on
    held: bool = False  # being dragged
    push: np.ndarray = field(default_factory=lambda: np.zeros(3))  # smoothed water force
    drawn: tuple = None  # the pose the sim last saw
    girth: float = 0.0  # half its thickness across its thin direction, m; a disc's radius

    @property
    def shape(self):
        return self.material > 0


def _turn(angle, x, z):
    c, s = np.cos(angle), np.sin(angle)
    return c * x - s * z, s * x + c * z


class Rocks:
    def __init__(self, river):
        self.river = river
        self.rocks = []
        self.space = None  # the rigid-body world, while physics is on
        self._stroke = None  # the shape being painted, on the whole grid
        self._last = None  # where the brush last was
        self._ids = np.zeros((river.nx, river.nz), dtype=np.int32)
        self._where = []  # each rock's grid cells, as (columns, rows)
        self._sent = None  # the motion the sim was last told about

    # ---- shapes on the grid ----

    def _centre(self, material):
        a, b = np.nonzero(material > 0)
        return np.array([a.mean() + 0.5, b.mean() + 0.5]) * self.river.dx

    def _cells(self, rock):
        """Local cell indices of the rock's cells and where their centres are in the slice."""
        dx = self.river.dx
        a, b = np.nonzero(rock.shape)
        lx, lz = (a + 0.5) * dx - rock.anchor[0], (b + 0.5) * dx - rock.anchor[1]
        wx, wz = _turn(rock.angle, lx, lz)
        return a, b, rock.x + wx, rock.z + wz

    def ids(self):
        """The grid with each rock's cells numbered from 1 (0 is no rock). A stroke in
        progress takes the next number."""
        river = self.river
        dx = river.dx
        ids = np.zeros((river.nx, river.nz), dtype=np.int32)
        for k, rock in enumerate(self.rocks):
            w, h = rock.material.shape
            reach = np.hypot(w, h) * dx
            i0, i1 = max(int((rock.x - reach) / dx), 0), min(int((rock.x + reach) / dx) + 1, river.nx)
            j0, j1 = max(int((rock.z - reach) / dx), 0), min(int((rock.z + reach) / dx) + 1, river.nz)
            if i0 >= i1 or j0 >= j1:
                continue
            i, j = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1), indexing="ij")
            lx, lz = _turn(-rock.angle, (i + 0.5) * dx - rock.x, (j + 0.5) * dx - rock.z)
            a = np.floor((lx + rock.anchor[0]) / dx).astype(int)
            b = np.floor((lz + rock.anchor[1]) / dx).astype(int)
            inside = (a >= 0) & (a < w) & (b >= 0) & (b < h)
            inside[inside] = rock.material[a[inside], b[inside]] > 0
            ids[i0:i1, j0:j1][inside] = k + 1
            rock.drawn = (rock.x, rock.z, rock.angle)
        if self._stroke is not None:
            ids[self._stroke] = len(self.rocks) + 1
        ids[:, river.view_nz :] = 0  # the headroom above the picture is always open
        return ids

    def mask(self):
        return self.ids() > 0

    def update(self):
        """Hand the current shapes to the sim."""
        self._ids = self.ids()
        self._where = [np.nonzero(self._ids == k + 1) for k in range(len(self.rocks))]
        self.river.set_rocks(self._ids)
        self.river.read_rock_forces()  # they were measured on the old shapes
        self._send_motion()

    def rock_at(self, x, z):
        """Index of the rock covering the point (metres), or None."""
        i, j = int(x / self.river.dx), int(z / self.river.dx)
        if 0 <= i < self.river.nx and 0 <= j < self.river.nz:
            k = self._ids[i, j] - 1
            if 0 <= k < len(self.rocks):
                return int(k)
        return None

    # ---- making, moving and removing ----

    def _add(self, mask):
        """Turn a shape on the whole grid into a rock."""
        # Only what is above the bed is rock; a shape drawn into the bed is cut off there.
        river = self.river
        i, j = np.meshgrid(np.arange(river.nx), np.arange(river.nz), indexing="ij")
        mask = mask & ((j + 0.5) * river.dx > river.bed_height((i + 0.5) * river.dx))
        mask[:, river.view_nz :] = False  # nor does a rock reach above the picture
        if not mask.any() or len(self.rocks) >= MAX_BODIES:
            return
        columns = np.flatnonzero(mask.any(axis=1))
        rows = np.flatnonzero(mask.any(axis=0))
        i0, i1, j0, j1 = columns[0], columns[-1] + 1, rows[0], rows[-1] + 1
        material = mask[i0:i1, j0:j1].astype(np.float32)
        anchor = self._centre(material)
        dx = self.river.dx
        rock = Rock(material, i0 * dx + anchor[0], j0 * dx + anchor[1], anchor=anchor)
        self.rocks.append(rock)
        if self.space is not None:
            self._embody(rock)

    def _disc(self, x, z, radius):
        river = self.river
        i, j = np.meshgrid(np.arange(river.nx), np.arange(river.nz), indexing="ij")
        return np.hypot((i + 0.5) * river.dx - x, (j + 0.5) * river.dx - z) < max(radius, river.dx)

    def add_circle(self, x, lift, radius):
        """A round rock whose centre is `lift` metres above the bed."""
        self._add(self._disc(x, self.river.bed_height(x) + lift, radius))
        self.update()

    def set_circles(self, circles):
        self.clear()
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
        for t in np.linspace(0, 1, steps + 1)[1:]:
            self._stroke |= self._disc(x0 + t * (x - x0), z0 + t * (z - z0), radius)
        self._last = (x, z)
        self.update()

    @property
    def painting(self):
        return self._stroke is not None

    def finish_stroke(self):
        """Lift the brush: the stroke becomes a rock, with any outline filled in."""
        if self._stroke is not None:
            stroke, self._stroke = self._stroke, None
            self._add(ndimage.binary_fill_holes(stroke))
            self.update()

    def position(self, k):
        return self.rocks[k].x, self.rocks[k].z

    def move(self, k, x, z):
        """Put rock k's centre at (x, z), as when dragging it."""
        rock = self.rocks[k]
        if (x, z) != (rock.x, rock.z):
            rock.x, rock.z = float(x), float(z)
            self._pin(rock)
            self.update()

    def hold(self, k, held=True):
        """Grab or let go of rock k. A held rock ignores the physics."""
        self.rocks[k].held = held
        self._pin(self.rocks[k])

    def _pin(self, rock):
        if rock.body is not None:
            rock.body.position = (rock.x, rock.z)
            rock.body.velocity = (0, 0)
            rock.body.angular_velocity = 0
            rock.push[:] = 0

    def remove(self, k):
        self._disembody(self.rocks[k])
        del self.rocks[k]
        self.update()

    def clear(self):
        for rock in self.rocks:
            self._disembody(rock)
        self.rocks = []
        self._stroke = None
        self.update()

    def retilt(self, old_grade):
        """The bed has been tilted from `old_grade`: carry the rocks with it."""
        river = self.river
        for rock in self.rocks:
            rock.z += (river.grade - old_grade) * (river.length - rock.x)
            self._pin(rock)
        if self.space is not None:
            self._lay_bed()
        self.update()

    def reframe(self):
        """The picture has been made taller or shorter: rocks stay within it."""
        if self.space is not None:
            self._lay_bed()
        self.update()

    # ---- wearing away ----

    def wear(self, amount):
        """Take `amount` (an (nx, nz) array, in cells' worth of material) off the rocks.
        Cells that run out are gone, a rock worn through becomes separate rocks, and
        rocks that run out are removed."""
        river = self.river
        changed = False
        rocks = []
        for rock in self.rocks:
            a, b, wx, wz = self._cells(rock)
            i, j = (wx / river.dx).astype(int), (wz / river.dx).astype(int)
            on_grid = (i >= 0) & (i < river.nx) & (j >= 0) & (j < river.nz)
            a, b, i, j = a[on_grid], b[on_grid], i[on_grid], j[on_grid]
            left = np.maximum(rock.material[a, b] - amount[i, j], 0)
            reshaped = bool((left <= 0).any())
            rock.material[a, b] = left
            if reshaped:
                changed = True
                rocks += self._pieces(rock)
            else:
                rocks.append(rock)
        if changed:
            # There is only room for so many; the smallest crumbs go first.
            rocks.sort(key=lambda rock: -rock.shape.sum())
            for rock in rocks[MAX_BODIES:]:
                self._disembody(rock)
            keep = set(map(id, rocks[:MAX_BODIES]))
            self.rocks = [rock for rock in rocks if id(rock) in keep]
            self.update()

    def _pieces(self, rock):
        """A rock whose shape has just changed, as the rocks it now is: itself if it is
        still in one piece, one new rock per piece if it has been worn through, none if
        nothing is left. Each keeps its place and its motion."""
        dx = self.river.dx
        parts, count = ndimage.label(rock.shape)
        moving = rock.body is not None
        velocity, spin = (rock.body.velocity, rock.body.angular_velocity) if moving else ((0, 0), 0)
        self._disembody(rock)
        pieces = []
        for part in range(1, count + 1):
            if count == 1:
                piece, corner = rock, np.zeros(2)
            else:
                columns = np.flatnonzero((parts == part).any(axis=1))
                rows = np.flatnonzero((parts == part).any(axis=0))
                a0, a1, b0, b1 = columns[0], columns[-1] + 1, rows[0], rows[-1] + 1
                material = np.where(parts == part, rock.material, 0)[a0:a1, b0:b1].copy()
                piece, corner = Rock(material, 0.0, 0.0, rock.angle), np.array([a0, b0]) * dx
            # The shape has changed, so its centre of mass has too; keep it in place.
            centre = self._centre(piece.material)
            sx, sz = _turn(rock.angle, *(corner + centre - rock.anchor))
            piece.x, piece.z = rock.x + sx, rock.z + sz
            pieces.append((piece, centre, sx, sz))
        for piece, centre, sx, sz in pieces:
            piece.anchor = centre
            if moving:
                self._embody(piece)
                piece.body.velocity = (velocity[0] - spin * sz, velocity[1] + spin * sx)
                piece.body.angular_velocity = spin
        return [piece for piece, *_ in pieces]

    def erode(self):
        """Apply the wear the water has done since the last call."""
        self.wear(self.river.read_wear())

    # ---- physics ----

    @property
    def physics(self):
        return self.space is not None

    def set_physics(self, on):
        """Let the water and gravity move the rocks, or freeze them where they are."""
        if on and self.space is None:
            self.space = pymunk.Space()
            self.space.gravity = (0, -G)
            self.space.collision_slop = 0.0005  # the default suits pixels, not metres
            self._bed = []
            self._lay_bed()
            for rock in self.rocks:
                self._embody(rock)
        elif not on and self.space is not None:
            for rock in self.rocks:
                rock.body = None
                rock.push[:] = 0
            self.space = None
        self.river.pushing = bool(on)
        self.river.read_rock_forces()
        self._send_motion()

    def _lay_bed(self):
        """The bed and the wall behind the inflow, as things rocks cannot pass."""
        river = self.river
        self.space.remove(*self._bed)
        thick = 0.05
        down = np.array([-river.grade, -1.0]) / np.hypot(river.grade, 1) * thick
        ends = [(-0.5, river.bed_height(-0.5)), (river.length, river.bed_height(river.length))]
        bed = pymunk.Segment(self.space.static_body, tuple(ends[0] + down), tuple(ends[1] + down), thick)
        wall = pymunk.Segment(self.space.static_body, (-thick, 0), (-thick, river.height + 1), thick)
        top = river.view_height + thick  # rocks stay in the picture; only water goes above
        lid = pymunk.Segment(self.space.static_body, (-0.5, top), (river.length + 0.5, top), thick)
        for part in (bed, wall, lid):
            part.friction = FRICTION
        self._bed = [bed, wall, lid]
        self.space.add(*self._bed)

    def _embody(self, rock):
        """Give a rock a rigid body: its mass, and its shape as a stack of slabs."""
        dx = self.river.dx
        a, b = np.nonzero(rock.shape)
        lx, lz = (a + 0.5) * dx - rock.anchor[0], (b + 0.5) * dx - rock.anchor[1]
        cell_mass = ROCK_DENSITY * dx * dx  # per metre of the slice's thickness
        moment = cell_mass * (lx**2 + lz**2 + dx * dx / 6).sum()
        body = pymunk.Body(cell_mass * len(a), moment)
        # Twice the spread of the shape about its long axis: the radius, for a disc.
        spread = np.cov(np.stack([lx, lz]), bias=True) if len(a) > 1 else np.zeros((2, 2))
        rock.girth = 2 * np.sqrt(np.linalg.eigvalsh(spread)[0] + dx * dx / 12)
        body.position = (rock.x, rock.z)
        body.angle = rock.angle
        slabs = []
        open_runs = {}  # (first column, end column) -> [first row, end row]
        for row in range(rock.material.shape[1] + 1):
            runs = set()
            if row < rock.material.shape[1]:
                filled = np.concatenate(([False], rock.shape[:, row], [False]))
                edges = np.flatnonzero(filled[1:] != filled[:-1])
                runs = set(zip(edges[::2], edges[1::2]))
            for run in list(open_runs):
                if run not in runs:
                    slabs.append((run, open_runs.pop(run)))
            for run in runs:
                open_runs.setdefault(run, [row, row])[1] = row + 1
        shapes = []
        for (a0, a1), (b0, b1) in slabs:
            x0, x1 = a0 * dx - rock.anchor[0], a1 * dx - rock.anchor[0]
            z0, z1 = b0 * dx - rock.anchor[1], b1 * dx - rock.anchor[1]
            slab = pymunk.Poly(body, [(x0, z0), (x1, z0), (x1, z1), (x0, z1)], radius=0.001)
            slab.friction = FRICTION
            slab.elasticity = 0.05
            shapes.append(slab)
        self.space.add(body, *shapes)
        rock.body = body

    def _disembody(self, rock):
        if rock.body is not None and self.space is not None:
            self.space.remove(rock.body, *rock.body.shapes)
        rock.body = None

    def _send_motion(self):
        """Tell the sim how each rock is moving, so the water is pushed along with it."""
        motion = np.zeros((MAX_BODIES, 5), dtype=np.float32)
        for k, rock in enumerate(self.rocks[:MAX_BODIES]):
            motion[k, :2] = rock.x, rock.z
            if rock.body is not None:
                motion[k, 2:] = *rock.body.velocity, rock.body.angular_velocity
        if not np.array_equal(motion, self._sent):
            self.river.set_bodies(motion)
            self._sent = motion

    def _buoyancy(self, kind):
        """Lift on each rock from the water it displaces: (force up, x it acts at)."""
        river = self.river
        dx = river.dx
        wet = kind == FLUID
        top = np.where(wet.any(axis=1), river.nz - 1 - np.argmax(wet[:, ::-1], axis=1), -1)
        lifts = []
        for k, rock in enumerate(self.rocks):
            i, j = self._where[k]
            if len(i) == 0:
                lifts.append((0.0, rock.x))
                continue
            # The water level beside the rock, from the columns just clear of it.
            beside = np.r_[np.arange(i.min() - 3, i.min()), np.arange(i.max() + 1, i.max() + 4)]
            levels = top[beside[(beside >= 0) & (beside < river.nx)]]
            levels = levels[levels >= 0]
            if len(levels) == 0:
                lifts.append((0.0, rock.x))
                continue
            under = j <= levels.mean()
            force = RHO * G * dx * dx * under.sum()
            lifts.append((force, (i[under].mean() + 0.5) * dx if under.any() else rock.x))
        return lifts

    def step(self, dt, kind):
        """Advance the rocks by dt seconds of water time. `kind` is the sim's cell grid."""
        if self.space is None or dt <= 0:
            return
        river = self.river
        pushes = river.read_rock_forces()
        lifts = self._buoyancy(kind)
        for k, rock in enumerate(self.rocks):
            push = pushes[k].copy()
            limit = MAX_PUSH * rock.body.mass * G
            size = np.sqrt(rock.shape.sum() / np.pi) * river.dx
            strength = np.hypot(push[0], push[1])
            if strength > limit:
                push[:2] *= limit / strength
            push[2] = np.clip(push[2], -limit * size, limit * size)
            rock.push += FORCE_SMOOTHING * (push - rock.push)
        for _ in range(PHYSICS_STEPS):
            for rock, (lift, lift_x) in zip(self.rocks, lifts):
                if rock.held:
                    self._pin(rock)
                    continue
                body = rock.body
                body.apply_force_at_world_point((rock.push[0], rock.push[1] + lift), body.position)
                body.torque += rock.push[2] + lift * (lift_x - body.position.x)
            self.space.step(dt / PHYSICS_STEPS)
            for rock, (lift, _) in zip(self.rocks, lifts):
                body = rock.body
                under = lift / (RHO * G * river.dx**2 * max(rock.shape.sum(), 1))  # share under water
                body.angular_velocity *= np.exp(-SPIN_DRAG * under * dt / PHYSICS_STEPS)
                touching = []
                body.each_arbiter(
                    lambda arbiter: touching.extend(p.point_a for p in arbiter.contact_point_set.points)
                )
                if touching:
                    # Rolling resistance: a torque against the spin, up to stopping it.
                    # The rock is turning about where it touches, not about its centre.
                    weight = max(body.mass * G - lift, 0.0)
                    arm = (sum(touching, pymunk.Vec2d(0, 0)) / len(touching) - body.position).length
                    inertia = body.moment + body.mass * arm**2
                    slow = ROLLING_RESISTANCE * weight * rock.girth / inertia * dt / PHYSICS_STEPS
                    spin = body.angular_velocity
                    body.angular_velocity = spin - np.sign(spin) * min(abs(spin), slow)
                speed = body.velocity.length
                if speed > MAX_SPEED:
                    body.velocity = body.velocity * (MAX_SPEED / speed)

        moved = False
        gone = []
        for k, rock in enumerate(self.rocks):
            if rock.held:
                self._pin(rock)
                continue
            rock.x, rock.z, rock.angle = rock.body.position.x, rock.body.position.y, rock.body.angle
            reach = np.hypot(*rock.material.shape) * river.dx
            if rock.x - reach > river.length or rock.z < -reach:
                gone.append(k)  # over the edge
                continue
            x, z, angle = rock.drawn
            shift = np.hypot(rock.x - x, rock.z - z) + abs(rock.angle - angle) * 0.5 * reach
            moved |= shift > 0.15 * river.dx
        for k in reversed(gone):
            self._disembody(self.rocks[k])
            del self.rocks[k]
        if moved or gone:
            self.update()
        else:
            self._send_motion()
