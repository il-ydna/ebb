import time

import numpy as np
import pytest
from scipy import ndimage, signal

from ebb.audio import Engine
from ebb.coupling import Coupling
from ebb.physics import minnaert_freq
from ebb.rocks import Rocks
from ebb.sim import AIR, ERODE_TIME, FLUID, SOLID, River
from ebb.synth import BubbleSynth, Emitter, Scene

DT = 1 / 240

ROCKS = [(0.45, -0.01, 0.06), (1.15, 0.0, 0.05), (1.6, -0.01, 0.04)]  # x, lift, radius; m


@pytest.fixture(scope="module")
def river():
    # Half the size the app runs at: the sizes and speeds below were written for it,
    # and nothing in the water depends on which size it is.
    river = River(length=2.0, height=0.5, headroom=0.125, dx=0.00625, arch="cpu")
    river.inflow_speed = 0.5
    river.inflow_depth = 0.08
    river.reset()
    return river


def run(river, seconds):
    for _ in range(round(seconds / DT)):
        river.step(DT)


def set_up(river, grade, speed, depth, rocks):
    river.inflow_speed = speed
    river.inflow_lift = 0.0
    river.inflow_depth = depth
    river.set_grade(grade)
    placed = Rocks(river)
    placed.set_circles(rocks)
    river.eroding = False
    river.reset()
    return placed


def surface_rows(river):
    """Index of the topmost water cell in each column."""
    wet = river.cells() == FLUID
    return river.nz - 1 - np.argmax(wet[:, ::-1], axis=1)


def test_still_water_stays_still_and_silent(river):
    set_up(river, grade=0.0, speed=0.0, depth=0.1, rocks=[])
    run(river, 0.3)
    # Water is draining over the open right-hand edge; that news travels at about
    # 1 m/s, so the left half has not heard yet.
    half = river.nx // 2
    rows = surface_rows(river)[:half]
    assert abs(rows.mean() + 1 - (river.base + 0.1) / river.dx) < 1.5
    assert rows.max() - rows.min() <= 2
    pos, vel = river.particles()
    assert np.abs(vel[pos[:, 0] < river.length / 2]).max() < 0.05
    air, _, _ = river.read_bins()
    assert air[: river.bins // 2].sum() == 0


def flow_in(river):
    """Particles per second through the inflow."""
    return 4 * river.inflow_speed * river.inflow_depth / river.dx**2


def test_water_runs_downhill_and_reaches_a_steady_state(river):
    set_up(river, grade=0.04, speed=0.3, depth=0.06, rocks=[])
    run(river, 9.0)
    count_before = len(river.particles()[0])
    run(river, 2.0)
    pos, vel = river.particles()
    assert np.isfinite(pos).all()
    assert pos[:, 0].min() >= 0 and pos[:, 0].max() < river.length
    # As much leaves as comes in: 2 s of inflow went by and the amount barely changed.
    assert abs(len(pos) - count_before) < 0.03 * 2.0 * flow_in(river)
    # It speeds up down the slope, but no faster than falling from the inflow allows.
    downstream = vel[pos[:, 0] > 0.75 * river.length, 0].mean()
    head = river.bed_height(0.0) + river.inflow_depth - river.base
    assert 0.3 < downstream < np.sqrt(0.3**2 + 2 * 9.81 * head)
    # The bed is where it is drawn: nothing below it.
    assert (pos[:, 1] >= river.bed_height(pos[:, 0])).all()


def test_the_inflow_brings_water_in_at_a_set_rate_whatever_is_in_the_channel(river):
    set_up(river, grade=0.03, speed=0.6, depth=0.06, rocks=[])
    for depth in (0.06, 0.10):
        river.inflow_depth = depth
        river.pv.fill(0)  # nothing is leaving yet, so the count rises by what comes in
        pos, _ = river.particles()
        keep = np.zeros(river.capacity, dtype=np.int32)
        river.alive.from_numpy(keep)  # an empty channel
        run(river, 0.5)
        assert abs(len(river.particles()[0]) / (0.5 * flow_in(river)) - 1) < 0.02


def test_water_dammed_to_the_top_of_the_picture_spills_over_through_the_headroom(river):
    rocks = set_up(river, grade=0.02, speed=0.5, depth=0.08, rocks=[])
    rocks.paint(1.2, 0.0, 0.03)
    rocks.paint(1.2, river.view_height, 0.03)  # a wall from the bed to the top edge
    rocks.finish_stroke()
    assert rocks.mask()[round(1.2 / river.dx), : river.view_nz].sum() > river.view_nz - 8
    assert not rocks.mask()[:, river.view_nz :].any()
    run(river, 30.0)
    before = len(river.particles()[0])
    run(river, 4.0)
    pos, vel = river.particles()
    assert np.isfinite(pos).all() and np.isfinite(vel).all()
    # The pool has stopped filling: what comes in goes over the wall and out.
    assert abs(len(pos) - before) < 0.1 * 4.0 * flow_in(river)
    assert (pos[:, 0] > 1.3).sum() > 100


def test_the_inflow_pipe_can_sit_anywhere_on_the_left_edge_but_not_off_it(river):
    set_up(river, grade=0.02, speed=0.5, depth=0.08, rocks=[])
    bed = river.bed_height(0.0)
    river.set_inflow(0.30, 0.36)
    assert np.allclose(river.inflow(), (0.30, 0.36), atol=1e-6)
    river.alive.from_numpy(np.zeros(river.capacity, dtype=np.int32))  # an empty channel
    run(river, 0.05)
    pos, _ = river.particles()
    assert abs(len(pos) / (0.05 * flow_in(river)) - 1) < 0.1
    assert pos[:, 1].min() > 0.28 and pos[:, 1].max() < 0.37  # a jet from the pipe's mouth
    # Dragged below the bed or above the picture, it stops at them; tilting the bed
    # carries it along.
    river.set_inflow(-1.0, 5.0)
    assert np.allclose(river.inflow(), (bed, river.view_height - river.dx), atol=1e-6)
    river.set_inflow(0.30, 0.36)
    river.set_grade(0.05)
    assert np.allclose(river.inflow(), (0.36, 0.42), atol=1e-6)
    river.set_grade(0.15)  # no room left above: it is squeezed, not lost
    low, high = river.inflow()
    assert river.bed_height(0.0) <= low < high <= river.view_height


def test_a_shorter_picture_keeps_rocks_and_the_inflow_within_it(river):
    rocks = set_up(river, grade=0.02, speed=0.5, depth=0.08, rocks=[])
    block(river, rocks, 1.0, 0.1, 6, 50)  # a post from 10 cm up to past 40 cm
    river.set_inflow(0.40, 0.46)
    assert rocks.mask()[:, 60].any() and river.draw().shape[0] == 2 * river.view_nz
    assert river.set_view(0.3) and not river.set_view(0.3)
    rocks.reframe()
    assert river.view_nz == 48 and river.draw().shape[0] == 96
    assert rocks.mask()[:, :48].any() and not rocks.mask()[:, 48:].any()
    low, high = river.inflow()
    assert river.bed_height(0.0) <= low < high < 0.3
    run(river, 0.2)
    river.set_view(5.0)  # as tall as it was made to go, and no taller
    rocks.reframe()
    assert river.view_nz == river.max_view_nz == 80
    assert rocks.mask()[:, 60].any() and np.allclose(river.inflow(), (0.40, 0.46), atol=1e-6)


def test_water_shut_in_at_the_inflow_stops_coming_rather_than_piling_up(river):
    rocks = set_up(river, grade=0.02, speed=0.5, depth=0.08, rocks=[])
    bed = river.bed_height(0.0)
    rocks.paint(0.01, bed + 0.14, 0.012)  # a lean-to over the pipe, from the wall to the bed
    rocks.paint(0.25, bed - 0.01, 0.012)
    rocks.finish_stroke()
    run(river, 6.0)
    pos, vel = river.particles()
    assert np.isfinite(pos).all() and np.isfinite(vel).all()
    cells = np.zeros((river.nx, river.nz), dtype=int)
    np.add.at(cells, tuple((pos / river.dx).astype(int).T), 1)
    assert cells.max() < 100  # no cell holds much more than its share (unchecked, thousands)
    # The shut-in water churns, but it is not being fired across the room.
    assert np.percentile(np.hypot(*vel.T), 99) < 10 and np.abs(vel).max() < 30
    # What was downstream of the lean-to has mostly run off, and nothing replaces it.
    assert (pos[:, 0] > 0.4).sum() < 0.5 * 0.08 / river.dx**2 * 4 * 1.6


def test_a_wall_just_inside_the_inflow_sends_the_water_up_and_over_it(river):
    rocks = set_up(river, grade=0.02, speed=0.5, depth=0.08, rocks=[])
    bed = river.bed_height(0.0)
    rocks.paint(0.05, bed - 0.02, 0.012)
    rocks.paint(0.05, bed + 0.30, 0.012)
    rocks.finish_stroke()
    run(river, 8.0)
    before = len(river.particles()[0])
    run(river, 3.0)
    pos, _ = river.particles()
    cells = np.zeros((river.nx, river.nz), dtype=int)
    np.add.at(cells, tuple((pos / river.dx).astype(int).T), 1)
    assert cells.max() < 100
    # The stream beyond the wall is still being fed at nearly the full rate.
    assert abs(len(pos) - before) < 0.15 * 3.0 * flow_in(river)
    assert (pos[:, 0] > 1.0).sum() > 3000


def test_water_over_rocks_entrains_air_where_it_breaks(river):
    rocks = set_up(river, grade=0.02, speed=0.5, depth=0.08, rocks=ROCKS)
    coupling = Coupling(river)
    run(river, 4.0)
    coupling.update()
    flux = np.zeros(river.bins)
    for _ in range(90):
        run(river, 4 * DT)
        scene, _ = coupling.update()
        flux += [em.flux for em in scene.emitters]
    assert len(scene.emitters) == river.bins
    assert flux.sum() > 0
    assert (flux == 0).any()  # some stretches run smooth
    # No water inside the rocks, beyond the odd particle clipping a corner cell.
    pos, _ = river.particles()
    cell = (pos / river.dx).astype(int)
    depth = ndimage.distance_transform_edt(rocks.mask())[cell[:, 0], cell[:, 1]]
    assert depth.max() <= 1
    assert (depth > 0).mean() < 0.002


def test_rocks_ride_on_the_bed_when_it_tilts(river):
    rocks = set_up(river, grade=0.0, speed=0.5, depth=0.08, rocks=[(0.5, 0.01, 0.05)])
    flat = np.argwhere(rocks.mask())[:, 1].mean()
    river.set_grade(0.05)
    rocks.retilt(0.0)
    tilted = np.argwhere(rocks.mask())[:, 1].mean()
    assert abs((tilted - flat) * river.dx - 0.05 * (river.length - 0.5)) < river.dx
    assert (river.open.to_numpy()[rocks.mask()] == 0).all()


def test_a_scribbled_outline_becomes_a_solid_rock_you_can_move_and_remove(river):
    rocks = set_up(river, grade=0.0, speed=0.5, depth=0.08, rocks=[])
    for angle in np.linspace(0, 2 * np.pi, 40):  # draw a ring
        rocks.paint(1.0 + 0.08 * np.cos(angle), 0.25 + 0.08 * np.sin(angle), 0.01)
    assert rocks.painting and not rocks.mask()[160, 40]  # hollow while drawing
    rocks.finish_stroke()
    assert len(rocks.rocks) == 1 and rocks.mask()[160, 40]  # filled in
    assert rocks.rock_at(1.0, 0.25) == 0 and rocks.rock_at(0.3, 0.25) is None
    cells = rocks.mask().sum()

    x, z = rocks.position(0)
    rocks.move(0, x + 30 * river.dx, z - 5 * river.dx)
    assert rocks.mask().sum() == cells
    assert rocks.rock_at(1.0 + 30 * river.dx, 0.25 - 5 * river.dx) == 0
    assert ((river.rock.to_numpy() > 0) == rocks.mask()).all()

    rocks.remove(0)
    assert not rocks.mask().any() and (river.rock.to_numpy() > 0).sum() == 0


def block(river, rocks, x, z, columns, rows):
    """Add a rectangular rock with its bottom-left corner at (x, z)."""
    mask = np.zeros((river.nx, river.nz), dtype=bool)
    i, j = round(x / river.dx), round(z / river.dx)
    mask[i : i + columns, j : j + rows] = True
    rocks._add(mask)
    rocks.update()
    return rocks.rocks[-1]


def settle(river, rocks, seconds):
    for _ in range(round(seconds * 60)):
        run(river, 4 * DT)
        rocks.step(4 * DT, river.cells())


def test_a_rock_falls_to_the_bed_and_rests_there(river):
    rocks = set_up(river, grade=0.0, speed=0.0, depth=0.02, rocks=[])
    rock = block(river, rocks, 1.0, 0.2, 12, 8)
    rocks.set_physics(True)
    settle(river, rocks, 1.5)
    bottom = rock.z - 4 * river.dx
    assert abs(bottom - river.bed_height(rock.x)) < 0.003
    assert abs(rock.x - (1.0 + 6 * river.dx)) < 0.01 and abs(rock.angle) < 0.05
    assert rock.body.velocity.length < 0.01
    assert ((river.rock.to_numpy() > 0) == rocks.mask()).all()  # the sim has followed it
    rocks.set_physics(False)
    assert rock.body is None and not river.pushing


def test_a_stick_stood_off_balance_topples_but_a_round_rock_stays_on_a_slope(river):
    rocks = set_up(river, grade=0.0, speed=0.0, depth=0.02, rocks=[])
    lean = np.radians(8)  # a stick this thin balances only within 6 degrees of upright
    rocks.paint(1.0, river.base + 0.012, 0.012)
    rocks.paint(1.0 + 0.25 * np.sin(lean), river.base + 0.012 + 0.25 * np.cos(lean), 0.012)
    rocks.finish_stroke()
    stick = rocks.rocks[0]
    rocks.set_physics(True)
    for _ in range(60):  # one second; falling freely it is down in about 0.6
        rocks.step(1 / 60, river.cells())
    assert np.degrees(stick.angle) < -75
    rocks.set_physics(False)

    rocks = set_up(river, grade=0.08, speed=0.0, depth=0.02, rocks=[(1.0, 0.05, 0.05)])
    rocks.set_physics(True)
    for _ in range(180):
        rocks.step(1 / 60, river.cells())
    assert abs(rocks.rocks[0].x - 1.0) < 0.02
    rocks.set_physics(False)


def test_water_carries_a_pebble_off_but_not_a_slab(river):
    rocks = set_up(river, grade=0.03, speed=0.8, depth=0.08, rocks=[])
    slab = block(river, rocks, 0.5, river.bed_height(0.5), 24, 6)
    pebble = block(river, rocks, 1.0, river.bed_height(1.0) + 0.01, 3, 3)
    rocks.set_physics(True)
    settle(river, rocks, 6.0)
    assert slab in rocks.rocks and abs(slab.x - (0.5 + 12 * river.dx)) < 0.05
    assert pebble not in rocks.rocks or pebble.x > 1.3  # washed downstream, maybe off the end
    rocks.set_physics(False)


def test_water_standing_higher_on_one_side_of_a_rock_pushes_it_along(river):
    rocks = set_up(river, grade=0.0, speed=0.0, depth=0.02, rocks=[])
    wall = block(river, rocks, 1.0, river.base, 4, 40)  # a dam across the whole depth
    # 15 cm of still water against its left face, none on its right.
    rng = np.random.default_rng(1)
    n = 160 * 24 * 4  # from the left wall to the dam, at the usual particles per cell
    pool = np.column_stack([rng.random(n) * 1.0, river.base + rng.random(n) * 0.15])
    full = np.zeros((river.capacity, 2), dtype=np.float32)
    full[:n] = pool
    river.px.from_numpy(full)
    alive = np.zeros(river.capacity, dtype=np.int32)
    alive[:n] = 1
    river.alive.from_numpy(alive)
    river.pv.fill(0)
    rocks.set_physics(True)
    rocks.hold(0)
    river.read_rock_forces()
    run(river, 0.1)
    push = river.read_rock_forces()[0]
    expected = 0.5 * 998 * 9.81 * 0.15**2  # hydrostatic force of a 15 cm pool, N/m
    assert 0.5 * expected < push[0] < 1.5 * expected
    assert wall in rocks.rocks
    rocks.set_physics(False)


def test_rocks_landing_on_each_other_in_the_stream_are_not_thrown_about(river):
    rocks = set_up(river, grade=0.02, speed=0.5, depth=0.08, rocks=[(0.6, 0.04, 0.06)])
    bar = block(river, rocks, 0.42, 0.30, 26, 2)  # dropped so it wedges against the rock
    rocks.set_physics(True)
    highest = 0.0
    for _ in range(360):
        settle(river, rocks, 1 / 60)
        highest = max([highest] + [rock.z - river.bed_height(rock.x) for rock in rocks.rocks])
    assert highest < 0.31  # nothing rose above where the bar started
    for rock in rocks.rocks:
        assert rock.z - river.bed_height(rock.x) < 0.15 and rock.body.velocity.length < 1.0
    rocks.set_physics(False)


def test_a_rock_worn_through_becomes_two_rocks_that_move_apart(river):
    rocks = set_up(river, grade=0.0, speed=0.0, depth=0.02, rocks=[])
    # A dumbbell held in mid-air: two blocks joined by a thin neck.
    mask = np.zeros((river.nx, river.nz), dtype=bool)
    mask[100:108, 30:38] = True
    mask[108:116, 33:35] = True
    mask[116:124, 30:38] = True
    rocks._add(mask)
    rocks.update()
    rocks.set_physics(True)
    rocks.hold(0)
    settle(river, rocks, 0.1)
    assert len(rocks.rocks) == 1

    neck = np.zeros((river.nx, river.nz))
    neck[108:116, 33:35] = 1.0
    rocks.wear(neck)
    assert len(rocks.rocks) == 2 and len(rocks.space.bodies) == 2
    left, right = sorted(rocks.rocks, key=lambda rock: rock.x)
    assert left.shape.sum() == right.shape.sum() == 64
    assert np.isclose(left.x, 104 * river.dx) and np.isclose(right.x, 120 * river.dx)
    assert (rocks.mask() == (mask & (neck == 0))).all()  # nothing else moved or vanished
    assert left.body is not right.body and not left.held

    # Each half is now its own body: push one and only it moves.
    left.body.velocity = (-0.5, 0)
    settle(river, rocks, 0.3)
    assert left.x < 104 * river.dx - 0.05 and abs(right.x - 120 * river.dx) < 0.01
    rocks.set_physics(False)


def test_a_fixed_rock_worn_through_also_becomes_two(river):
    rocks = set_up(river, grade=0.0, speed=0.0, depth=0.02, rocks=[])
    mask = np.zeros((river.nx, river.nz), dtype=bool)
    mask[100:124, 30:34] = True
    rocks._add(mask)
    rocks.update()
    cut = np.zeros((river.nx, river.nz))
    cut[110:112, 30:34] = 1.0
    rocks.wear(cut)
    assert len(rocks.rocks) == 2
    assert (rocks.mask() == (mask & (cut == 0))).all()
    assert rocks.rock_at(102 * river.dx, 0.2) != rocks.rock_at(120 * river.dx, 0.2)
    rocks.remove(rocks.rock_at(102 * river.dx, 0.2))  # they can be removed one at a time
    assert len(rocks.rocks) == 1 and rocks.rock_at(120 * river.dx, 0.2) == 0


def test_a_held_rock_stays_where_it_is_put(river):
    rocks = set_up(river, grade=0.0, speed=0.0, depth=0.02, rocks=[])
    rock = block(river, rocks, 1.0, 0.2, 8, 8)
    rocks.set_physics(True)
    rocks.hold(0)
    rocks.move(0, 1.2, 0.3)
    settle(river, rocks, 0.5)
    assert (rock.x, rock.z) == (1.2, 0.3)
    rocks.hold(0, False)
    settle(river, rocks, 1.0)
    assert rock.z < 0.1
    rocks.set_physics(False)


def test_water_wears_rock_away_fastest_where_it_runs_fastest(river):
    rocks = set_up(river, grade=0.03, speed=0.6, depth=0.08, rocks=[(1.0, 0.0, 0.05)])
    run(river, 2.0)
    river.eroding = True
    river.read_wear()
    run(river, 1.0)
    wear = river.read_wear()
    mask = rocks.mask()
    assert wear[~mask].sum() == 0 and wear[mask].max() > 0
    pos, vel = river.particles()
    near = np.abs(pos[:, 0] - 1.0) < 0.1
    fastest = np.hypot(*vel[near].T).max()
    assert wear.max() <= 1.2 * fastest**2 / ERODE_TIME  # one second at the local speed
    river.erosion_rate = 5.0  # the rate scales the wear
    run(river, 1.0)
    assert 2.5 < river.read_wear().sum() / wear.sum() < 10
    river.erosion_rate = 1.0
    # Buried and dry cells are untouched; enough wear removes cells, then the rock.
    cells = mask.sum()
    rocks.wear(np.where(wear > 0, 1.0, 0.0))
    assert 0 < rocks.mask().sum() < cells
    rocks.wear(np.ones_like(wear))
    assert len(rocks.rocks) == 0 and (river.rock.to_numpy() > 0).sum() == 0


def test_the_listener_can_be_anywhere_along_the_stream(river):
    set_up(river, grade=0.02, speed=0.5, depth=0.08, rocks=[])
    coupling = Coupling(river)
    coupling.along, coupling.height = -0.6, 0.25
    run(river, 4 * DT)
    scene, _ = coupling.update()
    assert scene.listener == (-0.6, 0.0, 0.25)
    synth = BubbleSynth(48000)
    synth.set_scene(scene)
    left_of_listener = synth.em[0]  # first stretch, at x = -0.94: r, sin, gain L, gain R, ...
    right_of_listener = synth.em[-1]
    assert left_of_listener[2] > left_of_listener[3]  # louder in the left ear
    assert right_of_listener[3] > right_of_listener[2]
    assert left_of_listener[0] < right_of_listener[0]  # and nearer


def test_a_sealed_pocket_rings_once(river):
    coupling = Coupling(river)
    kind = np.full((river.nx, river.nz), AIR)
    kind[:, :2] = SOLID
    kind[:, 2:30] = FLUID
    kind[100:104, 10:14] = AIR  # sealed under 16 cells of water
    kind[200, 12] = AIR  # a one-cell gap: noise
    assert coupling._pockets(kind) is None  # first sight: might be a flicker
    bubbles = coupling._pockets(kind)
    assert bubbles is not None and coupling.pockets == 1
    assert np.allclose(bubbles["x"], 102 * river.dx - river.length / 2, atol=river.dx)
    assert np.allclose(bubbles["depth"], 18 * river.dx, atol=river.dx)
    assert (bubbles["radius"] <= 1.1 * coupling.pocket_cap).all()
    for _ in range(5):
        assert coupling._pockets(kind) is None  # still there: stays quiet


def test_an_added_bubble_rings_at_its_pitch():
    synth = BubbleSynth(48000, seed=3)
    synth.set_scene(Scene(listener=(0, 0, 1), emitters=()))
    synth.add_bubbles(x=0.0, y=0.5, radius=4e-3, depth=0.05, eps=0.02, rise=0.0)
    assert synth.nv == 1
    out = synth.process(48000 // 4)
    f, pxx = signal.periodogram(out[:, 0], 48000)
    assert abs(f[np.argmax(pxx)] / minnaert_freq(4e-3, 0.05) - 1) < 0.03


def test_repeated_emitter_settings_reuse_their_tables():
    synth = BubbleSynth(48000)
    make = lambda diss, flux: Scene(
        listener=(0, 0, 1),
        emitters=(Emitter(0, 1, flux, diss, 3e-3, 1e-3, 0.02, 0.25, 0.02),),
    )
    synth.set_scene(make(1.0, 1e-6))
    synth.set_scene(make(2.0, 2e-6))
    synth.set_scene(make(1.0, 3e-6))
    assert len(synth._configured) == 2
    assert np.isclose(synth.flux_target.sum(), 3e-6)


def test_audio_process_plays_a_scene_without_a_sound_card():
    engine = Engine()
    engine.start(mute=True)
    try:
        scene = Scene(
            listener=(0, 0, 1),
            emitters=(Emitter(0, 1, 5e-6, 2.0, 5e-3, 1e-3, 0.03, 0.25, 0.02),),
        )
        engine.send(scene=scene, gain=20.0)
        deadline = time.time() + 20
        while time.time() < deadline and engine.bubble_rate == 0:
            engine.poll()
            time.sleep(0.05)
        time.sleep(0.3)
        engine.poll()
        assert engine.bubble_rate > 0
        assert np.abs(engine.recent(4096)).max() > 0
        assert engine.mean_square > 0
    finally:
        engine.stop()
