import time

import numpy as np
import pytest
from scipy import ndimage, signal

from ebb.audio import Engine
from ebb.coupling import Coupling
from ebb.physics import minnaert_freq
from ebb.rocks import DEFAULT_ROCKS, Rocks
from ebb.sim import AIR, ERODE_TIME, FLUID, SOLID, River
from ebb.synth import BubbleSynth, Emitter, Scene

DT = 1 / 240


@pytest.fixture(scope="module")
def river():
    return River(arch="cpu")


def run(river, seconds):
    for _ in range(round(seconds / DT)):
        river.step(DT)


def set_up(river, grade, speed, depth, rocks):
    river.inflow_speed = speed
    river.water_depth = depth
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


def test_water_runs_downhill_and_reaches_a_steady_state(river):
    set_up(river, grade=0.04, speed=0.3, depth=0.06, rocks=[])
    run(river, 4.0)
    count_before = len(river.particles()[0])
    run(river, 2.0)
    pos, vel = river.particles()
    assert np.isfinite(pos).all()
    assert pos[:, 0].min() >= 0 and pos[:, 0].max() < river.length
    # Whatever leaves is let back in: the amount of water is fixed.
    assert abs(count_before / river.target_count() - 1) < 0.02
    assert abs(len(pos) / river.target_count() - 1) < 0.02
    # It speeds up down the slope, but no faster than falling from the inflow allows.
    downstream = vel[pos[:, 0] > 0.75 * river.length, 0].mean()
    head = river.bed_height(0.0) + float(river.inlet_height[None]) - river.base
    assert 0.3 < downstream < np.sqrt(0.3**2 + 2 * 9.81 * head)
    # The bed is where it is drawn: nothing below it.
    assert (pos[:, 1] >= river.bed_height(pos[:, 0])).all()


def test_changing_the_amount_of_water_takes_effect_through_the_inflow(river):
    set_up(river, grade=0.03, speed=0.6, depth=0.06, rocks=[])
    run(river, 1.0)
    river.water_depth = 0.10
    run(river, 6.0)
    assert abs(len(river.particles()[0]) / river.target_count() - 1) < 0.03
    river.water_depth = 0.05
    run(river, 6.0)
    assert abs(len(river.particles()[0]) / river.target_count() - 1) < 0.03


def test_water_over_rocks_entrains_air_where_it_breaks(river):
    rocks = set_up(river, grade=0.02, speed=0.5, depth=0.08, rocks=DEFAULT_ROCKS)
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
    rocks.update()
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

    column, row = rocks.corner(0)
    rocks.move(0, column + 30, row - 5)
    assert rocks.mask().sum() == cells
    assert rocks.rock_at(1.0 + 30 * river.dx, 0.25 - 5 * river.dx) == 0
    assert (river.rock.to_numpy() == rocks.mask()).all()

    rocks.remove(0)
    assert not rocks.mask().any() and river.rock.to_numpy().sum() == 0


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
    assert len(rocks.rocks) == 0 and river.rock.to_numpy().sum() == 0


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
