import time

import numpy as np
import pytest
from scipy import signal

from ebb.audio import Engine
from ebb.coupling import Coupling
from ebb.physics import minnaert_freq
from ebb.sim import AIR, DEFAULT_ROCKS, FLUID, SOLID, River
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
    river.set_rocks(rocks)
    river.reset()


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
    set_up(river, grade=0.02, speed=0.5, depth=0.08, rocks=DEFAULT_ROCKS)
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
    # No water inside the rocks.
    pos, _ = river.particles()
    for x, z, radius in river.rock_circles():
        assert np.hypot(pos[:, 0] - x, pos[:, 1] - z).min() > radius * 0.98


def test_rocks_ride_on_the_bed_when_it_tilts(river):
    set_up(river, grade=0.0, speed=0.5, depth=0.08, rocks=[(0.5, 0.01, 0.05)])
    flat = river.rock_circles()[0]
    river.set_grade(0.05)
    tilted = river.rock_circles()[0]
    assert np.isclose(tilted[1] - flat[1], 0.05 * (river.length - 0.5))
    assert river.open.to_numpy()[round(0.5 / river.dx), round(tilted[1] / river.dx)] == 0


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
    assert (bubbles["radius"] <= 0.011).all()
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
