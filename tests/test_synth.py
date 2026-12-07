import numpy as np
from scipy import signal

from ebb.physics import (
    SizeDist,
    damping_constant,
    decay_rate,
    hinze_radius,
    minnaert_freq,
    radius_for_freq,
)
from ebb.synth import SLOPE, BubbleSynth, Emitter, Scene

FS = 48000


def test_minnaert_one_millimetre_bubble_rings_near_3_3_khz():
    f = minnaert_freq(1e-3)
    assert 3200 < f < 3350
    assert abs(radius_for_freq(f) - 1e-3) < 5e-6


def test_q_of_a_millimetre_bubble_is_a_few_tens():
    q = 1 / damping_constant(1e-3, minnaert_freq(1e-3))
    assert 15 < q < 40


def test_hinze_radius_is_about_1_mm_at_breaking_wave_dissipation():
    assert 0.9e-3 < hinze_radius(12) < 1.1e-3


def test_size_distribution_masses_sampling_and_mean_volume_agree():
    dist = SizeDist(1e-4, 1e-3, 5e-3)
    assert abs(dist.mass(1e-4, 1e-3) + dist.mass(1e-3, 5e-3) - 1) < 1e-12
    rng = np.random.default_rng(3)
    a = dist.sample(1e-4, 5e-3, rng.random(200_000))
    assert a.min() >= 1e-4 and a.max() <= 5e-3
    assert abs((a < 1e-3).mean() - dist.mass(1e-4, 1e-3)) < 0.01
    assert abs((4 / 3 * np.pi * a**3).mean() / dist.mean_volume - 1) < 0.05
    restricted = dist.sample(2e-3, 5e-3, rng.random(1000))
    assert restricted.min() >= 2e-3 and restricted.max() <= 5e-3


# Listener straight overhead, bubbles deep relative to their size and not moving, so
# neither the depth filter nor the surface pitch shift separates the two paths.
EMITTER = Emitter(
    x=0, y=0, flux=3e-6, dissipation=12, a_max=2e-3,
    depth_min=0.03, depth_max=0.06, rise=0, eps=0.02,
)


def render(emitter, seconds, **opts):
    synth = BubbleSynth(FS, **opts)
    synth.set_scene(Scene(listener=(0, 0, 1), emitters=(emitter,)))
    out = np.concatenate([synth.process(1024) for _ in range(int(seconds * FS / 1024))])
    return synth, out


def expected_power(synth):
    """Mean-square pressure the scene should produce: birth rate x ring energy."""
    rate = synth.flux / synth.mean_volume
    cells = slice(synth.first_cell, None)
    return (rate[:, None] * synth.share[:, cells] * synth.power[:, cells]).sum()


def band_powers(out, centres):
    f, pxx = signal.welch(out, FS, nperseg=4096, axis=0)
    total = pxx.sum(axis=1) * (f[1] - f[0])
    return np.array(
        [total[(f >= fc / 2 ** (1 / 6)) & (f < fc * 2 ** (1 / 6))].sum() for fc in centres]
    )


def test_voices_and_noise_carry_the_same_power_and_match_theory():
    voiced, out_v = render(EMITTER, 12, seed=1, target_active=1e9, max_voices=20000)
    noisy, out_n = render(EMITTER, 12, seed=2, target_active=0)
    assert voiced.dropped == 0
    assert voiced.nv > 0
    assert noisy.nv == 0

    expected = expected_power(voiced)
    for name, out in (("voices", out_v), ("noise", out_n)):
        measured = (out**2).sum(axis=1).mean()
        assert abs(10 * np.log10(measured / expected)) < 1, name

    centres = [2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000]
    diff = 10 * np.log10(band_powers(out_v, centres) / band_powers(out_n, centres))
    assert np.abs(diff).max() < 1.5, dict(zip(centres, diff.round(2)))


def test_default_split_keeps_total_power():
    # A dense scene where the default budget sends most bubbles to the noise path.
    dense = Emitter(
        x=0, y=0, flux=2e-4, dissipation=12, a_max=2e-3,
        depth_min=0.03, depth_max=0.06, rise=0, eps=0.02,
    )
    synth, out = render(dense, 8, seed=4)
    assert np.isfinite(synth.split_radius) and synth.split_radius > 2e-4
    assert synth.dropped == 0
    expected = expected_power(synth)
    measured = (out**2).sum(axis=1).mean()
    assert abs(10 * np.log10(measured / expected)) < 1


def test_sparse_bubbles_ring_near_the_pitch_of_the_largest_ones():
    # With the Hinze radius far above a_max the density is a^(-3/2), and each bubble's
    # energy grows with size, so the spectrum peaks around the pitch of a_max (whose
    # cutoff scatters by about a factor of 1.5 either way).
    lone = Emitter(
        x=0, y=0, flux=2e-9, dissipation=1e-6, a_max=1e-3,
        depth_min=0.03, depth_max=0.06, rise=0, eps=0.02,
    )
    _, out = render(lone, 30, seed=5, target_active=1e9)
    f, pxx = signal.welch(out[:, 0], FS, nperseg=8192)
    peak = f[np.argmax(pxx)]
    assert minnaert_freq(1.6e-3) < peak < minnaert_freq(0.6e-3)
    t60 = np.log(1000) / decay_rate(1e-3, minnaert_freq(1e-3))
    assert 0.01 < t60 < 0.03


def test_a_ring_has_no_net_impulse():
    # Below the bubbles' pitch the spectrum must keep falling, 6 dB per octave, rather
    # than sit on the flat floor a bare damped sine leaves (about 25 dB under the peak).
    _, out = render(EMITTER, 12, seed=7, target_active=1e9, max_voices=20000)
    f, pxx = signal.welch(out[:, 0], FS, nperseg=8192)
    level = lambda lo, hi: 10 * np.log10(pxx[(f > lo) & (f < hi)].mean())
    assert 10 * np.log10(pxx.max()) - level(100, 200) > 33
    assert 4 < level(400, 800) - level(100, 200) < 16


def test_rising_bubbles_glide_up_in_pitch():
    synth = BubbleSynth(FS, seed=6, target_active=1e9)
    shallow = Emitter(
        x=0, y=0, flux=5e-6, dissipation=1, a_max=3e-3,
        depth_min=0.004, depth_max=0.01, rise=0.25, eps=0.02,
    )
    synth.set_scene(Scene(listener=(0, 0, 1), emitters=(shallow,)))
    for _ in range(40):
        synth.process(1024)
    slopes = synth.voices[: synth.nv, SLOPE]
    assert synth.nv > 0
    assert (slopes >= 0).all() and slopes.max() > 0
