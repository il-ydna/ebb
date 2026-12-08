"""Run the river without a window or sound card and write what it sounds like.

    python -m ebb.bake --seconds 12

Writes out/river.wav and out/river.png (snapshots, spectrogram, air entrained over time).
"""

import argparse
import time
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

from .coupling import Coupling
from .physics import P_REF
from .rocks import DEFAULT_ROCKS, Rocks
from .sim import River
from .synth import BubbleSynth

FS = 48000
FRAME = FS // 60  # audio samples per sim frame
STEPS = 4  # sim steps per frame


def bake(seconds, slope=0.02, depth=0.08, speed=0.5, rocks=DEFAULT_ROCKS, settle=4.0,
         gain_db=20.0, arch=None):
    river = River(arch=arch)
    river.water_depth = depth
    river.inflow_speed = speed
    river.set_grade(slope)
    Rocks(river).set_circles(rocks)
    river.reset()
    coupling = Coupling(river)
    synth = BubbleSynth(FS)
    dt = 1 / (60 * STEPS)
    for _ in range(int(settle * 60 * STEPS)):  # let the flow develop before recording
        river.step(dt)
    coupling.update()

    frames = int(seconds * 60)
    audio = np.zeros((frames * FRAME, 2))
    flux = np.zeros(frames)
    pockets = np.zeros(frames)
    shots = []
    sim_time = synth_time = 0.0
    for f in range(frames):
        t0 = time.perf_counter()
        for _ in range(STEPS):
            river.step(dt)
        scene, bubbles = coupling.update()
        t1 = time.perf_counter()
        synth.set_scene(scene)
        if bubbles is not None:
            synth.add_bubbles(**bubbles)
        audio[f * FRAME : (f + 1) * FRAME] = synth.process(FRAME)
        t2 = time.perf_counter()
        sim_time += t1 - t0
        synth_time += t2 - t1
        flux[f] = coupling.air_flux
        pockets[f] = coupling.pockets
        if f % max(1, frames // 4) == frames // 8:
            shots.append((f / 60, river.draw()))

    rms = np.sqrt((audio**2).sum(axis=1).mean())
    stats = dict(
        spl=20 * np.log10(max(rms, 1e-12) / P_REF),
        flux_ml=flux.mean() * 1e6,
        pockets_per_s=pockets.sum() / seconds,
        speed=river.mean_speed(),
        sim_load=sim_time / seconds,
        synth_load=synth_time / seconds,
        dropped=synth.dropped,
    )
    return np.tanh(audio * 10 ** (gain_db / 20)).astype(np.float32), flux, pockets, shots, stats


def plot(path, audio, flux, pockets, shots):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(shots) + 2, 1, figsize=(13, 2.9 * len(shots) + 6.5))
    for ax, (t, image) in zip(axes, shots):
        ax.imshow(np.clip(image, 0, 1))
        ax.set_title(f"t = {t:.1f} s", loc="left")
        ax.axis("off")
    f, t, sxx = signal.spectrogram(audio.mean(axis=1), FS, nperseg=1024, noverlap=768)
    level = 10 * np.log10(sxx + 1e-20)
    ax = axes[-2]
    ax.pcolormesh(t, f, level, vmin=level.max() - 70, vmax=level.max(), cmap="magma", shading="auto")
    ax.set_yscale("log")
    ax.set_ylim(80, 20000)
    ax.set_ylabel("Hz")
    ax = axes[-1]
    seconds = np.arange(len(flux)) / 60
    ax.plot(seconds, flux * 1e6, lw=0.8)
    ax.set_ylabel("air entrained, mL/s")
    ax.set_xlabel("seconds")
    ax.set_xlim(0, seconds[-1])
    hits = np.flatnonzero(pockets)
    ax.plot(seconds[hits], np.zeros(len(hits)), "k|", markersize=12, label="pocket closes")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=80)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seconds", type=float, default=12.0)
    parser.add_argument("--slope", type=float, default=0.02, help="bed drop per metre")
    parser.add_argument("--depth", type=float, default=0.08, help="amount of water, as an even depth in m")
    parser.add_argument("--speed", type=float, default=0.5, help="inflow speed, m/s")
    parser.add_argument("--gain", type=float, default=20.0, help="playback gain, dB")
    parser.add_argument("--out", default="out/river")
    parser.add_argument("--arch", choices=["gpu", "cpu"])
    args = parser.parse_args()

    audio, flux, pockets, shots, s = bake(
        args.seconds, slope=args.slope, depth=args.depth, speed=args.speed,
        gain_db=args.gain, arch=args.arch,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(out.with_suffix(".wav"), FS, audio)
    plot(out.with_suffix(".png"), audio, flux, pockets, shots)
    print(
        f"{s['spl']:.1f} dB SPL at the listener; water moving {s['speed']:.2f} m/s\n"
        f"air entrained {s['flux_ml']:.0f} mL/s on average; {s['pockets_per_s']:.1f} pockets closing per second\n"
        f"sim {s['sim_load'] * 100:.0f}% and synth {s['synth_load'] * 100:.0f}% of real time "
        f"(voices dropped: {s['dropped']})\n"
        f"wrote {out.with_suffix('.wav')} and {out.with_suffix('.png')}"
    )


if __name__ == "__main__":
    main()
