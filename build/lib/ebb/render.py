"""Offline render of lab presets to float WAVs, with an optional spectrogram sheet.

    python -m ebb.render babble hose --seconds 10 --plot
"""

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from .physics import P_REF, hinze_radius
from .scenes import PRESETS, RockDriver
from .synth import BubbleSynth

FS = 48000
BLOCK = 1024


def render(preset, seconds, seed=1):
    """Return (samples in Pa as (n, 2), stats dict)."""
    synth = BubbleSynth(FS, seed=seed)
    driver = RockDriver()
    blocks = int(seconds * FS / BLOCK)
    out = np.zeros((blocks * BLOCK, 2))
    voices = rate = 0.0
    started = time.perf_counter()
    for b in range(blocks):
        synth.set_scene(driver.step(preset, BLOCK / FS))
        out[b * BLOCK : (b + 1) * BLOCK] = synth.process(BLOCK)
        voices += synth.nv
        rate += synth.bubble_rate
    cpu = time.perf_counter() - started
    rms = np.sqrt((out**2).sum(axis=1).mean())
    return out, dict(
        spl=20 * np.log10(rms / P_REF),
        bubble_rate=rate / blocks,
        voices=voices / blocks,
        dropped=synth.dropped,
        split_mm=synth.split_radius * 1e3,
        cpu=cpu / (blocks * BLOCK / FS),
    )


def plot(paths, out_path, excerpt=4.0):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import signal

    fig, axes = plt.subplots(
        len(paths), 2, figsize=(14, 3.2 * len(paths)), width_ratios=[3, 1], squeeze=False
    )
    for (spec_ax, psd_ax), path in zip(axes, paths):
        fs, data = wavfile.read(path)
        mono = data.astype(float).mean(axis=1)
        f, t, sxx = signal.spectrogram(mono[: int(excerpt * fs)], fs, nperseg=1024, noverlap=896)
        level = 10 * np.log10(sxx + 1e-20)
        spec_ax.pcolormesh(
            t, f, level, vmin=level.max() - 70, vmax=level.max(), cmap="magma", shading="auto"
        )
        spec_ax.set_yscale("log")
        spec_ax.set_ylim(80, 20000)
        spec_ax.set_ylabel("Hz")
        spec_ax.set_title(Path(path).stem, loc="left")

        f, pxx = signal.welch(mono, fs, nperseg=4096)
        psd = 10 * np.log10(pxx[1:] + 1e-20)
        psd_ax.semilogx(f[1:], psd)
        psd_ax.set_xlim(80, 20000)
        psd_ax.set_ylim(psd.max() - 60, psd.max() + 5)
        psd_ax.set_ylabel("dB/Hz")
        psd_ax.grid(True, which="both", alpha=0.3)
    axes[-1][0].set_xlabel("seconds")
    axes[-1][1].set_xlabel("Hz")
    fig.tight_layout()
    fig.savefig(out_path, dpi=90)
    print(f"wrote {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("presets", nargs="*", default=list(PRESETS), help="default: all")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--out", default="out", help="output directory")
    parser.add_argument("--plot", action="store_true", help="also write a spectrogram sheet")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in args.presets:
        if name not in PRESETS:
            parser.error(f'unknown preset "{name}"; have: {", ".join(PRESETS)}')
        preset = PRESETS[name]
        samples, s = render(preset, args.seconds)
        gain = 10 ** (preset["gain"] / 20)
        path = out_dir / f"{name}.wav"
        wavfile.write(path, FS, np.tanh(samples * gain).astype(np.float32))
        paths.append(path)
        split = "all noise" if not np.isfinite(s["split_mm"]) else f"{s['split_mm']:.2f} mm"
        print(
            f"{preset['label']}: {s['spl']:.1f} dB SPL at listener, "
            f"{s['spl'] - 94 + preset['gain']:.1f} dBFS after gain\n"
            f"  {s['bubble_rate']:,.0f} bubbles/s, {s['voices']:.0f} live voices "
            f"(dropped {s['dropped']}), split {split}, "
            f"Hinze {hinze_radius(preset['dissipation']) * 1e3:.2f} mm\n"
            f"  cpu {s['cpu'] * 100:.0f}% of real time -> {path}"
        )
    if args.plot:
        plot(paths, out_dir / "analysis.png")


if __name__ == "__main__":
    main()
