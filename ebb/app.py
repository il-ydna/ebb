"""Synth lab: play the bubble synth live and steer it with sliders.

    python -m ebb
"""

import argparse
import time

import dearpygui.dearpygui as dpg
import numpy as np

from .physics import P_REF, hinze_radius, minnaert_freq
from .scenes import PRESETS, RockDriver
from .synth import BubbleSynth

FS = 48000
BLOCK = 1024
SPEC_W, SPEC_H = 640, 300
SPEC_FFT = 4096
SPEC_LO, SPEC_HI = 80.0, 20000.0
SPEC_FLOOR, SPEC_TOP = -110.0, -35.0  # dBFS shown as black and white

# (key, label, min, max, logarithmic, format)
SLIDERS = [
    ("Air", [
        ("flux", "air entrained", 0.05, 5000, True, "{:.3g} mL/s"),
        ("dissipation", "turbulence", 0.1, 300, True, "{:.3g} W/kg"),
        ("a_max", "largest bubbles", 0.3, 30, True, "{:.2g} mm radius"),
        ("depth", "deepest bubbles", 2, 300, True, "{:.3g} mm"),
        ("rise", "rise speed", -0.3, 0.5, False, "{:+.2f} m/s"),
        ("eps", "ring strength", 0.2, 10, True, "{:.2g} %"),
    ]),
    ("Rhythm (stand-in for the fluid sim)", [
        ("sources", "rocks", 1, 8, False, "{:.0f}"),
        ("speed", "flow speed", 0.1, 3, True, "{:.2g} m/s"),
        ("pulse", "pulsing", 0, 1, False, "{:.2f}"),
        ("jitter", "irregularity", 0, 1, False, "{:.2f}"),
    ]),
    ("Listener", [
        ("distance", "distance", 0.2, 20, True, "{:.2g} m"),
        ("height", "height", 0.05, 3, True, "{:.2g} m"),
        ("gain", "playback gain", -20, 50, False, "{:+.0f} dB"),
    ]),
]
SPECS = {key: spec for _, group in SLIDERS for key, *spec in group}


def to_slider(key, value):
    _, lo, hi, log, _ = SPECS[key]
    value = min(max(value, lo), hi)
    return np.log(value / lo) / np.log(hi / lo) if log else (value - lo) / (hi - lo)


def from_slider(key, pos):
    _, lo, hi, log, _ = SPECS[key]
    value = lo * (hi / lo) ** pos if log else lo + pos * (hi - lo)
    return round(value) if key == "sources" else value


class Engine:
    """Owns the synth. Everything here except `params` is touched only by the audio
    thread; the GUI swaps in a new params dict and reads the meters."""

    def __init__(self, preset):
        self.synth = BubbleSynth(FS)
        self.driver = RockDriver()
        self.params = dict(PRESETS[preset])
        self.ring = np.zeros(SPEC_FFT * 2, dtype=np.float32)  # recent output, mono
        self.ring_pos = 0
        self.mean_square = 0.0  # Pa^2 at the listener, smoothed
        self.load = 0.0  # fraction of real time spent synthesising
        self.underruns = 0

    def render(self, frames):
        """Next block of playback samples as float32 (frames, 2)."""
        started = time.perf_counter()
        p = self.params
        self.synth.set_scene(self.driver.step(p, frames / FS))
        pascals = self.synth.process(frames)
        out = np.tanh(pascals * 10 ** (p["gain"] / 20)).astype(np.float32)

        k = min(1.0, frames / FS / 0.3)
        self.mean_square += ((pascals**2).sum(axis=1).mean() - self.mean_square) * k
        idx = (self.ring_pos + np.arange(frames)) % len(self.ring)
        self.ring[idx] = out.mean(axis=1)
        self.ring_pos = (self.ring_pos + frames) % len(self.ring)
        self.load += ((time.perf_counter() - started) / (frames / FS) - self.load) * 0.1
        return out

    def callback(self, outdata, frames, _time, status):
        if status.output_underflow:
            self.underruns += 1
        outdata[:] = self.render(frames)

    def recent(self, n):
        idx = (self.ring_pos - n + np.arange(n)) % len(self.ring)
        return self.ring[idx]


def colormap(x):
    """Black through violet and orange to pale yellow; x in [0, 1] -> RGBA float32."""
    stops = np.array([0.0, 0.3, 0.6, 0.85, 1.0])
    colours = np.array([
        [0.00, 0.00, 0.02],
        [0.32, 0.07, 0.48],
        [0.84, 0.27, 0.31],
        [0.99, 0.65, 0.29],
        [0.99, 0.98, 0.78],
    ])
    rgba = np.ones((len(x), 4), dtype=np.float32)
    for c in range(3):
        rgba[:, c] = np.interp(x, stops, colours[:, c])
    return rgba


class Lab:
    def __init__(self, engine):
        self.engine = engine
        self.image = np.zeros((SPEC_H, SPEC_W, 4), dtype=np.float32)
        self.image[..., 3] = 1
        self.window = np.hanning(SPEC_FFT).astype(np.float32)
        freqs = np.fft.rfftfreq(SPEC_FFT, 1 / FS)
        rows = SPEC_HI * (SPEC_LO / SPEC_HI) ** (np.arange(SPEC_H) / (SPEC_H - 1))  # top = high
        self.row_bins = np.clip(np.searchsorted(freqs, rows), 1, len(freqs) - 1)

    def build(self):
        with dpg.texture_registry():
            dpg.add_raw_texture(
                SPEC_W, SPEC_H, self.image, format=dpg.mvFormat_Float_rgba, tag="spectrogram"
            )
        with dpg.window(tag="main"):
            with dpg.group(horizontal=True):
                for name, preset in PRESETS.items():
                    dpg.add_button(label=preset["label"], callback=self.on_preset, user_data=name)
            dpg.add_spacer(height=6)
            with dpg.group(horizontal=True):
                with dpg.child_window(width=430, border=False):
                    for title, group in SLIDERS:
                        dpg.add_text(title, color=(150, 190, 220))
                        for key, label, *_ in group:
                            with dpg.group(horizontal=True):
                                dpg.add_slider_float(
                                    tag=f"slider_{key}", min_value=0, max_value=1, width=170,
                                    format="", callback=self.on_slider, user_data=key,
                                )
                                dpg.add_text("", tag=f"value_{key}")
                        dpg.add_spacer(height=8)
                with dpg.group():
                    dpg.add_image("spectrogram")
                    dpg.add_text(f"{SPEC_LO:.0f} Hz to {SPEC_HI / 1000:.0f} kHz, log scale",
                                 color=(120, 120, 120))
                    dpg.add_spacer(height=6)
                    dpg.add_text("", tag="readout")
        self.show_params()

    def show_params(self):
        p = self.engine.params
        for key, (label, _, _, _, fmt) in SPECS.items():
            dpg.set_value(f"slider_{key}", float(to_slider(key, p[key])))
            dpg.set_value(f"value_{key}", f"{label}  {fmt.format(p[key])}")

    def on_preset(self, _sender, _value, name):
        self.engine.params = dict(PRESETS[name])
        self.show_params()

    def on_slider(self, _sender, pos, key):
        self.engine.params = {**self.engine.params, key: from_slider(key, pos)}
        self.show_params()

    def update(self):
        e = self.engine
        spectrum = np.abs(np.fft.rfft(e.recent(SPEC_FFT) * self.window)) / (SPEC_FFT / 4)
        level = 20 * np.log10(spectrum[self.row_bins] + 1e-12)
        self.image[:, :-1] = self.image[:, 1:]
        self.image[:, -1] = colormap(np.clip((level - SPEC_FLOOR) / (SPEC_TOP - SPEC_FLOOR), 0, 1))
        dpg.set_value("spectrogram", self.image)

        s = e.synth
        p = e.params
        spl = 10 * np.log10(max(e.mean_square, 1e-20) / P_REF**2)
        hinze = hinze_radius(p["dissipation"])
        if np.isfinite(s.split_radius):
            paths = (f"bubbles over {s.split_radius * 1e3:.2f} mm ring individually "
                     f"({s.nv} sounding); smaller ones are summed as noise")
        else:
            paths = "all bubbles summed as noise"
        dpg.set_value(
            "readout",
            f"{spl:5.1f} dB SPL at the listener\n"
            f"{s.bubble_rate:,.0f} bubbles per second\n"
            f"{paths}\n"
            f"Hinze radius {hinze * 1e3:.2f} mm, ringing at {minnaert_freq(hinze) / 1e3:.1f} kHz\n"
            f"largest bubbles ring near {minnaert_freq(p['a_max'] * 1e-3):,.0f} Hz\n"
            f"synth load {e.load * 100:.0f}%   audio underruns {e.underruns}",
        )


def main():
    parser = argparse.ArgumentParser(description="ebb synth lab")
    parser.add_argument("--preset", default="babble", choices=PRESETS)
    parser.add_argument("--mute", action="store_true", help="run without an audio device")
    parser.add_argument("--frames", type=int, help="exit after this many GUI frames")
    args = parser.parse_args()

    engine = Engine(args.preset)
    lab = Lab(engine)
    dpg.create_context()
    lab.build()
    dpg.create_viewport(title="ebb synth lab", width=1130, height=600)
    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.set_primary_window("main", True)

    stream = None
    if not args.mute:
        import sounddevice as sd

        stream = sd.OutputStream(
            samplerate=FS, channels=2, blocksize=BLOCK, dtype="float32",
            latency="high", callback=engine.callback,
        )
        stream.start()
    try:
        frame = 0
        last = time.perf_counter()
        while dpg.is_dearpygui_running() and (args.frames is None or frame < args.frames):
            if stream is None:  # keep the synth running so the display still works
                now = time.perf_counter()
                while last < now:
                    engine.render(BLOCK)
                    last += BLOCK / FS
            lab.update()
            dpg.render_dearpygui_frame()
            frame += 1
    finally:
        if stream is not None:
            stream.stop()
            stream.close()
        dpg.destroy_context()


if __name__ == "__main__":
    main()
