"""Widgets shared by the river window and the synth lab."""

import dearpygui.dearpygui as dpg
import numpy as np

from .audio import FS

SPEC_W, SPEC_H = 640, 300
SPEC_FFT = 4096
SPEC_LO, SPEC_HI = 80.0, 20000.0
SPEC_FLOOR, SPEC_TOP = -110.0, -35.0  # dBFS shown as black and white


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


class Spectrogram:
    """A scrolling spectrogram of the engine's output. Call create() inside a texture
    registry, place() where it should appear, and update() once per frame."""

    def __init__(self, engine):
        self.engine = engine
        self.image = np.zeros((SPEC_H, SPEC_W, 4), dtype=np.float32)
        self.image[..., 3] = 1
        self.window = np.hanning(SPEC_FFT).astype(np.float32)
        freqs = np.fft.rfftfreq(SPEC_FFT, 1 / FS)
        rows = SPEC_HI * (SPEC_LO / SPEC_HI) ** (np.arange(SPEC_H) / (SPEC_H - 1))  # top = high
        self.row_bins = np.clip(np.searchsorted(freqs, rows), 1, len(freqs) - 1)

    def create(self):
        dpg.add_raw_texture(
            SPEC_W, SPEC_H, self.image, format=dpg.mvFormat_Float_rgba, tag="spectrogram"
        )

    def place(self):
        dpg.add_image("spectrogram")
        dpg.add_text(f"{SPEC_LO:.0f} Hz to {SPEC_HI / 1000:.0f} kHz, log scale",
                     color=(120, 120, 120))

    def update(self):
        samples = self.engine.recent(SPEC_FFT) * self.window
        spectrum = np.abs(np.fft.rfft(samples)) / (SPEC_FFT / 4)
        level = 20 * np.log10(spectrum[self.row_bins] + 1e-12)
        self.image[:, :-1] = self.image[:, 1:]
        self.image[:, -1] = colormap(np.clip((level - SPEC_FLOOR) / (SPEC_TOP - SPEC_FLOOR), 0, 1))
        dpg.set_value("spectrogram", self.image)


class Sliders:
    """Groups of labelled sliders over a dict of values.

    groups: [(title, [(key, label, min, max, logarithmic, format), ...]), ...]
    A key in `whole` snaps to whole numbers. on_change(key, value) is called on edits.
    """

    def __init__(self, groups, on_change, whole=()):
        self.groups = groups
        self.specs = {key: spec for _, group in groups for key, *spec in group}
        self.on_change = on_change
        self.whole = set(whole)

    def _position(self, key, value):
        _, lo, hi, log, _ = self.specs[key]
        value = min(max(value, lo), hi)
        return np.log(value / lo) / np.log(hi / lo) if log else (value - lo) / (hi - lo)

    def _value(self, key, pos):
        _, lo, hi, log, _ = self.specs[key]
        value = lo * (hi / lo) ** pos if log else lo + pos * (hi - lo)
        return round(value) if key in self.whole else value

    def build(self):
        for title, group in self.groups:
            if title:
                dpg.add_text(title, color=(150, 190, 220))
            for key, *_ in group:
                with dpg.group(horizontal=True):
                    dpg.add_slider_float(
                        tag=f"slider_{key}", min_value=0, max_value=1, width=170, format="",
                        callback=lambda _s, pos, key: self.on_change(key, self._value(key, pos)),
                        user_data=key,
                    )
                    dpg.add_text("", tag=f"value_{key}")
            dpg.add_spacer(height=8)

    def show(self, values):
        for key, (label, _, _, _, fmt) in self.specs.items():
            dpg.set_value(f"slider_{key}", float(self._position(key, values[key])))
            dpg.set_value(f"value_{key}", f"{label}  {fmt.format(values[key])}")
