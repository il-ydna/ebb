"""Synth lab: play the bubble synth live and steer it with sliders, no fluid sim.

    python -m ebb.lab
"""

import argparse
import time

import dearpygui.dearpygui as dpg
import numpy as np

from .audio import Engine
from .physics import P_REF, hinze_radius, minnaert_freq
from .scenes import PRESETS, RockDriver
from .ui import Sliders, Spectrogram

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


class Lab:
    def __init__(self, preset):
        self.params = dict(PRESETS[preset])
        self.driver = RockDriver()
        self.engine = Engine()
        self.last = time.perf_counter()
        self.spectrogram = Spectrogram(self.engine)
        self.sliders = Sliders(SLIDERS, self.on_slider, whole=("sources",))

    def build(self):
        with dpg.texture_registry():
            self.spectrogram.create()
        with dpg.window(tag="main"):
            with dpg.group(horizontal=True):
                for name, preset in PRESETS.items():
                    dpg.add_button(label=preset["label"], callback=self.on_preset, user_data=name)
            dpg.add_spacer(height=6)
            with dpg.group(horizontal=True):
                with dpg.child_window(width=430, border=False):
                    self.sliders.build()
                with dpg.group():
                    self.spectrogram.place()
                    dpg.add_spacer(height=6)
                    dpg.add_text("", tag="readout")
        self.sliders.show(self.params)

    def on_preset(self, _sender, _value, name):
        self.params = dict(PRESETS[name])
        self.sliders.show(self.params)

    def on_slider(self, key, value):
        self.params = {**self.params, key: value}
        self.sliders.show(self.params)

    def update(self):
        now = time.perf_counter()
        p = self.params
        e = self.engine
        e.send(scene=self.driver.step(p, min(now - self.last, 0.1)), gain=p["gain"])
        self.last = now
        e.poll()
        self.spectrogram.update()
        spl = 10 * np.log10(max(e.mean_square, 1e-20) / P_REF**2)
        hinze = hinze_radius(p["dissipation"])
        if np.isfinite(e.split_radius):
            paths = (f"bubbles over {e.split_radius * 1e3:.2f} mm ring individually "
                     f"({e.voices} sounding); smaller ones are summed as noise")
        else:
            paths = "all bubbles summed as noise"
        dpg.set_value(
            "readout",
            f"{spl:5.1f} dB SPL at the listener\n"
            f"{e.bubble_rate:,.0f} bubbles per second\n"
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

    lab = Lab(args.preset)
    dpg.create_context()
    lab.build()
    dpg.create_viewport(title="ebb synth lab", width=1130, height=600)
    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.set_primary_window("main", True)
    lab.engine.start(mute=args.mute)
    try:
        frame = 0
        while dpg.is_dearpygui_running() and (args.frames is None or frame < args.frames):
            lab.update()
            dpg.render_dearpygui_frame()
            frame += 1
    finally:
        lab.engine.stop()
        dpg.destroy_context()


if __name__ == "__main__":
    main()
