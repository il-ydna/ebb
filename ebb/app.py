"""The river: a slice of stream you can put rocks in and listen to.

    python -m ebb
"""

import argparse
import math
import time

import dearpygui.dearpygui as dpg
import numpy as np

from .audio import Engine
from .coupling import Coupling
from .physics import P_REF
from .sim import DEFAULT_ROCKS, MAX_ROCKS, RENDER_SCALE, River
from .ui import Sliders, Spectrogram

VIEW_W = 1120  # pixels the slice is drawn across
STEP = 1 / 240  # s of water per sim step
MAX_STEPS = 8  # per frame; beyond this the water runs slower than real time

SLIDERS = [
    ("", [
        ("slope", "bed slope", 0, 10, False, "{:.1f} %"),
        ("speed", "inflow speed", 0.1, 2, False, "{:.2f} m/s"),
        ("depth", "water (as an even depth)", 2, 20, False, "{:.0f} cm"),
        ("rock", "new rock radius", 2, 12, False, "{:.0f} cm"),
        ("distance", "listener distance", 0.3, 10, True, "{:.2g} m"),
        ("height", "listener height", 0.1, 3, True, "{:.2g} m"),
        ("gain", "playback gain", -20, 50, False, "{:+.0f} dB"),
    ]),
]


class App:
    def __init__(self, arch=None):
        # Slope in percent, depth and rock radius in centimetres, the rest SI.
        self.params = dict(
            slope=2.0, speed=0.5, depth=8.0, rock=5.0, distance=1.5, height=1.0, gain=14.0
        )
        self.river = River(arch=arch)
        self.coupling = Coupling(self.river)
        self.apply_params()
        self.river.set_rocks(DEFAULT_ROCKS)
        self.river.reset()

        self.engine = Engine()
        self.spectrogram = Spectrogram(self.engine)
        self.sliders = Sliders(SLIDERS, self.on_slider)

        self.view_h = round(VIEW_W * self.river.nz / self.river.nx)
        first = self.river.draw()
        self.picture = np.ones(first.shape[:2] + (4,), dtype=np.float32)
        self.picture[..., :3] = first
        self.grabbed = None  # index of the rock being dragged
        self.was_down = False
        self.was_right = False
        self.last = time.perf_counter()
        self.owed = 0.0  # seconds of water still to simulate
        self.pace = 1.0  # water seconds per wall-clock second, smoothed

    def apply_params(self):
        p = self.params
        if p["slope"] / 100 != self.river.grade:
            self.river.set_grade(p["slope"] / 100)
        self.river.inflow_speed = p["speed"]
        self.river.water_depth = p["depth"] / 100
        self.coupling.distance = p["distance"]
        self.coupling.height = p["height"]

    # ---- window ----

    def build(self):
        with dpg.texture_registry():
            height, width = self.picture.shape[:2]
            dpg.add_raw_texture(width, height, self.picture, format=dpg.mvFormat_Float_rgba, tag="picture")
            self.spectrogram.create()
        with dpg.window(tag="main"):
            with dpg.group(horizontal=True):
                dpg.add_button(label="Reset water", callback=lambda: self.river.reset())
                dpg.add_button(label="Clear rocks", callback=lambda: self.river.set_rocks([]))
                dpg.add_text("click to add a rock, drag to move it, right-click to remove it.  "
                             "+ marks the listener",
                             color=(120, 120, 120))
            dpg.add_image("picture", width=VIEW_W, height=self.view_h, tag="river")
            dpg.add_spacer(height=6)
            with dpg.group(horizontal=True):
                with dpg.child_window(width=430, height=340, border=False):
                    self.sliders.build()
                    dpg.add_text("", tag="readout")
                with dpg.group():
                    self.spectrogram.place()
        self.sliders.show(self.params)

    def on_slider(self, key, value):
        self.params = {**self.params, key: value}
        self.apply_params()
        self.sliders.show(self.params)

    # ---- rocks ----

    def pointer(self):
        """Mouse position in the slice, metres from its bottom-left corner, or None."""
        if not dpg.is_item_hovered("river"):
            return None
        mx, my = dpg.get_mouse_pos(local=False)
        x0, y0 = dpg.get_item_rect_min("river")
        return (
            (mx - x0) / VIEW_W * self.river.length,
            (1 - (my - y0) / self.view_h) * self.river.height,
        )

    def rock_at(self, x, z):
        for k, (rx, rz, radius) in enumerate(self.river.rock_circles()):
            if math.hypot(x - rx, z - rz) < radius:
                return k
        return None

    def handle_mouse(self):
        at = self.pointer()
        if at is not None:  # rocks are stored by their height above the bed
            at = (at[0], at[1] - self.river.bed_height(at[0]))
        down = dpg.is_mouse_button_down(dpg.mvMouseButton_Left)
        right = dpg.is_mouse_button_down(dpg.mvMouseButton_Right)
        rocks = list(self.river.rock_list)
        changed = False
        if not down:
            self.grabbed = None
        elif at is not None:
            if not self.was_down:
                self.grabbed = self.rock_at(at[0], at[1] + self.river.bed_height(at[0]))
                if self.grabbed is None and len(rocks) < MAX_ROCKS:
                    rocks.append((at[0], at[1], self.params["rock"] / 100))
                    self.grabbed = len(rocks) - 1
                    changed = True
            if self.grabbed is not None and rocks[self.grabbed][:2] != at:
                rocks[self.grabbed] = (at[0], at[1], rocks[self.grabbed][2])
                changed = True
        if right and not self.was_right and at is not None:
            k = self.rock_at(at[0], at[1] + self.river.bed_height(at[0]))
            if k is not None:
                del rocks[k]
                self.grabbed = None
                changed = True
        self.was_down, self.was_right = down, right
        if changed:
            self.river.set_rocks(rocks)

    # ---- each frame ----

    def advance(self):
        """Simulate as much water time as has passed, and hand the result to the synth."""
        now = time.perf_counter()
        elapsed = min(now - self.last, 0.25)
        self.last = now
        self.owed += elapsed
        steps = min(int(self.owed / STEP), MAX_STEPS)
        for _ in range(steps):
            self.river.step(STEP)
        self.owed -= steps * STEP
        if self.owed > STEP:  # fell behind; let the water run slow rather than catch up
            self.owed = 0.0
        if elapsed > 0:
            self.pace += (steps * STEP / elapsed - self.pace) * 0.05
        if steps:
            scene, bubbles = self.coupling.update()
            self.engine.send(scene=scene, bubbles=bubbles, gain=self.params["gain"])

    def mark_listener(self):
        """Draw a cross where the listener is: above the middle of the slice, at their
        height over the water. (Their distance is toward you, out of the picture.) If
        that is above the top of the view, the cross sits at the top under a ^."""
        river = self.river
        rows, columns = self.picture.shape[:2]
        scale = RENDER_SCALE / river.dx  # pixels per metre
        middle = river.length / 2
        z = river.bed_height(middle) + river.water_depth + self.params["height"]
        col = int(middle * scale)
        row = rows - 1 - int(z * scale)
        colour = (1.0, 0.85, 0.3)
        if row < 9:
            row = 9
            for k in range(3):  # the ^
                self.picture[1 + k, [col - k, col + k], :3] = colour
        self.picture[row, col - 4 : col + 5, :3] = colour
        self.picture[row - 4 : row + 5, col, :3] = colour

    def update(self):
        self.handle_mouse()
        self.advance()
        self.picture[..., :3] = self.river.draw()
        self.mark_listener()
        dpg.set_value("picture", self.picture)
        e = self.engine
        e.poll()
        self.spectrogram.update()
        spl = 10 * np.log10(max(e.mean_square, 1e-20) / P_REF**2)
        dpg.set_value(
            "readout",
            f"{spl:5.1f} dB SPL at the listener\n"
            f"air entrained {self.coupling.air_flux * 1e6:,.0f} mL/s\n"
            f"{e.bubble_rate:,.0f} bubbles per second, {e.voices} ringing individually\n"
            f"water at {self.pace:.2f}x real time   synth load {e.load * 100:.0f}%\n"
            f"audio underruns {e.underruns}",
        )


def main():
    parser = argparse.ArgumentParser(description="ebb: a slice of stream you can listen to")
    parser.add_argument("--arch", choices=["gpu", "cpu"], help="where the water is computed")
    parser.add_argument("--mute", action="store_true", help="run without an audio device")
    parser.add_argument("--frames", type=int, help="exit after this many frames")
    args = parser.parse_args()

    app = App(arch=args.arch)
    dpg.create_context()
    app.build()
    dpg.create_viewport(title="ebb", width=VIEW_W + 30, height=app.view_h + 440)
    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.set_primary_window("main", True)
    app.engine.start(mute=args.mute)
    try:
        frame = 0
        while dpg.is_dearpygui_running() and (args.frames is None or frame < args.frames):
            app.update()
            dpg.render_dearpygui_frame()
            frame += 1
    finally:
        app.engine.stop()
        dpg.destroy_context()


if __name__ == "__main__":
    main()
