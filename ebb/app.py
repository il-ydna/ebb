"""The river: a slice of stream you can put rocks in and listen to.

    python -m ebb
"""

import argparse
import time

import dearpygui.dearpygui as dpg
import numpy as np

from .audio import Engine
from .coupling import Coupling
from .physics import P_REF
from .rocks import DEFAULT_ROCKS, Rocks
from .sim import RENDER_SCALE, River
from .ui import Sliders, Spectrogram

VIEW_W = 1120  # pixels the slice is drawn across
STEP = 1 / 240  # s of water per sim step
MAX_STEPS = 8  # per frame; beyond this the water runs slower than real time
ERODE_EVERY = 12  # frames between taking worn-off rock away
LISTENER_DISTANCE = 0.3  # m from the slice toward the viewer, which the picture cannot show

SLIDERS = [
    ("", [
        ("slope", "bed slope", 0, 10, False, "{:.1f} %"),
        ("speed", "inflow speed", 0.1, 2, False, "{:.2f} m/s"),
        ("depth", "water (as an even depth)", 2, 20, False, "{:.0f} cm"),
        ("brush", "rock brush size", 1, 8, False, "{:.1f} cm"),
        ("erosion", "erosion rate", 0.1, 20, True, "{:.2g}x"),
        ("fine_cap", "largest fine bubble", 1, 40, True, "{:.1f} mm"),
        ("pocket_cap", "largest pocket bubble", 4, 30, False, "{:.0f} mm"),
        ("gain", "playback gain", -40, 30, False, "{:+.0f} dB"),
    ]),
]


class App:
    def __init__(self, arch=None):
        # Slope in percent, depth and brush radius in centimetres, bubble caps in
        # millimetres, the rest SI.
        self.params = dict(
            slope=2.0, speed=0.5, depth=8.0, brush=3.0, erosion=1.0, fine_cap=8.0, pocket_cap=15.0,
            gain=-2.0,
        )
        self.river = River(arch=arch)
        self.rocks = Rocks(self.river)
        # The listener stands at the near edge of the slice; drag the + to move them.
        self.coupling = Coupling(self.river, distance=LISTENER_DISTANCE, height=0.3)
        self.apply_params()
        self.rocks.set_circles(DEFAULT_ROCKS)
        self.river.reset()

        self.engine = Engine()
        self.spectrogram = Spectrogram(self.engine)
        self.sliders = Sliders(SLIDERS, self.on_slider)

        self.view_h = round(VIEW_W * self.river.nz / self.river.nx)
        first = self.river.draw()
        self.picture = np.ones(first.shape[:2] + (4,), dtype=np.float32)
        self.picture[..., :3] = first
        self.grabbed = None  # (rock index, cells from its corner to the cursor) while dragging
        self.moving_listener = False
        self.frame = 0
        self.was_down = False
        self.was_right = False
        self.last = time.perf_counter()
        self.owed = 0.0  # seconds of water still to simulate
        self.pace = 1.0  # water seconds per wall-clock second, smoothed

    def apply_params(self):
        p = self.params
        if p["slope"] / 100 != self.river.grade:
            self.river.set_grade(p["slope"] / 100)
            self.rocks.update()  # they ride on the bed
        self.river.inflow_speed = p["speed"]
        self.river.water_depth = p["depth"] / 100
        self.river.erosion_rate = p["erosion"]
        self.coupling.fine_cap = p["fine_cap"] / 1000
        self.coupling.pocket_cap = p["pocket_cap"] / 1000

    # ---- window ----

    def build(self):
        with dpg.texture_registry():
            height, width = self.picture.shape[:2]
            dpg.add_raw_texture(width, height, self.picture, format=dpg.mvFormat_Float_rgba, tag="picture")
            self.spectrogram.create()
        with dpg.window(tag="main"):
            with dpg.group(horizontal=True):
                dpg.add_button(label="Reset water", callback=lambda: self.river.reset())
                dpg.add_button(label="Clear rocks", callback=lambda: self.rocks.clear())
                dpg.add_checkbox(label="Erosion", callback=self.on_erosion)
                dpg.add_text("drag to draw a rock, drag a rock to move it, double-click it to "
                             "remove it.  drag the + to move the listener",
                             color=(120, 120, 120))
            dpg.add_image("picture", width=VIEW_W, height=self.view_h, tag="river")
            dpg.add_spacer(height=6)
            with dpg.group(horizontal=True):
                with dpg.child_window(width=430, height=395, border=False):
                    self.sliders.build()
                    dpg.add_text("", tag="readout")
                with dpg.group():
                    self.spectrogram.place()
        self.sliders.show(self.params)

    def on_erosion(self, _sender, on):
        self.river.read_wear()  # start from a clean slate
        self.river.eroding = bool(on)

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

    def handle_mouse(self):
        at = self.pointer()
        down = dpg.is_mouse_button_down(dpg.mvMouseButton_Left)
        right = dpg.is_mouse_button_down(dpg.mvMouseButton_Right)
        rocks = self.rocks
        if down and not self.was_down and at is not None:
            lx, lz = self.listener()
            self.moving_listener = abs(at[0] - lx) < 0.03 and abs(at[1] - lz) < 0.03
        if self.moving_listener:
            if down and at is not None:
                self.place_listener(*at)
            self.moving_listener = down
        elif at is not None:
            cell = (int(at[0] / self.river.dx), int(at[1] / self.river.dx))
            under = rocks.rock_at(*at)
            remove = dpg.is_mouse_button_double_clicked(dpg.mvMouseButton_Left) or (
                right and not self.was_right
            )
            if remove and under is not None and not rocks.painting:
                rocks.remove(under)
                self.grabbed = None
            elif down and not self.was_down and under is not None:
                column, row = rocks.corner(under)
                self.grabbed = (under, cell[0] - column, cell[1] - row)
            elif down and self.grabbed is not None:
                k, di, dj = self.grabbed
                rocks.move(k, cell[0] - di, cell[1] - dj)
            elif down and (rocks.painting or not self.was_down):
                rocks.paint(at[0], at[1], self.params["brush"] / 100)
        if not down:
            self.grabbed = None
            rocks.finish_stroke()
        self.was_down, self.was_right = down, right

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
        self.frame += 1
        if self.river.eroding and self.frame % ERODE_EVERY == 0:
            self.rocks.erode()
        if steps:
            scene, bubbles = self.coupling.update()
            self.engine.send(scene=scene, bubbles=bubbles, gain=self.params["gain"])

    def water_level(self, x):
        """Height the listener's height is measured from: the water, if it lay evenly."""
        return self.river.bed_height(x) + self.river.water_depth

    def listener(self):
        """Where the listener is in the slice, metres from its bottom-left corner.
        (They also stand LISTENER_DISTANCE toward you, out of the picture.)"""
        x = self.river.length / 2 + self.coupling.along
        return x, self.water_level(x) + self.coupling.height

    def place_listener(self, x, z):
        x = min(max(x, 0.0), self.river.length)
        self.coupling.along = x - self.river.length / 2
        self.coupling.height = max(z - self.water_level(x), 0.02)  # it stays above water

    def mark_listener(self):
        """Draw a cross at the listener."""
        rows, columns = self.picture.shape[:2]
        scale = RENDER_SCALE / self.river.dx  # pixels per metre
        x, z = self.listener()
        col = min(max(int(x * scale), 4), columns - 5)
        row = min(max(rows - 1 - int(z * scale), 4), rows - 5)
        colour = (1.0, 0.85, 0.3)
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
    dpg.create_viewport(title="ebb", width=VIEW_W + 30, height=app.view_h + 495)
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
