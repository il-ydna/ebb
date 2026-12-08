"""The river: a slice of stream you can put rocks in and listen to.

    python -m ebb
"""

import argparse
import atexit
import os
import sys
import threading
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
STEP = 1 / 240  # s of water per sim step, when frames keep up
MAX_STEPS = 5  # per frame
MAX_STEP = 1 / 140  # s; the longest step the water stays well-behaved with
ERODE_EVERY = 12  # frames between taking worn-off rock away
LISTENER_DISTANCE = 0.6  # m from the slice toward the viewer, which the picture cannot show
GRAB = 0.06  # m; how near the cursor must be to pick up the listener or an inflow mark
VIEW_HEIGHTS = (0.8, 2.0)  # m; how short and how tall the slice can be dragged
PANEL_H = 495  # pixels of window below and around the slice, as it opens
PANEL_MIN = 150  # pixels of controls the slice always leaves showing under it
DIVIDER_H = 11  # pixels; the strip under the slice that resizes it
DIVIDER_COLOURS = ((90, 90, 90), (200, 200, 200))  # at rest, and under the cursor

SLIDERS = [
    ("", [
        ("slope", "bed slope", 0, 15, False, "{:.1f} %"),
        ("speed", "inflow speed", 0.1, 3, False, "{:.2f} m/s"),
        ("brush", "rock brush size", 2, 16, False, "{:.1f} cm"),
        ("erosion", "erosion rate", 0.1, 20, True, "{:.2g}x"),
        ("gain", "volume", -40, 30, False, "{:+.0f} dB"),
    ]),
    ("tone", [
        ("bass", "bass", -24, 24, False, "{:+.0f} dB"),
        ("mid", "mid", -24, 24, False, "{:+.0f} dB"),
        ("treble", "treble", -24, 24, False, "{:+.0f} dB"),
    ]),
]


class App:
    def __init__(self, arch=None):
        # Slope in percent, brush radius in centimetres, the rest SI.
        self.params = dict(slope=2.0, speed=0.7, brush=6.0, erosion=1.0, gain=-10.0,
                           bass=0.0, mid=0.0, treble=0.0)
        self.river = River(arch=arch, max_height=VIEW_HEIGHTS[1])
        self.rocks = Rocks(self.river)
        # The listener stands at the near edge of the slice; drag the + to move them.
        self.coupling = Coupling(self.river, distance=LISTENER_DISTANCE, height=0.6)
        self.listener_at = (self.river.length / 2, 0.8)  # in the slice, m from its bottom-left
        self.apply_params()
        self.rocks.set_circles(DEFAULT_ROCKS)
        self.river.reset()

        self.engine = Engine()
        self.spectrogram = Spectrogram(self.engine)
        self.sliders = Sliders(SLIDERS, self.on_slider)

        # The texture is as tall as the slice can get; the slice fills its top rows.
        self.view_h = round(VIEW_W * self.river.view_nz / self.river.nx)
        tallest = self.river.max_view_nz * RENDER_SCALE
        self.picture = np.ones((tallest, self.river.nx * RENDER_SCALE, 4), dtype=np.float32)
        self.shown = self.river.view_nz * RENDER_SCALE  # rows of the texture in use
        self.resizing = False
        self.grip = 0.0
        self.divider_lit = False
        self.grabbed = None  # (rock, metres from its centre to the cursor) while dragging
        self.moving_listener = False
        self.moving_inflow = None  # 0 for the pipe's bottom mark, 1 for its top, while dragging
        self.frame = 0
        self.was_down = False
        self.was_right = False
        self.last = time.perf_counter()
        self.owed = 0.0  # seconds of water still to simulate
        self.pace = 1.0  # water seconds per wall-clock second, smoothed

    def apply_params(self):
        p = self.params
        if p["slope"] / 100 != self.river.grade:
            old = self.river.grade
            self.river.set_grade(p["slope"] / 100)
            self.rocks.retilt(old)  # they ride on the bed
        self.river.inflow_speed = p["speed"]
        self.river.erosion_rate = p["erosion"]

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
                dpg.add_checkbox(label="Rock physics",
                                 callback=lambda _s, on: self.rocks.set_physics(on))
            for hint in (
                "rocks: drag to draw one, drag one to move it, double-click one to remove it",
                "inlet: drag the two marks on the left edge to set where the water comes in",
                "listener: drag the + to move where you hear the stream from",
            ):
                dpg.add_text(hint, color=(120, 120, 120))
            dpg.add_image("picture", width=VIEW_W, height=self.view_h, tag="river",
                          uv_max=(1, self.shown / self.picture.shape[0]))
            # The line under the slice, with a grip in the middle: drag it to make the
            # slice taller or shorter.
            with dpg.drawlist(width=VIEW_W, height=DIVIDER_H, tag="divider"):
                mid = DIVIDER_H / 2
                gap = 22  # pixels the line stops short of the middle, either side of the grip
                for k, (x0, x1) in enumerate([(0, VIEW_W / 2 - gap), (VIEW_W / 2 + gap, VIEW_W)]):
                    dpg.draw_line((x0, mid), (x1, mid), color=DIVIDER_COLOURS[0], tag=f"divider line {k}")
                for k in (-1, 0, 1):
                    dpg.draw_circle((VIEW_W / 2 + 9 * k, mid), 2, color=DIVIDER_COLOURS[0],
                                    fill=DIVIDER_COLOURS[0], tag=f"divider dot {k}")
            # The controls take whatever height the slice leaves, and scroll if that is
            # not enough for them.
            with dpg.child_window(border=False, height=-1, tag="panel"):
                with dpg.group(horizontal=True):
                    with dpg.child_window(width=430, height=390, border=False):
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
            (1 - (my - y0) / self.view_h) * self.river.view_height,
        )

    def handle_mouse(self):
        at = self.pointer()
        down = dpg.is_mouse_button_down(dpg.mvMouseButton_Left)
        right = dpg.is_mouse_button_down(dpg.mvMouseButton_Right)
        rocks = self.rocks
        # The line under the slice: drag it to make the slice taller or shorter.
        mx, my = dpg.get_mouse_pos(local=False)
        x0, y0 = dpg.get_item_rect_min("river")
        dx0, dy0 = dpg.get_item_rect_min("divider")
        over = -2 <= my - dy0 <= DIVIDER_H + 2 and 0 <= mx - dx0 <= VIEW_W
        if down and not self.was_down and over:
            self.resizing = True
            self.grip = my - (y0 + self.view_h)  # so the line does not jump to the cursor
        elif not down and self.river.view_height > self.tallest_view() + 1e-6:
            self.set_view(self.river.view_height)  # the window was made shorter
        lit = bool(self.resizing or (over and not down))
        if lit != self.divider_lit:
            self.divider_lit = lit
            for k in (0, 1):
                dpg.configure_item(f"divider line {k}", color=DIVIDER_COLOURS[lit])
            for k in (-1, 0, 1):
                dpg.configure_item(f"divider dot {k}", color=DIVIDER_COLOURS[lit], fill=DIVIDER_COLOURS[lit])
        if self.resizing:
            if down:
                self.set_view((my - self.grip - y0) / VIEW_W * self.river.length)
            self.resizing = down
            self.was_down = down
            return
        if down and not self.was_down and at is not None:
            lx, lz = self.listener()
            self.moving_listener = abs(at[0] - lx) < GRAB and abs(at[1] - lz) < GRAB
            if not self.moving_listener and at[0] < GRAB:
                reach = [abs(at[1] - z) for z in self.river.inflow()]
                if min(reach) < GRAB:
                    self.moving_inflow = int(np.argmin(reach))
        if self.moving_listener:
            if down and at is not None:
                self.place_listener(*at)
            self.moving_listener = down
        elif self.moving_inflow is not None:
            if down and at is not None:
                self.place_inflow(self.moving_inflow, at[1])
            if not down:
                self.moving_inflow = None
        elif at is not None:
            under = rocks.rock_at(*at)
            remove = dpg.is_mouse_button_double_clicked(dpg.mvMouseButton_Left) or (
                right and not self.was_right
            )
            if remove and under is not None and not rocks.painting:
                self.let_go()
                rocks.remove(under)
            elif down and not self.was_down and under is not None:
                x, z = rocks.position(under)
                self.grabbed = (rocks.rocks[under], at[0] - x, at[1] - z)
                rocks.hold(under)
            elif down and self.grabbed is not None:
                rock, ox, oz = self.grabbed
                if rock in rocks.rocks:
                    rocks.move(rocks.rocks.index(rock), at[0] - ox, at[1] - oz)
                else:  # it broke up or wore away while held
                    self.grabbed = None
            elif down and (rocks.painting or not self.was_down):
                rocks.paint(at[0], at[1], self.params["brush"] / 100)
        if not down:
            self.let_go()
            rocks.finish_stroke()
        self.was_down, self.was_right = down, right

    def let_go(self):
        if self.grabbed is not None:
            rock = self.grabbed[0]
            if rock in self.rocks.rocks:
                self.rocks.hold(self.rocks.rocks.index(rock), False)
            self.grabbed = None

    # ---- each frame ----

    def advance(self):
        """Simulate as much water time as has passed, and hand the result to the synth."""
        now = time.perf_counter()
        elapsed = min(now - self.last, 0.25)
        self.last = now
        self.owed += elapsed
        # Usually four steps a frame. When frames run long, take a few more and then
        # longer ones, rather than ever more steps: that would only make frames longer.
        steps = min(int(self.owed / STEP), MAX_STEPS)
        dt = min(self.owed / steps, MAX_STEP) if steps else 0.0
        for _ in range(steps):
            self.river.step(dt)
        self.owed -= steps * dt
        if self.owed > STEP:  # still behind; let the water run slow rather than catch up
            self.owed = 0.0
        if elapsed > 0:
            self.pace += (steps * dt / elapsed - self.pace) * 0.05
        self.frame += 1
        if self.river.eroding and self.frame % ERODE_EVERY == 0:
            self.rocks.erode()
        if steps:
            self.hear_from_listener()
            scene, bubbles = self.coupling.update()
            p = self.params
            self.engine.send(scene=scene, bubbles=bubbles, gain=p["gain"],
                             tone=(round(p["bass"]), round(p["mid"]), round(p["treble"])))
            self.rocks.step(steps * dt, self.coupling.kind)

    def tallest_view(self):
        """How tall the slice can be, m: as tall as fits in the window with some of the
        controls still showing, within VIEW_HEIGHTS."""
        room = dpg.get_viewport_client_height() - dpg.get_item_rect_min("river")[1] - DIVIDER_H - PANEL_MIN
        fits = room / VIEW_W * self.river.length
        return min(max(fits, VIEW_HEIGHTS[0]), VIEW_HEIGHTS[1])

    def set_view(self, height):
        """Make the slice this tall, m. The window stays as it is: the controls under
        the slice get what is left of it."""
        river = self.river
        if not river.set_view(min(max(height, VIEW_HEIGHTS[0]), self.tallest_view())):
            return
        self.rocks.reframe()
        self.shown = river.view_nz * RENDER_SCALE
        self.view_h = round(VIEW_W * river.view_nz / river.nx)
        dpg.configure_item("river", height=self.view_h, uv_max=(1, self.shown / self.picture.shape[0]))

    def place_inflow(self, mark, z):
        """Move the bottom (0) or top (1) of the inflow pipe to height z. The other end
        stays put, and the two cannot cross."""
        river = self.river
        low, high = river.inflow()
        gap = 2 * river.dx
        if mark == 0:
            river.set_inflow(min(z, high - gap), high)
        else:
            river.set_inflow(low, max(z, low + gap))

    def mark_inflow(self):
        """Draw a half-dot on the left edge at the bottom and at the top of the inflow."""
        scale = RENDER_SCALE / self.river.dx  # pixels per metre
        r = 3
        dz, dx = np.mgrid[-r : r + 1, 0 : r + 1]
        dot = dx**2 + dz**2 <= r * r
        for z in self.river.inflow():
            row = min(max(self.shown - 1 - int(z * scale), r), self.shown - 1 - r)
            self.picture[row - r : row + r + 1, : r + 1, :3][dot] = (1.0, 0.85, 0.3)

    def listener(self):
        """Where the listener is in the slice, metres from its bottom-left corner.
        (They also stand LISTENER_DISTANCE toward you, out of the picture.)"""
        return self.listener_at

    def place_listener(self, x, z):
        """They can go anywhere in the picture above the bed."""
        river = self.river
        x = min(max(x, 0.0), river.length)
        self.listener_at = (x, min(max(z, river.bed_height(x) + 0.04), river.view_height))

    def hear_from_listener(self):
        """Tell the synth where the listener is, as it wants it: how far along the
        stream, and how high above the water there. The synth has no notion of
        listening from under water, so below the surface counts as just above it."""
        river = self.river
        self.place_listener(*self.listener_at)  # the bed may have moved under them
        x, z = self.listener_at
        stretch = min(int(x / river.length * river.bins), river.bins - 1)
        surface = river.bed_height(x) + self.coupling.water[stretch]
        self.coupling.along = x - river.length / 2
        self.coupling.height = max(round(z - surface, 2), 0.02)

    def mark_listener(self):
        """Draw a cross at the listener."""
        rows, columns = self.shown, self.picture.shape[1]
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
        self.picture[: self.shown, :, :3] = self.river.draw()
        # The row under the last one shown is blended into the picture's bottom edge
        # when it is scaled up; keep it the same as the row above.
        self.picture[self.shown : self.shown + 1] = self.picture[self.shown - 1]
        self.mark_listener()
        self.mark_inflow()
        dpg.set_value("picture", self.picture)
        e = self.engine
        e.poll()
        self.spectrogram.update()
        spl = 10 * np.log10(max(e.mean_square, 1e-20) / P_REF**2)
        dpg.set_value(
            "readout",
            f"{spl:.1f} dB SPL at the listener\n"
            f"{self.coupling.air_flux * 1e6:,.0f} mL/s of air entrained\n"
            f"{e.bubble_rate:,.0f} bubbles per second\n"
            f"{e.voices} bubbles ringing individually\n"
            f"{self.pace:.2f}x real time for the water\n"
            f"{e.load * 100:.0f}% synth load\n"
            f"{e.underruns} audio underruns",
        )


def hush_glfw():
    """On some Macs the window library prints "Glfw Error 65544: Cocoa: Cannot query
    workarea without screen" every frame, though nothing is wrong. Pass everything else
    written to stderr through and drop those lines."""
    sys.stderr.flush()
    real = os.dup(2)
    read, write = os.pipe()
    os.dup2(write, 2)
    os.close(write)

    def forward(chunk):
        keep = [line for line in chunk.splitlines(keepends=True) if b"Glfw Error 65544" not in line]
        os.write(real, b"".join(keep))

    def pump():
        pending = b""
        while chunk := os.read(read, 65536):
            *lines, pending = (pending + chunk).split(b"\n")
            if lines:
                forward(b"\n".join(lines) + b"\n")

    threading.Thread(target=pump, daemon=True).start()

    def restore():  # so that a traceback on the way out is not lost in the pipe
        sys.stderr.flush()
        os.dup2(real, 2)
        os.set_blocking(read, False)
        try:
            forward(os.read(read, 1 << 20))
        except BlockingIOError:
            pass

    atexit.register(restore)


def main():
    parser = argparse.ArgumentParser(description="ebb: a slice of stream you can listen to")
    parser.add_argument("--arch", choices=["gpu", "cpu", "cuda", "vulkan", "metal"],
                        help="where the water is computed (default: gpu, whichever kind is there)")
    parser.add_argument("--mute", action="store_true", help="run without an audio device")
    parser.add_argument("--frames", type=int, help="exit after this many frames")
    args = parser.parse_args()

    app = App(arch=args.arch)
    app.engine.start(mute=args.mute)  # before the hush, so its process keeps the real stderr
    if sys.platform == "darwin":
        hush_glfw()
    try:
        dpg.create_context()
        # Sliders and buttons act here, between frames. Left to itself the window runs
        # them on a thread of its own, where they would change the rocks mid-step.
        dpg.configure_app(manual_callback_management=True)
        app.build()
        dpg.create_viewport(title="ebb", width=VIEW_W + 30, height=app.view_h + PANEL_H,
                            y_pos=40, min_width=VIEW_W + 30, min_height=500)
        dpg.setup_dearpygui()
        dpg.show_viewport()
        dpg.set_primary_window("main", True)
        frame = 0
        while dpg.is_dearpygui_running() and (args.frames is None or frame < args.frames):
            dpg.run_callbacks(dpg.get_callback_queue() or [])
            app.update()
            dpg.render_dearpygui_frame()
            frame += 1
    finally:
        app.engine.stop()
        dpg.destroy_context()


if __name__ == "__main__":
    main()
