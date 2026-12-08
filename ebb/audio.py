"""Live playback of a BubbleSynth through the sound card.

The synth runs in a process of its own. Sharing one Python process with the fluid sim
and the window made audio blocks miss their deadlines.
"""

import multiprocessing as mp
import queue
import time

import numpy as np
from scipy import signal

from .synth import BubbleSynth

FS = 48000
BLOCK = 1024
HISTORY = 8192  # samples of recent output kept for the spectrogram
TONE_BANDS = (250.0, 1000.0, 4000.0)  # Hz: where bass ends, the middle of mid, where treble starts


def tone_filter(bass, mid, treble):
    """A three-band tone control: gains in dB for a low shelf, a broad bell and a high
    shelf at TONE_BANDS. Returns second-order sections for scipy.signal.sosfilt.
    (The usual "audio EQ cookbook" filters.)"""
    sections = []
    for kind, f, db in zip(("low", "bell", "high"), TONE_BANDS, (bass, mid, treble)):
        a = 10 ** (db / 40)
        w = 2 * np.pi * f / FS
        cos, sin = np.cos(w), np.sin(w)
        if kind == "bell":
            alpha = sin / (2 * 0.7)
            b = [1 + alpha * a, -2 * cos, 1 - alpha * a]
            den = [1 + alpha / a, -2 * cos, 1 - alpha / a]
        else:
            s = 1 if kind == "low" else -1  # the two shelves mirror each other
            edge = 2 * np.sqrt(a) * sin / np.sqrt(2)
            b = [a * ((a + 1) - s * (a - 1) * cos + edge),
                 s * 2 * a * ((a - 1) - s * (a + 1) * cos),
                 a * ((a + 1) - s * (a - 1) * cos - edge)]
            den = [(a + 1) + s * (a - 1) * cos + edge,
                   -s * 2 * ((a - 1) + s * (a + 1) * cos),
                   (a + 1) + s * (a - 1) * cos - edge]
        sections.append(np.array(b + den) / den[0])
    return np.array(sections)


def _serve(inbox, outbox, stop, mute):
    """Body of the audio process: apply messages, synthesise, play, report meters."""
    synth = BubbleSynth(FS)
    state = dict(gain=0.0, mean_square=0.0, load=0.0, underruns=0, tone=None,
                 tone_memory=np.zeros((3, 2, 2)))

    def block(outdata, frames, _time=None, status=None):
        started = time.perf_counter()
        if status is not None and status.output_underflow:
            state["underruns"] += 1
        while True:
            try:
                kind, value = inbox.get_nowait()
            except queue.Empty:
                break
            if kind == "scene":
                synth.set_scene(value)
            elif kind == "bubbles":
                synth.add_bubbles(**value)
            elif kind == "gain":
                state["gain"] = value
            elif kind == "tone":
                state["tone"] = tone_filter(*value) if any(value) else None
        pascals = synth.process(frames)
        # The tone control colours what is played and shown, not the level reported.
        heard = pascals
        if state["tone"] is not None:
            heard, state["tone_memory"] = signal.sosfilt(
                state["tone"], pascals, axis=0, zi=state["tone_memory"])
        out = np.tanh(heard * 10 ** (state["gain"] / 20)).astype(np.float32)
        outdata[:] = out

        k = min(1.0, frames / FS / 0.3)
        state["mean_square"] += ((pascals**2).sum(axis=1).mean() - state["mean_square"]) * k
        spent = (time.perf_counter() - started) / (frames / FS)
        state["load"] += (spent - state["load"]) * 0.1
        meters = dict(
            mean_square=state["mean_square"], load=state["load"], underruns=state["underruns"],
            bubble_rate=synth.bubble_rate, voices=synth.nv, split_radius=synth.split_radius,
        )
        try:
            outbox.put_nowait((out.mean(axis=1), meters))
        except queue.Full:
            pass  # nobody is watching; the sound matters more than the meters

    # Stop when told to, or when the window's process has gone without saying so.
    parent = mp.parent_process()

    def running():
        return not stop.is_set() and (parent is None or parent.is_alive())

    if mute:
        scratch = np.zeros((BLOCK, 2), dtype=np.float32)
        due = time.perf_counter()
        while running():
            block(scratch, BLOCK)
            due += BLOCK / FS
            time.sleep(max(0.0, due - time.perf_counter()))
    else:
        import sounddevice as sd

        with sd.OutputStream(samplerate=FS, channels=2, blocksize=BLOCK, dtype="float32",
                             latency="high", callback=block):
            while running():
                stop.wait(0.5)
    # Leave at once, even with meter readings still queued for a window that has gone.
    outbox.cancel_join_thread()


class Engine:
    """The window's handle on the audio process."""

    def __init__(self):
        self.ring = np.zeros(HISTORY, dtype=np.float32)  # recent output, mono
        self.ring_pos = 0
        self.mean_square = 0.0  # Pa^2 at the listener, smoothed
        self.load = 0.0  # fraction of real time spent synthesising
        self.underruns = 0
        self.bubble_rate = 0.0
        self.voices = 0
        self.split_radius = np.inf
        self._process = None

    def start(self, mute=False):
        ctx = mp.get_context("spawn")
        self._inbox = ctx.Queue()
        self._outbox = ctx.Queue(maxsize=64)
        self._stop = ctx.Event()
        self._process = ctx.Process(
            target=_serve, args=(self._inbox, self._outbox, self._stop, mute), daemon=True
        )
        self._process.start()

    def send(self, scene=None, bubbles=None, gain=None, tone=None):
        """tone is (bass, mid, treble) in dB; see tone_filter."""
        if scene is not None:
            self._inbox.put(("scene", scene))
        if bubbles is not None:
            self._inbox.put(("bubbles", bubbles))
        if gain is not None:
            self._inbox.put(("gain", gain))
        if tone is not None and tone != getattr(self, "_tone", None):
            self._tone = tone
            self._inbox.put(("tone", tone))

    def poll(self):
        """Collect what the audio process has reported since the last call."""
        while True:
            try:
                samples, meters = self._outbox.get_nowait()
            except queue.Empty:
                return
            idx = (self.ring_pos + np.arange(len(samples))) % HISTORY
            self.ring[idx] = samples
            self.ring_pos = (self.ring_pos + len(samples)) % HISTORY
            self.__dict__.update(meters)

    def recent(self, n):
        idx = (self.ring_pos - n + np.arange(n)) % HISTORY
        return self.ring[idx]

    def stop(self):
        if self._process is not None:
            self._stop.set()
            self._process.join(timeout=2)
            if self._process.is_alive():
                self._process.terminate()
            self._process = None
