# ebb

A toy river you can listen to: a side-on slice of stream that you put rocks in, with a
sound engine that works out what it would sound like.

Water is nearly silent; what you hear is air. Every bubble trapped under the surface
rings for a few milliseconds at a pitch set by its size (the Minnaert resonance, about
3.26 m/s divided by its radius). The fluid sim finds where the surface breaks and how
much air goes under; the synth adds up the rings of those bubbles, in pascals at a
listener above the water.

## Run

```sh
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'

.venv/bin/python -m ebb                 # the river: draw rocks, drag them, let them erode
.venv/bin/python -m ebb.lab             # the synth alone, driven by sliders
.venv/bin/python -m ebb.bake            # run the river offline to out/river.wav + .png
.venv/bin/python -m ebb.render --plot   # render the synth lab's presets to out/
.venv/bin/python -m pytest
```

In the river window: drag to draw a rock, drag a rock to move it, double-click it to
remove it. Drag the + to move the listener, the two marks on the left edge to set where
the water comes in, and the line under the picture to make the slice taller.

The water runs on the GPU by default (`--arch cpu` or `EBB_ARCH=cpu` to change that).

## Layout

- `ebb/sim.py`: `River`, a 2D incompressible fluid (particles on a grid) in real units.
- `ebb/rocks.py`: the rocks, as free-form shapes that can be painted, moved, worn away,
  and (with physics on) pushed around by the water as rigid bodies.
- `ebb/coupling.py`: turns the river's state into air-entraining `Emitter`s and
  individual bubbles for the synth.
- `ebb/physics.py`: bubble acoustics (pitch, damping, size distribution, path to the air).
- `ebb/synth.py`: `BubbleSynth`, which turns a `Scene` into audio.
- `ebb/audio.py`: plays the synth from a process of its own.
- `ebb/app.py`, `ebb/lab.py`, `ebb/ui.py`: the two windows and their shared widgets.
- `ebb/scenes.py`: the lab's presets and pulsing stand-in for the river.
- `ebb/bake.py`, `ebb/render.py`: offline rendering and plots.
