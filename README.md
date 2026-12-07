# ebb

A toy river you can listen to. So far: the sound engine, driven by sliders instead of a
fluid sim.

Water is nearly silent; what you hear is air. Every bubble trapped under the surface
rings for a few milliseconds at a pitch set by its size (the Minnaert resonance, about
3.26 m/s divided by its radius). The synth adds up those rings, in pascals at a listener
above the water, from how much air is being entrained and how violently.

## Run

```sh
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'

.venv/bin/python -m ebb                 # synth lab: live audio, sliders, spectrogram
.venv/bin/python -m ebb.render --plot   # render every preset to out/*.wav + spectrograms
.venv/bin/python -m pytest
```

## Layout

- `ebb/physics.py`: bubble acoustics (pitch, damping, size distribution, path to the air).
- `ebb/synth.py`: `BubbleSynth`, which turns a `Scene` of air-entraining `Emitter`s into audio.
- `ebb/scenes.py`: presets, and a row of pulsing "rocks" standing in for the fluid sim.
- `ebb/app.py`: the lab window.
- `ebb/render.py`: offline rendering and analysis.
