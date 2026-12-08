# ebb

wondered how a brook babbles, so I made this. 

water doesn't make sound, the air bubbles resonate as their shapes wobble their way into spheres

so the project has two parts, a fluid sim to make the bubbles and a synth to convert said bubbles into sound.

paint rocks into your river to personalize its soundscape, then let the relentless stream erode your song until it all washes away,

then add some more rocks and do it all over again!

## Install and run

You need Python 3.10 to 3.13 and a GPU with current drivers. The water runs on Metal,
CUDA or Vulkan, whichever is there; no compiler or CUDA toolkit is needed.

### macOS

Apple silicon or Intel. The Python that comes with macOS is too old, so install one
first (here with [Homebrew](https://brew.sh)):

```sh
brew install python@3.12
python3.12 -m venv ~/ebb-env
~/ebb-env/bin/pip install https://github.com/il-ydna/ebb/archive/refs/heads/main.zip
~/ebb-env/bin/ebb
```

### Linux

The sound goes through PortAudio, which has to come from your distribution. On Debian
or Ubuntu:

```sh
sudo apt install python3-venv libportaudio2
python3 -m venv ~/ebb-env
~/ebb-env/bin/pip install https://github.com/il-ydna/ebb/archive/refs/heads/main.zip
~/ebb-env/bin/ebb
```

On Fedora the packages are `python3` and `portaudio`; on Arch, `python` and
`portaudio`. The GPU needs a working Vulkan driver, or an NVIDIA driver for CUDA.

### Windows

In PowerShell:

```powershell
winget install Python.Python.3.12
# open a new PowerShell window so that python is found, then:
py -m pip install https://github.com/il-ydna/ebb/archive/refs/heads/main.zip
py -m ebb
```

### All three

The first start takes a little longer while the water's code is compiled for your GPU.
If the GPU gives trouble, `--arch vulkan` or `--arch cuda` picks one by name, and
`--arch cpu` runs the water on the processor instead, slowly. `--mute` runs without a
sound device.

### Update

Run the install again with flags that make pip replace the copy it has. On macOS and
Linux:

```sh
~/ebb-env/bin/pip install --force-reinstall --no-deps --no-cache-dir https://github.com/il-ydna/ebb/archive/refs/heads/main.zip
```

On Windows:

```powershell
py -m pip install --force-reinstall --no-deps --no-cache-dir https://github.com/il-ydna/ebb/archive/refs/heads/main.zip
```

## Work on it

```sh
git clone https://github.com/il-ydna/ebb && cd ebb
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'       # on Windows: .venv\Scripts\pip

.venv/bin/python -m ebb                 # the river: draw rocks, drag them, let them erode
.venv/bin/python -m ebb.lab             # the synth alone, driven by sliders
.venv/bin/python -m ebb.bake            # run the river offline to out/river.wav + .png
.venv/bin/python -m ebb.render --plot   # render the synth lab's presets to out/
.venv/bin/python -m pytest
```

In the river window: drag to draw a rock, drag a rock to move it, double-click it to
remove it. Drag the + to move the listener, the two marks on the left edge to set where
the water comes in, and the line under the picture to make the slice taller. The bass,
mid and treble sliders colour what you hear; the level shown stays the stream's own.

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
