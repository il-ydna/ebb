"""Stand-in for the fluid sim: a row of "rocks", each an emitter whose air flux pulses
at its vortex-shedding frequency. Drives the synth lab and the offline renderer."""

import math
import random

from .synth import Emitter, Scene

# Lab parameters, in the units the sliders show:
#   flux mL/s (all sources together) · dissipation W/kg · a_max mm · depth mm
#   rise m/s · eps % · sources count · speed m/s · pulse 0..1 · jitter 0..1
#   distance m · height m · gain dB
PRESETS = {
    "trickle": dict(
        label="Trickle",
        flux=0.4, dissipation=1, a_max=3, depth=10, rise=0.25, eps=2,
        sources=2, speed=0.4, pulse=0.7, jitter=0.5, distance=0.5, height=0.4, gain=12,
    ),
    "babble": dict(
        label="Babbling creek",
        flux=6, dissipation=2, a_max=7, depth=40, rise=0.25, eps=2,
        sources=5, speed=0.8, pulse=0.8, jitter=0.4, distance=1.5, height=1, gain=14,
    ),
    "riffle": dict(
        label="Riffle",
        flux=40, dissipation=10, a_max=3, depth=20, rise=0.2, eps=2,
        sources=8, speed=1.5, pulse=0.4, jitter=0.6, distance=2, height=1.2, gain=14,
    ),
    "hose": dict(
        label="Hose on water",
        flux=80, dissipation=100, a_max=0.8, depth=15, rise=0.1, eps=2,
        sources=1, speed=1, pulse=0, jitter=0, distance=1, height=1, gain=10,
    ),
    "waterfall": dict(
        label="Small waterfall",
        flux=1500, dissipation=30, a_max=12, depth=150, rise=0.25, eps=2,
        sources=6, speed=2, pulse=0.25, jitter=0.8, distance=3, height=1.5, gain=4,
    ),
}

MAX_ROCKS = 8
STROUHAL = 0.2
WIDTH = 2.0  # m, span of the sources across the listener's view


class RockDriver:
    def __init__(self, seed=7):
        self.rand = random.Random(seed)
        self.rocks = [
            dict(
                diameter=0.08 * 5 ** self.rand.random(),  # 8 to 40 cm
                weight=0.5 + self.rand.random(),
                offset=self.rand.random() - 0.5,
                phase=self.rand.random() * 2 * math.pi,
                wobble=0.0,  # slow random walks that keep the pulsing from being metronomic
                swell=0.0,
            )
            for _ in range(MAX_ROCKS)
        ]

    def step(self, p, dt):
        """Advance by dt seconds and return the Scene for BubbleSynth.set_scene."""
        n = max(1, min(MAX_ROCKS, round(p["sources"])))
        rocks = self.rocks[:n]
        weight_sum = sum(rock["weight"] for rock in rocks)
        emitters = []
        for i, rock in enumerate(rocks):
            kick = math.sqrt(dt) * self.rand.uniform(-1, 1)
            rock["wobble"] += -rock["wobble"] * dt + 3 * kick
            rock["swell"] += -0.5 * rock["swell"] * dt + 2 * math.sqrt(dt) * self.rand.uniform(-1, 1)
            shed = STROUHAL * p["speed"] / rock["diameter"]
            rock["phase"] += 2 * math.pi * shed * dt * max(0.1, 1 + 0.4 * p["jitter"] * rock["wobble"])
            s = 0.5 + 0.5 * math.sin(rock["phase"])
            pulse = 1 - p["pulse"] + p["pulse"] * s * s / 0.375  # mean 1 over a cycle
            swell = math.exp(0.5 * p["jitter"] * rock["swell"])
            emitters.append(
                Emitter(
                    x=0.0 if n == 1 else WIDTH * ((i + 0.5 + 0.6 * rock["offset"]) / n - 0.5),
                    y=p["distance"],
                    flux=p["flux"] * 1e-6 * rock["weight"] / weight_sum * pulse * swell,
                    dissipation=p["dissipation"],
                    a_max=p["a_max"] * 1e-3,
                    depth_min=1e-3,
                    depth_max=p["depth"] * 1e-3,
                    rise=p["rise"],
                    eps=p["eps"] * 1e-2,
                )
            )
        return Scene(listener=(0.0, 0.0, p["height"]), emitters=tuple(emitters))
