#!/usr/bin/env python3
"""Puts a cs16 capture through a moving two-path channel: movingchannel.py <in> <out> <Doppler Hz> [seconds].

The signal plus an echo 2 us later at -3 dB whose gain is Rayleigh fading (16 scatterers,
seed 7, gain updated every 64 samples): the same channel as `MovingChannel` in
tests/recordings.rs, as a file for other receivers. The sidecar is copied.
"""
import sys

import numpy as np

src, dst, doppler = sys.argv[1], sys.argv[2], float(sys.argv[3])
secs = float(sys.argv[4]) if len(sys.argv) > 4 else None
meta_text = open(src + ".txt").read()
meta = dict(l.split("=", 1) for l in meta_text.split() if "=" in l)
fs = float(meta.get("sample_rate", 9.2e6))
x = np.fromfile(src, dtype=np.int16, count=-1 if secs is None else int(secs * fs) * 2)
x = x.astype(np.float32).view(np.complex64)
n = len(x)

state = 7
def rnd():
    global state
    state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
    return (state >> 11) / float(1 << 53)

scatterers = []
for _ in range(16):
    w = np.cos(2 * np.pi * rnd()) * 2 * np.pi * doppler / fs
    scatterers.append((w, 2 * np.pi * rnd()))
t = np.arange(0, n, 64, dtype=np.float64)
amp = np.sqrt(0.5 / len(scatterers))
gain = np.repeat(sum(amp * np.exp(1j * (w * t + p)) for w, p in scatterers).astype(np.complex64), 64)[:n]
delay = int(round(2e-6 * fs))
y = x.copy()
y[delay:] += gain[delay:] * x[:-delay]
np.clip(np.rint(y.view(np.float32)), -32768, 32767).astype(np.int16).tofile(dst)
lines = [f"samples={n}" if l.startswith("samples=") else l for l in meta_text.splitlines()]
open(dst + ".txt", "w").write("\n".join(lines) + "\n")
