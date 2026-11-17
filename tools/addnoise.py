#!/usr/bin/env python3
"""Adds white Gaussian noise to a cs16 capture: addnoise.py <in> <out> <snr dB> [seconds].

The SNR is relative to the signal power in the central 7.6 MHz (measured as in-band power
minus the noise floor seen outside the channel), over the full input bandwidth noise is
white, so the in-channel SNR after adding noise is about the given value (the capture's own
noise adds on top). The sidecar is copied.
"""
import shutil
import sys

import numpy as np

src, dst, snr_db = sys.argv[1], sys.argv[2], float(sys.argv[3])
secs = float(sys.argv[4]) if len(sys.argv) > 4 else None
meta = dict(l.split("=", 1) for l in open(src + ".txt").read().split() if "=" in l)
fs = float(meta.get("sample_rate", 9.2e6))
x = np.fromfile(src, dtype=np.int16, count=-1 if secs is None else int(secs * fs) * 2).astype(np.float32)
z = x[0::2] + 1j * x[1::2]

# PSD: in-band signal power and the noise density outside the channel
n = 4096
seg = z[: (len(z) // n) * n][: n * 400].reshape(-1, n) * np.hanning(n)
p = np.mean(np.abs(np.fft.fftshift(np.fft.fft(seg, axis=1), axes=1)) ** 2, axis=0)
f = (np.arange(n) - n / 2) * fs / n
inb = np.abs(f) < 3.8e6
floor = np.median(p[(np.abs(f) > 4.1e6) & (np.abs(f) < 0.48 * fs)]) if fs > 8.4e6 else 0.0
sig_density = np.mean(p[inb]) - floor              # per bin, signal only
noise_density = sig_density / 10 ** (snr_db / 10)
# white complex noise: density per bin equals its variance times the window energy
var = noise_density / np.sum(np.hanning(n) ** 2)
rng = np.random.default_rng(1)
z = z + np.sqrt(var / 2) * (rng.standard_normal(len(z)) + 1j * rng.standard_normal(len(z)))
out = np.empty(2 * len(z), dtype=np.float32)
out[0::2], out[1::2] = z.real, z.imag
np.clip(np.round(out), -32768, 32767).astype(np.int16).tofile(dst)
shutil.copy(src + ".txt", dst + ".txt")
print(f"{dst}: added noise for {snr_db} dB in-channel SNR "
      f"(capture: {10 * np.log10(sig_density / max(floor, 1e-30)):.1f} dB above the out-of-band floor)")
