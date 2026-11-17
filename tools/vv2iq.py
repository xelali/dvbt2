#!/usr/bin/env python3
"""Converts DVB-T2 V&V reference stream test points into decoder inputs.

  vv2iq.py iq  TP19.txt out.cf32 [repeats] [snr_db]
      modulator output (test point 19, elementary period samples) to cf32, the T2 frames
      repeated `repeats` times (default 4, the streams hold one or two frames) after 20 ms
      of noise; optional white noise at `snr_db`. Writes the out.cf32.txt sidecar.
  vv2iq.py ts  TP01.txt out.ts
      input transport stream (test point 01, hex bytes) to a binary file.
"""
import sys
import numpy as np


def blocks(path):
    """Yields lists of data lines per '# block' of a test point file."""
    cur = None
    with open(path) as f:
        for line in f:
            if line.startswith('%'):
                continue
            if line.startswith('#'):
                if 'block' in line:
                    if cur is not None:
                        yield cur
                    cur = []
                continue
            s = line.strip()
            if s and cur is not None:
                cur.append(s)
    if cur:
        yield cur


def iq(src, dst, repeats=4, snr=None, rate=64e6 / 7):
    data = np.loadtxt((l for l in open(src) if not l.startswith(('%', '#'))), dtype=np.float64)
    x = (data[:, 0] + 1j * data[:, 1]).astype(np.complex64)
    p = np.mean(np.abs(x) ** 2)
    rng = np.random.default_rng(1)
    pad = int(0.02 * rate)
    sig = np.concatenate([np.zeros(pad, np.complex64)] + [x] * repeats + [np.zeros(pad, np.complex64)])
    n0 = p * 10 ** (-(snr if snr is not None else 60) / 10)
    sig = sig + (rng.normal(size=sig.size) + 1j * rng.normal(size=sig.size)) * np.sqrt(n0 / 2)
    sig.astype(np.complex64).tofile(dst)
    with open(dst + '.txt', 'w') as f:
        f.write(f'format=cf32\nsample_rate={rate:.3f}\n')
    print(f'{x.size} samples per repeat, {sig.size} total, power {p:.3f}')


def ts(src, dst):
    out = bytearray()
    for b in blocks(src):
        out += bytes.fromhex(''.join(b))
    open(dst, 'wb').write(out)
    print(f'{len(out)} bytes, {len(out) / 188:.1f} packets')


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'iq':
        iq(a[1], a[2], int(a[3]) if len(a) > 3 else 4, float(a[4]) if len(a) > 4 else None,
           float(a[5]) if len(a) > 5 else 64e6 / 7)
    else:
        ts(a[1], a[2])
