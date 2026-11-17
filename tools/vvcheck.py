#!/usr/bin/env python3
"""Decodes DVB-T2 V&V reference streams and compares the TS output with the reference input.

  vvcheck.py [-j N] [-snr dB] work_dir stream.zip...

For each stream (the inner <name>_CSP.zip of dvb-t2_all_reference_streams.zip): test point 19
(modulator output) is converted to cf32 (tools/vv2iq.py; frames repeated to at least four),
decoded with target/release/dvbt2-decode for every PLP that has a test point 01 file, and the
output packets are looked up in the reference TS. Prints one line per PLP:
  stream PLP  frames  out packets  matched (% of output found in the reference)
  coverage (% of reference packets found in the output)  decoder summary
"""
import math
import os
import re
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DECODER = os.environ.get('DVBT2_DECODER', os.path.join(ROOT, 'target/release/dvbt2-decode'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vv2iq  # noqa: E402


def read_iq(path):
    """Samples of a complex test point file, and the number of T2 frames in it."""
    frames = 0
    with open(path, 'rb') as f:
        text = f.read()
    frames = text.count(b'# frame')
    body = re.sub(rb'^[%#].*$', b'', text, flags=re.M)
    v = np.array(body.split(), dtype=np.float64)
    return (v[0::2] + 1j * v[1::2]).astype(np.complex64), frames


def bandwidth(name):
    m = re.search(r'(\d+)MHZ', name)
    return float(m.group(1)) if m else 8.0


def run(zpath, work, snr):
    name = os.path.basename(zpath).replace('_CSP.zip', '')
    d = os.path.join(work, name)
    os.makedirs(d, exist_ok=True)
    iq = os.path.join(d, 'tp19.cf32')
    lines = []
    with zipfile.ZipFile(zpath) as z:
        tp01 = sorted(n for n in z.namelist() if '/' in n and re.search(r'_TP01(PLP\d+)?_', n))
        tp19 = sorted(n for n in z.namelist() if re.search(r'_TP19(Tx\d)?_', n))
        refs = {}
        for n in tp01:
            ts = os.path.join(d, os.path.basename(n).replace('.txt', '.ts'))
            if not os.path.exists(ts):
                z.extract(n, d)
                with open(os.devnull, 'w') as null:
                    stdout, sys.stdout = sys.stdout, null
                    try:
                        vv2iq.ts(os.path.join(d, n), ts)
                    finally:
                        sys.stdout = stdout
                os.remove(os.path.join(d, n))
            m = re.search(r'_TP01PLP(\d+)', n)
            refs[int(m.group(1)) if m else None] = ts
        bw = bandwidth(name)
        rate = {8.0: 64e6 / 7, 7.0: 8e6, 6.0: 48e6 / 7, 5.0: 40e6 / 7, 10.0: 80e6 / 7}[bw]
        if not os.path.exists(iq):
            x = None
            frames = 0
            for n in tp19:
                z.extract(n, d)
                y, frames = read_iq(os.path.join(d, n))
                os.remove(os.path.join(d, n))
                x = y if x is None else x + y  # MISO: both transmitters
            reps = max(1, math.ceil(4 / max(frames, 1)))
            pad = np.zeros(int(0.02 * rate), np.complex64)
            sig = np.concatenate([pad] + [x] * reps + [pad])
            p = np.mean(np.abs(x) ** 2)
            n0 = p * 10 ** (-(snr if snr is not None else 60) / 10)
            rng = np.random.default_rng(1)
            sig = sig + ((rng.normal(size=sig.size) + 1j * rng.normal(size=sig.size)) * np.sqrt(n0 / 2)).astype(np.complex64)
            sig.astype(np.complex64).tofile(iq)
            with open(iq + '.txt', 'w') as f:
                f.write(f'format=cf32\nsample_rate={rate:.3f}\nframes={frames}\nrepeats={reps}\n')
    meta = dict(l.strip().split('=') for l in open(iq + '.txt') if '=' in l)
    ids = []
    if any(p is not None for p in refs):
        # PLP ids in L1-post order: test point 01 file PLPn is the n-th PLP
        try:
            r = subprocess.run([DECODER, '-v', '-q', '-b', f'{bw:g}', '-o', os.devnull, iq], capture_output=True, text=True, timeout=600)
            ids = [int(m) for m in re.findall(r'^  PLP\s+(\d+):', r.stderr, flags=re.M)]
        except subprocess.TimeoutExpired:
            pass
    for plp, ref in sorted(refs.items(), key=lambda r: -1 if r[0] is None else r[0]):
        best = None
        cands = [None] if plp is None else ([ids[plp - 1]] if plp <= len(ids) else []) + [plp - 1, plp]
        for p in dict.fromkeys(cands):
            out = os.path.join(d, f'out{"" if p is None else p}.ts')
            args = [DECODER, '-v', '-q', '-b', f'{bw:g}', '-o', out] + ([] if p is None else ['-p', str(p)]) + [iq]
            try:
                r = subprocess.run(args, capture_output=True, text=True, timeout=600)
                log, code = r.stderr, r.returncode
            except subprocess.TimeoutExpired as e:
                log, code = (e.stderr or b'').decode(errors='replace') + '\ntimeout', 'timeout'
            with open(out + '.log', 'w') as f:
                f.write(log)
            res = compare(ref, out) if code == 0 and os.path.exists(out) else (0, 0.0, 0.0)
            if best is None or res[1] * res[0] > best[0][1] * best[0][0]:
                best = (res, log, code)
            if res[0] and res[1] > 0.99:
                break
        (npk, matched, cover), log, code = best
        summary = []
        for pat in (r'T2 frame: (.*)', r'unsupported.*', r'timeout', r'(BCH failed \d+)', r'TS: .*?(\d+ packets \(\d+ with errors\))', r'panicked.*'):
            m = re.findall(pat, log)
            if m:
                summary.append(m[0] if isinstance(m[0], str) else m[0][0])
        if code not in (0, None):
            summary.append(f'exit {code}')
        lines.append(f'{name:24} PLP {"-" if plp is None else plp:>2} frames {meta.get("frames", "?"):>3}x{meta.get("repeats", "?")} '
                     f'out {npk:6d}  matched {100 * matched:6.2f}%  coverage {100 * cover:6.2f}%  | {"; ".join(summary)}')
    return '\n'.join(lines)


def compare(ref, out):
    r = open(ref, 'rb').read()
    o = open(out, 'rb').read()
    rp = {r[i:i + 188] for i in range(0, len(r) - 187, 188)}
    op = [o[i:i + 188] for i in range(0, len(o) - 187, 188)]
    if not op:
        return (0, 0.0, 0.0)
    matched = sum(p in rp for p in op) / len(op)
    cover = len(rp & set(op)) / max(len(rp), 1)
    return (len(op), matched, cover)


def main():
    a = sys.argv[1:]
    jobs, snr = 4, None
    while a and a[0].startswith('-'):
        if a[0] == '-j':
            jobs = int(a[1])
        elif a[0] == '-snr':
            snr = float(a[1])
        a = a[2:]
    work, zips = a[0], a[1:]
    with ThreadPoolExecutor(jobs) as ex:
        for line in ex.map(lambda z: run(z, work, snr), zips):
            print(line, flush=True)


if __name__ == '__main__':
    main()
