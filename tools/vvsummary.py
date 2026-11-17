#!/usr/bin/env python3
"""Summarises vvcheck.py output: one line per stream, PLPs that do not match."""
import re
import sys
from collections import OrderedDict

streams = OrderedDict()
for line in open(sys.argv[1]):
    m = re.match(r'(VV\S+)\s+PLP\s+(\S+) frames\s+(\S+)\s+out\s+(\d+)\s+matched\s+([\d.]+)%\s+coverage\s+([\d.]+)%\s+\|\s*(.*)', line)
    if not m:
        continue
    name, plp, frames, out, matched, cover, rest = m.groups()
    err = re.search(r'(\d+) packets \((\d+) with errors\)', rest)
    bch = re.search(r'BCH failed (\d+)', rest)
    ok = int(out) > 0 and float(matched) >= 99.99 and (err is None or err.group(2) == '0') and (bch is None or bch.group(1) == '0')
    streams.setdefault(name, []).append((plp, ok, float(matched), float(cover), rest))
good = sum(all(p[1] for p in v) for v in streams.values())
print(f'{good}/{len(streams)} streams fully decoded (all PLPs bit exact)')
for name, plps in streams.items():
    bad = [p for p in plps if not p[1]]
    if bad:
        cfg = re.search(r'K\d+ GI \S+ PP\d', plps[0][4])
        print(f'{name:24} {len(bad)}/{len(plps)} PLPs bad  {cfg.group(0) if cfg else ""}')
        for plp, _, matched, cover, rest in bad:
            print(f'    PLP {plp:>2}: matched {matched:6.2f}% coverage {cover:6.2f}%  {rest[-80:]}')
