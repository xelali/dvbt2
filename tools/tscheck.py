#!/usr/bin/env python3
"""MPEG-TS sanity check: sync, TEI, continuity counter errors; optional comparison with a reference TS."""
import sys, collections, hashlib

def packets(path):
    data = open(path, 'rb').read()
    return [data[i:i + 188] for i in range(0, len(data) - 187, 188)]

def check(path):
    pk = packets(path)
    sync = sum(1 for p in pk if p[0] != 0x47)
    tei = sum(1 for p in pk if p[1] & 0x80)
    cc = {}
    cc_err = 0
    pids = collections.Counter()
    for p in pk:
        if p[0] != 0x47 or p[1] & 0x80:
            cc.clear()
            continue
        pid = ((p[1] & 0x1f) << 8) | p[2]
        pids[pid] += 1
        if pid == 0x1fff:
            continue
        afc = (p[3] >> 4) & 3
        c = p[3] & 15
        if pid in cc and afc & 1:
            if c != (cc[pid] + 1) & 15 and c != cc[pid]:
                cc_err += 1
        cc[pid] = c
    print(f"{path}: {len(pk)} packets, sync errors {sync}, TEI {tei}, CC errors {cc_err}, {len(pids)} PIDs")
    return pk

a = check(sys.argv[1])
if len(sys.argv) > 2:
    b = check(sys.argv[2])
    ha = collections.Counter(hashlib.md5(p).digest() for p in a if not p[1] & 0x80)
    hb = [hashlib.md5(p).digest() for p in b if not p[1] & 0x80]
    common = sum(1 for h in hb if ha[h] > 0)
    print(f"reference packets (without TEI) found in {sys.argv[1]}: {common}/{len(hb)}")
