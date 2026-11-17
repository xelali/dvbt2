#!/usr/bin/env python3
"""List the services (SDT) and programs (PAT/PMT stream types) of an MPEG-TS file."""
import sys, collections

def sections(path, want_pid, max_packets=400000):
    data = open(path, 'rb').read(188 * max_packets)
    buf = b''
    for i in range(0, len(data) - 187, 188):
        p = data[i:i + 188]
        if p[0] != 0x47 or p[1] & 0x80:
            continue
        pid = ((p[1] & 0x1f) << 8) | p[2]
        if pid != want_pid:
            continue
        pusi = p[1] & 0x40
        afc = (p[3] >> 4) & 3
        off = 4 + (1 + p[4] if afc & 2 else 0)
        pay = p[off:]
        if pusi:
            ptr = pay[0]
            if buf:
                yield buf + pay[1:1 + ptr]
            buf = pay[1 + ptr:]
        elif buf:
            buf += pay
        while len(buf) >= 3:
            l = ((buf[1] & 0x0f) << 8) | buf[2]
            if len(buf) < 3 + l:
                break
            yield buf[:3 + l]
            buf = buf[3 + l:]
            if buf[:1] == b'\xff':
                buf = b''

def text(b):
    if b and b[0] < 0x20:
        b = b[1:]
    return b.decode('latin-1', 'replace')

path = sys.argv[1]
services = {}
for s in sections(path, 0x11):
    if s[0] != 0x42:
        continue
    l = ((s[1] & 0x0f) << 8) | s[2]
    body = s[11:3 + l - 4]
    i = 0
    while i + 5 <= len(body):
        sid = (body[i] << 8) | body[i + 1]
        dl = ((body[i + 3] & 0x0f) << 8) | body[i + 4]
        d = body[i + 5:i + 5 + dl]
        j = 0
        while j + 2 <= len(d):
            tag, ln = d[j], d[j + 1]
            if tag == 0x48:
                pl = d[j + 3]
                prov = text(d[j + 4:j + 4 + pl])
                nl = d[j + 4 + pl]
                name = text(d[j + 5 + pl:j + 5 + pl + nl])
                services[sid] = (prov, name)
            j += 2 + ln
        i += 5 + dl
    if len(services) > 0 and len(services) >= 8:
        break
for sid, (prov, name) in sorted(services.items()):
    print(f"service {sid:5}: {name!r} ({prov})")
