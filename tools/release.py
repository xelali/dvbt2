#!/usr/bin/env python3
"""Build portable release binaries without local build paths (Python 3.9+)."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gui', action='store_true', help='also build the GUI (requires libmpv)')
    parser.add_argument('--target', help='installed Rust target triple; defaults to the host')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    host = next(line.split(': ', 1)[1] for line in subprocess.check_output(
        ['rustc', '-vV'], text=True).splitlines() if line.startswith('host: '))
    target = args.target or host
    sysroot = Path(subprocess.check_output(['rustc', '--print', 'sysroot'], text=True).strip())
    home = Path.home()
    cargo_home = Path(os.environ.get('CARGO_HOME', home / '.cargo')).resolve()
    # Later mappings take precedence: preserve useful source locations without
    # exposing the checkout, account name, dependency cache, or toolchain path.
    mappings = [(home, '/build'), (cargo_home, '/cargo'), (sysroot, '/rust'), (root, '/src')]
    flags = [f'--remap-path-prefix={path}={replacement}' for path, replacement in mappings]
    if target.startswith('x86_64-'):
        flags += ['-C', 'target-cpu=x86-64']
    flags += ['-C', 'debuginfo=0', '-C', 'strip=symbols']
    env = os.environ.copy()
    env.pop('RUSTFLAGS', None)
    env['CARGO_ENCODED_RUSTFLAGS'] = '\x1f'.join(flags)
    build = root / 'target' / 'distribution-build'
    command = ['cargo', 'build', '--release', '--locked', '--target', target,
               '--target-dir', str(build), '-p', 'dvbt2-cli']
    binaries = ['dvbt2-decode']
    if args.gui:
        command += ['-p', 'dvbt2-gui']
        binaries.append('dvbt2-gui')
    subprocess.run(command, cwd=root, env=env, check=True)
    suffix = '.exe' if 'windows' in target else ''
    artifacts = []
    for name in binaries:
        path = build / target / 'release' / (name + suffix)
        data = path.read_bytes()
        for local, _ in mappings:
            value = str(local)
            for spelling in {value, value.replace('\\', '/')}:
                if spelling.encode() in data or spelling.encode('utf-16-le') in data:
                    raise SystemExit(f'{name}: local build path remains; no artifacts exported')
        artifacts.append((path, hashlib.sha256(data).hexdigest()))
    # Export only checked artifacts; each variant has its own directory.
    dest = root / 'target' / 'dist' / target / ('gui' if args.gui else 'cli')
    dest.mkdir(parents=True, exist_ok=True)
    for path, _ in artifacts:
        shutil.copy2(path, dest / path.name)
    shutil.copy2(root / 'LICENSE', dest / 'LICENSE')
    shutil.copy2(root / 'README.md', dest / 'README.md')
    (dest / 'SHA256SUMS').write_text(''.join(f'{digest}  {path.name}\n' for path, digest in artifacts))
    print(f'Checked release artifacts: {dest.relative_to(root)}')


if __name__ == '__main__':
    main()
