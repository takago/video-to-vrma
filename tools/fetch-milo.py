#!/usr/bin/env python3
"""Install the original VRM-Motion-API sample, not a substitute avatar."""
import argparse
import json
from pathlib import Path
import re
import struct
from urllib.request import urlopen

DEST = Path(__file__).resolve().parents[1] / 'video_to_vrma' / 'milo.vrm'
MAX_BYTES = 32 * 1024 * 1024


def validate(data):
    if len(data) < 20 or len(data) > MAX_BYTES:
        raise ValueError('Invalid VRM size')
    magic, version, total, size, kind = struct.unpack_from('<4sIII4s', data)
    if (magic, version, total, kind) != (b'glTF', 2, len(data), b'JSON') or size > len(data) - 20:
        raise ValueError('Not a valid GLB header (possibly a Git LFS pointer)')
    doc = json.loads(data[20:20 + size])
    ext = doc.get('extensions', {})
    if not ('VRMC_vrm' in ext or 'VRM' in ext):
        raise ValueError('Not a VRM avatar')
    for item in doc.get('images', []) + doc.get('buffers', []):
        uri = item.get('uri')
        if uri is not None and not uri.startswith('data:'):
            raise ValueError('Sample VRM references an external resource')


def install(dest, source=None, ref='main'):
    if source is not None:
        data = Path(source).read_bytes()
    elif dest.is_file():
        data = dest.read_bytes()
    else:
        if not re.fullmatch(r'[A-Za-z0-9._-]+', ref):
            raise ValueError('Use a branch, tag or commit SHA without slashes')
        url = f'https://raw.githubusercontent.com/takago/VRM-Motion-API/{ref}/motion_api/ui/milo.vrm'
        with urlopen(url, timeout=60) as response:
            data = response.read(MAX_BYTES + 1)
    validate(data)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix('.vrm.tmp')
    tmp.write_bytes(data)
    tmp.replace(dest)
    print(f'Milo: {dest} ({len(data)} bytes)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='Original milo.vrm from a local VRM-Motion-API checkout')
    parser.add_argument('--ref', default='main', help='Upstream branch, tag or commit SHA')
    parser.add_argument('--output', type=Path, default=DEST)
    args = parser.parse_args()
    install(args.output, args.source, args.ref)
