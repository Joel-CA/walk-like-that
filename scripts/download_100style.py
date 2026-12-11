#!/usr/bin/env python3
"""List/download official 100STYLE archives from Zenodo, verifying the record checksum."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', default='data/downloads')
    parser.add_argument('--file', help='Exact archive name printed by --list')
    parser.add_argument('--list', action='store_true')
    args = parser.parse_args()
    with urlopen('https://zenodo.org/api/records/8127870') as response:
        record = json.load(response)
    files = record['files']
    if args.list or not args.file:
        for item in files:
            print(f'{item["key"]}\t{item["size"]/1e9:.2f} GB')
        return
    item = next((item for item in files if item['key'] == args.file), None)
    if item is None:
        raise ValueError('Unknown archive name. Run with --list first.')
    destination = Path(args.destination)
    destination.mkdir(parents=True, exist_ok=True)
    output = destination/Path(item['key']).name
    algorithm, expected = item['checksum'].split(':', 1)
    digest = hashlib.new(algorithm)
    partial = output.with_suffix(output.suffix+'.part')
    with urlopen(item['links']['self']) as response, partial.open('wb') as handle:
        while block := response.read(1024*1024):
            handle.write(block)
            digest.update(block)
    if digest.hexdigest() != expected:
        partial.unlink()
        raise ValueError('Archive checksum mismatch')
    partial.replace(output)
    print(output)


if __name__ == '__main__':
    main()
