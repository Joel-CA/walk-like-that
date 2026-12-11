#!/usr/bin/env python3
"""List and download AMASS datasets using registered credentials.

Credentials should be provided via environment variables AMASS_USERNAME and
AMASS_PASSWORD, or via command-line arguments. Never hardcode or commit credentials.
"""
import argparse
import os
import re
import sys
from pathlib import Path
import requests

AMASS_BASE = 'https://amass.is.tue.mpg.de'
DOWNLOAD_BASE = 'https://download.is.tue.mpg.de'

SUBSET_MAPPING = {
    'ACCAD': 'amass_per_dataset/smplh/gender_specific/mosh_results/ACCAD.tar.bz2',
    'BMLhandball': 'amass_per_dataset/smplh/gender_specific/mosh_results/BMLhandball.tar.bz2',
    'BMLmovi': 'amass_per_dataset/smplh/gender_specific/mosh_results/BMLmovi.tar.bz2',
    'BMLrub': 'amass_per_dataset/smplh/gender_specific/mosh_results/BMLrub.tar.bz2',
    'CMU': 'amass_per_dataset/smplh/gender_specific/mosh_results/CMU.tar.bz2',
    'CNRS': 'amass_per_dataset/smplx/gender_specific/mosh_results/CNRS.tar.bz2',
    'DanceDB': 'amass_per_dataset/smplh/gender_specific/mosh_results/DanceDB.tar.bz2',
    'DFaust': 'amass_per_dataset/smplh/gender_specific/mosh_results/DFaust.tar.bz2',
    'EKUT': 'amass_per_dataset/smplh/gender_specific/mosh_results/EKUT.tar.bz2',
    'EyesJapanDataset': 'amass_per_dataset/smplh/gender_specific/mosh_results/EyesJapanDataset.tar.bz2',
    'GRAB': 'amass_per_dataset/smplh/gender_specific/mosh_results/GRAB.tar.bz2',
    'HDM05': 'amass_per_dataset/smplh/gender_specific/mosh_results/HDM05.tar.bz2',
    'HUMAN4D': 'amass_per_dataset/smplh/gender_specific/mosh_results/HUMAN4D.tar.bz2',
    'HumanEva': 'amass_per_dataset/smplh/gender_specific/mosh_results/HumanEva.tar.bz2',
    'KIT': 'amass_per_dataset/smplh/gender_specific/mosh_results/KIT.tar.bz2',
    'MoSh': 'amass_per_dataset/smplh/gender_specific/mosh_results/MoSh.tar.bz2',
    'PosePrior': 'amass_per_dataset/smplh/gender_specific/mosh_results/PosePrior.tar.bz2',
    'SFU': 'amass_per_dataset/smplh/gender_specific/mosh_results/SFU.tar.bz2',
    'SOMA': 'amass_per_dataset/smplh/gender_specific/mosh_results/SOMA.tar.bz2',
    'SSM': 'amass_per_dataset/smplh/gender_specific/mosh_results/SSM.tar.bz2',
    'TCDHands': 'amass_per_dataset/smplh/gender_specific/mosh_results/TCDHands.tar.bz2',
    'TotalCapture': 'amass_per_dataset/smplh/gender_specific/mosh_results/TotalCapture.tar.bz2',
    'Transitions': 'amass_per_dataset/smplh/gender_specific/mosh_results/Transitions.tar.bz2',
    'WEIZMANN': 'amass_per_dataset/smplx/gender_specific/mosh_results/WEIZMANN.tar.bz2',
}


def authenticate(session, username, password):
    login_url = f'{DOWNLOAD_BASE}/download.php?domain=amass&resume=1&sfile=amass_per_dataset/smplh/gender_specific/mosh_results/ACCAD.tar.bz2'
    resp = session.post(login_url, data={'username': username, 'password': password, 'commit': 'Log in'}, stream=True, timeout=20)
    if 'PHPSESSID' not in session.cookies:
        raise PermissionError('Authentication to AMASS failed. Check username and password.')
    # Also log in to main portal to manage license agreements
    session.post(f'{AMASS_BASE}/login.php', data={'username': username, 'password': password, 'commit': 'Log in'}, timeout=20)


def ensure_license_agreed(session, sfile):
    name = Path(sfile).stem.split('.')[0]
    licensename = f'licenses2024/{name}/{name.lower()}_license_updated.html'
    try:
        agreed = session.get(f'{AMASS_BASE}/admin/ajax_getlicenseagreed.php?filename={sfile}&licensename={licensename}', timeout=10)
        if agreed.text.strip() != '1':
            session.get(f'{AMASS_BASE}/admin/ajax_setlicenseagreed.php?filename={sfile}&licensename={licensename}', timeout=10)
    except Exception:
        pass


def download_subset(session, sfile, destination, username=None, password=None, chunk_size=1024*1024):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    filename = Path(sfile).name
    target_path = destination / filename
    part_path = destination / f'{filename}.part'

    ensure_license_agreed(session, sfile)

    dl_url = f'{DOWNLOAD_BASE}/download.php?domain=amass&resume=1&sfile={sfile}'

    existing_size = 0
    if part_path.exists():
        existing_size = part_path.stat().st_size

    headers = {}
    if existing_size > 0:
        headers['Range'] = f'bytes={existing_size}-'

    data = None
    if username and password:
        data = {'username': username, 'password': password, 'commit': 'Log in'}

    resp = session.post(dl_url, data=data, headers=headers, stream=True, timeout=30)
    if resp.status_code not in (200, 206):
        raise RuntimeError(f'Failed to download {filename}: HTTP {resp.status_code}')

    content_type = resp.headers.get('content-type', '')
    if 'text/html' in content_type:
        raise PermissionError(f'Received HTML instead of binary stream for {filename}. Session expired or unauthenticated.')

    total_size = int(resp.headers.get('content-length', 0)) + existing_size
    mode = 'ab' if existing_size > 0 and resp.status_code == 206 else 'wb'

    print(f'Downloading {filename} ({total_size / 1e6:.1f} MB)...', flush=True)
    downloaded = existing_size
    last_pct = -1
    with part_path.open(mode) as f:
        for chunk in resp.iter_content(chunk_size):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                pct = int(downloaded / total_size * 100) if total_size > 0 else 0
                if pct != last_pct and pct % 25 == 0:
                    print(f'  progress: {downloaded / 1e6:.1f} / {total_size / 1e6:.1f} MB ({pct}%)', flush=True)
                    last_pct = pct

    part_path.replace(target_path)
    print(f'Saved: {target_path}', flush=True)
    return target_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list', action='store_true', help='List available AMASS dataset subsets')
    parser.add_argument('--subsets', default='ACCAD,CMU,BMLmovi,HDM05,KIT,BMLrub,Transitions', help='Comma-separated subset names (or ALL)')
    parser.add_argument('--destination', default='data/amass/downloads', help='Target directory for downloads')
    parser.add_argument('--username', default=os.environ.get('AMASS_USERNAME'), help='AMASS account email')
    parser.add_argument('--password', default=os.environ.get('AMASS_PASSWORD'), help='AMASS account password')
    parser.add_argument('--stdin-auth', action='store_true', help='Read username and password from stdin (line 1: user, line 2: pass)')
    args = parser.parse_args()

    if args.list:
        print('Available AMASS subsets:')
        for name, path in sorted(SUBSET_MAPPING.items()):
            print(f'  - {name:20s} ({path})')
        return

    if args.stdin_auth:
        if not args.username:
            args.username = sys.stdin.readline().strip()
        if not args.password:
            args.password = sys.stdin.readline().strip()

    if not args.username or not args.password:
        parser.error('AMASS_USERNAME and AMASS_PASSWORD must be provided via environment variables, CLI flags, or --stdin-auth.')

    if args.subsets.upper() == 'ALL':
        selected = list(SUBSET_MAPPING.keys())
    else:
        selected = [s.strip() for s in args.subsets.split(',') if s.strip()]

    invalid = [s for s in selected if s not in SUBSET_MAPPING]
    if invalid:
        parser.error(f'Unknown subsets: {invalid}. Use --list to view valid names.')

    session = requests.Session()
    print(f'Authenticating as {args.username}...')
    authenticate(session, args.username, args.password)
    print('Authentication successful.')

    for name in selected:
        sfile = SUBSET_MAPPING[name]
        target = Path(args.destination) / Path(sfile).name
        if target.exists():
            print(f'Already downloaded: {target}')
            continue
        download_subset(session, sfile, args.destination, username=args.username, password=args.password)


if __name__ == '__main__':
    main()

