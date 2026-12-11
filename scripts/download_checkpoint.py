#!/usr/bin/env python3
"""Download and SHA-256 verify the preliminary joint epoch-100 checkpoint."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
from urllib.error import HTTPError
from urllib.request import urlopen


DEFAULT_REPO = 'Joel-CA/walk-like-that'
DEFAULT_TAG = 'v0.1.0-preliminary'
DEFAULT_FILENAME = 'epoch_0100.pt'
DEFAULT_URL = (
    f'https://github.com/{DEFAULT_REPO}/releases/download/'
    f'{DEFAULT_TAG}/{DEFAULT_FILENAME}'
)
EXPECTED_SHA256 = '3aac342b6b27639a908da579bae40049e0c36d7f096a52297727c1e48d35ab47'


def sha256_file(path: Path) -> str:
    """Compute the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _find_gh_cli() -> str | None:
    """Locate the GitHub CLI binary if installed."""
    found = shutil.which('gh')
    if found:
        return found
    local = Path.home() / '.local' / 'bin' / 'gh'
    return str(local) if local.is_file() else None


def _download_with_gh(partial: Path, repo: str, tag: str, asset_name: str) -> bool:
    """Attempt authenticated release download via GitHub CLI for private repos."""
    gh = _find_gh_cli()
    if not gh:
        return False
    proc = subprocess.run(
        [gh, 'release', 'download', tag, '--repo', repo, '--pattern', asset_name, '--output', str(partial), '--clobber'],
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0 and partial.is_file()


def download_checkpoint(
    destination: Path = Path('checkpoints') / DEFAULT_FILENAME,
    url: str = DEFAULT_URL,
    expected_sha256: str = EXPECTED_SHA256,
    force: bool = False,
    repo: str = DEFAULT_REPO,
    tag: str = DEFAULT_TAG,
) -> Path:
    """Download checkpoint to destination atomically and verify its SHA-256."""
    destination = Path(destination)
    if destination.exists() and not force:
        actual = sha256_file(destination)
        if actual == expected_sha256:
            return destination
        raise ValueError(
            f'Existing file {destination} has SHA-256 {actual}, expected {expected_sha256}. '
            'Re-run with --force to overwrite.'
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + '.part')
    digest = hashlib.sha256()
    try:
        try:
            with urlopen(url) as response, partial.open('wb') as handle:
                while block := response.read(1024 * 1024):
                    handle.write(block)
                    digest.update(block)
            actual = digest.hexdigest()
        except HTTPError as err:
            asset_name = url.rsplit('/', 1)[-1].split('?', 1)[0] or DEFAULT_FILENAME
            if err.code not in {401, 403, 404} or not _download_with_gh(partial, repo, tag, asset_name):
                raise RuntimeError(
                    f'Failed to download {url} (HTTP {err.code}). '
                    'If the repository is private, authenticate with `gh auth login` first.'
                ) from err
            actual = sha256_file(partial)
        if actual != expected_sha256:
            raise ValueError(
                f'Downloaded checkpoint SHA-256 mismatch: got {actual}, expected {expected_sha256}'
            )
        partial.replace(destination)
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--destination',
        type=Path,
        default=Path('checkpoints') / DEFAULT_FILENAME,
        help='Output checkpoint path (default: checkpoints/epoch_0100.pt)',
    )
    parser.add_argument('--url', default=DEFAULT_URL, help='Override release asset URL')
    parser.add_argument('--force', action='store_true', help='Re-download even if destination exists')
    args = parser.parse_args()
    out = download_checkpoint(args.destination, url=args.url, force=args.force)
    print(f'Verified checkpoint ready at {out} (sha256: {EXPECTED_SHA256})')


if __name__ == '__main__':
    main()
