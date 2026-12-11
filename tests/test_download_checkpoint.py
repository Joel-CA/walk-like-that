"""Tests for scripts/download_checkpoint.py."""
import hashlib
from pathlib import Path
from urllib.error import HTTPError

import pytest

from scripts import download_checkpoint as dc


def test_download_checkpoint_verifies_checksum_and_reuses_valid_file(tmp_path):
    payload = b'test-checkpoint-bytes'
    digest = hashlib.sha256(payload).hexdigest()
    source = tmp_path / 'remote.pt'
    source.write_bytes(payload)
    dest = tmp_path / 'checkpoints' / 'epoch_0100.pt'

    result = dc.download_checkpoint(dest, url=source.as_uri(), expected_sha256=digest)
    assert result == dest
    assert dest.read_bytes() == payload
    assert dc.sha256_file(dest) == digest

    # Re-running against a valid destination succeeds without re-downloading.
    source.unlink()
    assert dc.download_checkpoint(dest, url=source.as_uri(), expected_sha256=digest) == dest


def test_download_checkpoint_rejects_corrupt_download_and_cleans_partial(tmp_path):
    source = tmp_path / 'bad.pt'
    source.write_bytes(b'corrupted-weights')
    dest = tmp_path / 'checkpoints' / 'epoch_0100.pt'

    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        dc.download_checkpoint(dest, url=source.as_uri(), expected_sha256=dc.EXPECTED_SHA256)

    assert not dest.exists()
    assert not dest.with_suffix('.pt.part').exists()


def test_download_checkpoint_rejects_mismatched_existing_file_without_force(tmp_path):
    payload = b'good-weights'
    digest = hashlib.sha256(payload).hexdigest()
    source = tmp_path / 'good.pt'
    source.write_bytes(payload)
    dest = tmp_path / 'epoch_0100.pt'
    dest.write_bytes(b'stale-weights')

    with pytest.raises(ValueError, match='--force'):
        dc.download_checkpoint(dest, url=source.as_uri(), expected_sha256=digest)

    assert dc.download_checkpoint(dest, url=source.as_uri(), expected_sha256=digest, force=True) == dest
    assert dest.read_bytes() == payload


def test_download_checkpoint_falls_back_to_gh_on_http_404(monkeypatch, tmp_path):
    payload = b'private-release-bytes'
    digest = hashlib.sha256(payload).hexdigest()
    dest = tmp_path / 'epoch_0100.pt'

    def raise_404(url):
        raise HTTPError(url, 404, 'Not Found', hdrs=None, fp=None)

    def fake_gh(partial, repo, tag, asset_name):
        partial.write_bytes(payload)
        return True

    monkeypatch.setattr(dc, 'urlopen', raise_404)
    monkeypatch.setattr(dc, '_download_with_gh', fake_gh)
    assert dc.download_checkpoint(dest, url='https://example.invalid/epoch_0100.pt', expected_sha256=digest) == dest
    assert dest.read_bytes() == payload
