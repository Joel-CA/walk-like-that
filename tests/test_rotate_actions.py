"""Tests for automated action log rotator."""
import re
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'reproduction_loop'))
from rotate_actions import rotate_actions_log, ENTRY_REGEX


def test_no_rotation_when_under_limit(tmp_path):
    actions_file = tmp_path / 'REPRODUCTION_ACTIONS.md'
    entries = [
        f"- 2026-10-26T12:0{i}:00Z — Entry {i}\n" for i in range(5)
    ]
    actions_file.write_text("# Log\n\n" + "".join(entries))

    result = rotate_actions_log(tmp_path, max_entries=10, keep_entries=3)
    assert result is False
    assert (tmp_path / 'REPRODUCTION_ACTIONS_ARCHIVE.md').exists() is False


def test_rotation_splits_correctly(tmp_path):
    actions_file = tmp_path / 'REPRODUCTION_ACTIONS.md'
    archive_file = tmp_path / 'REPRODUCTION_ACTIONS_ARCHIVE.md'

    entries = [
        f"- 2026-10-26T12:0{i:02d}:00Z — Action entry number {i}\n\nOutcome of action {i}.\n"
        for i in range(25)
    ]
    actions_file.write_text("# Initial Log\n\n" + "\n".join(entries))

    # Rotate: max 20, keep 10
    result = rotate_actions_log(tmp_path, max_entries=20, keep_entries=10)
    assert result is True

    # Active file should now have exactly 10 entries
    active_content = actions_file.read_text()
    active_matches = list(ENTRY_REGEX.finditer(active_content))
    assert len(active_matches) == 10
    assert "Action entry number 24" in active_content
    assert "Action entry number 15" in active_content
    assert "Action entry number 14" not in active_content

    # Archive file should have 15 entries
    archive_content = archive_file.read_text()
    archive_matches = list(ENTRY_REGEX.finditer(archive_content))
    assert len(archive_matches) == 15
    assert "Action entry number 0" in archive_content
    assert "Action entry number 14" in archive_content
    assert "Action entry number 15" not in archive_content


def test_rotation_appends_to_existing_archive(tmp_path):
    actions_file = tmp_path / 'REPRODUCTION_ACTIONS.md'
    archive_file = tmp_path / 'REPRODUCTION_ACTIONS_ARCHIVE.md'

    archive_file.write_text("# Existing Archive\n\n- 2026-10-25T10:00:00Z — Historic entry\n")

    entries = [
        f"- 2026-10-26T12:0{i:02d}:00Z — New entry {i}\n" for i in range(15)
    ]
    actions_file.write_text("# Log\n\n" + "\n".join(entries))

    # Rotate: max 10, keep 5
    result = rotate_actions_log(tmp_path, max_entries=10, keep_entries=5)
    assert result is True

    # Archive has historic + 10 rotated = 11 entries
    archive_content = archive_file.read_text()
    archive_matches = list(ENTRY_REGEX.finditer(archive_content))
    assert len(archive_matches) == 11
    assert "Historic entry" in archive_content
    assert "New entry 0" in archive_content

    # Active has 5 entries
    active_content = actions_file.read_text()
    active_matches = list(ENTRY_REGEX.finditer(active_content))
    assert len(active_matches) == 5


def test_dry_run_leaves_files_untouched(tmp_path):
    actions_file = tmp_path / 'REPRODUCTION_ACTIONS.md'
    entries = [f"- 2026-10-26T12:0{i:02d}:00Z — Entry {i}\n" for i in range(15)]
    original = "# Log\n\n" + "\n".join(entries)
    actions_file.write_text(original)

    result = rotate_actions_log(tmp_path, max_entries=10, keep_entries=5, dry_run=True)
    assert result is True
    assert actions_file.read_text() == original
    assert not (tmp_path / 'REPRODUCTION_ACTIONS_ARCHIVE.md').exists()
