"""Automated action log rotator for REPRODUCTION_ACTIONS.md.

Maintains REPRODUCTION_ACTIONS.md at a lean size by archiving older entries
into REPRODUCTION_ACTIONS_ARCHIVE.md while preserving header banners and chronological order.
"""
import argparse
from pathlib import Path
import re
import sys

HEADER_ACTIONS = """# Reproduction Actions Log

Earlier action records are archived in [REPRODUCTION_ACTIONS_ARCHIVE.md](REPRODUCTION_ACTIONS_ARCHIVE.md).
"""

HEADER_ARCHIVE = """# Reproduction Actions Archive

Permanent archive of historical micro-action records.
"""

ENTRY_REGEX = re.compile(r'(?m)^- \d{4}-\d{2}-\d{2}[T\s]')


def rotate_actions_log(root_dir, max_entries=20, keep_entries=10, dry_run=False):
    """Rotate older entries from REPRODUCTION_ACTIONS.md to REPRODUCTION_ACTIONS_ARCHIVE.md.

    Args:
        root_dir: Repository root directory containing the markdown files.
        max_entries: Threshold number of entries triggering rotation (default: 20).
        keep_entries: Number of most recent entries to retain in active file (default: 10).
        dry_run: If True, reports rotation without modifying files.

    Returns:
        bool: True if rotation occurred (or would occur in dry_run), False otherwise.
    """
    root = Path(root_dir).resolve()
    actions_file = root / 'REPRODUCTION_ACTIONS.md'
    archive_file = root / 'REPRODUCTION_ACTIONS_ARCHIVE.md'

    if not actions_file.is_file():
        return False

    content = actions_file.read_text(encoding='utf-8')
    matches = list(ENTRY_REGEX.finditer(content))

    if len(matches) <= max_entries:
        return False

    if keep_entries >= len(matches) or keep_entries <= 0:
        return False

    split_pos = matches[-keep_entries].start()
    archive_chunk = content[matches[0].start():split_pos].strip()
    active_chunk = content[split_pos:].strip()

    if dry_run:
        num_archived = len(matches) - keep_entries
        print(f"[dry-run] Would rotate {num_archived} entries to {archive_file.name}, keeping {keep_entries} in {actions_file.name}")
        return True

    # Append to archive file
    if archive_file.is_file():
        existing_archive = archive_file.read_text(encoding='utf-8').rstrip()
        archive_file.write_text(existing_archive + '\n\n' + archive_chunk + '\n', encoding='utf-8')
    else:
        archive_file.write_text(HEADER_ARCHIVE + '\n' + archive_chunk + '\n', encoding='utf-8')

    # Rewrite active file
    actions_file.write_text(HEADER_ACTIONS + '\n' + active_chunk + '\n', encoding='utf-8')
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2],
                        help='Repository root directory (default: parent git repo)')
    parser.add_argument('--max-entries', type=int, default=20,
                        help='Trigger rotation when entries exceed this count (default: 20)')
    parser.add_argument('--keep-entries', type=int, default=10,
                        help='Number of latest entries to keep active (default: 10)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Simulate rotation without writing to files')

    args = parser.parse_args(argv)
    rotated = rotate_actions_log(
        args.root,
        max_entries=args.max_entries,
        keep_entries=args.keep_entries,
        dry_run=args.dry_run
    )
    if rotated and not args.dry_run:
        print(f"Rotated REPRODUCTION_ACTIONS.md (kept latest {args.keep_entries} entries, older entries archived).")
    elif not rotated and not args.dry_run:
        print("REPRODUCTION_ACTIONS.md is already within the entry limit; no rotation needed.")
    return 0


if __name__ == '__main__':
    sys.exit(main())

