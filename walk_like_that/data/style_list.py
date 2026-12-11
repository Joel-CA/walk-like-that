"""Discover style labels from filenames; labels are evaluation metadata only.

The paper does not publish its random ten-style split. Supply --holdout-styles
explicitly to reproduce your own recorded unseen-style experiment.
"""
from pathlib import Path
import re


def style_name_from_filename(filename):
    return re.sub(r'_(?:[BFS][WR]|ID|TR\d*|Walk|Run|Idle)$', '', Path(filename).stem, flags=re.I)


def get_movement_type(filename):
    return Path(filename).stem.rsplit('_', 1)[-1].upper()
