#!/usr/bin/env python3
"""Expose host V4L2 nodes to the SDK; no host Python packages are used."""
import os
from pathlib import Path
import sys

for source in Path('/host/dev').glob('video*'):
    target = Path('/dev')/source.name
    if not target.exists() and not target.is_symlink():
        target.symlink_to(source)
Path('/root/.ssh').mkdir(mode=0o700, exist_ok=True)
os.execvp(sys.argv[1], sys.argv[1:])
