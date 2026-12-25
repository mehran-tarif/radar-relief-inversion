"""Runs the unchanged fetch step of s2b2.py for every K-th place, so that K processes share the download.
Only the list of places a process walks over is cut; numbering, scene choice and files are those of s2b2.py."""
import builtins
import sys
from pathlib import Path

import s2b2

root, project_id, part, parts = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
s2b2.enumerate = lambda it: ((n, p) for n, p in builtins.enumerate(it) if n % parts == part)
s2b2.fetch(root, s2b2.Earth(project_id))
