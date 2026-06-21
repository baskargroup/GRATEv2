import sys
from pathlib import Path

# Make both the repo root and the tests/ dir importable regardless of pytest rootdir.
TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for p in (REPO_ROOT, TESTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
