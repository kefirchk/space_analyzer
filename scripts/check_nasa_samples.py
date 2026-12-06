"""Compatibility wrapper. Use the unified multi-source quality checker."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    print("NOTE: check_nasa_samples.py is retained for compatibility.")
    print("The recommended command is: python scripts/check_space_samples.py")
    raise SystemExit(
        subprocess.call([sys.executable, str(ROOT / "scripts/check_space_samples.py")], cwd=ROOT)
    )
