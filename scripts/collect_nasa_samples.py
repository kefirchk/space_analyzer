"""Compatibility wrapper. Prefer the multi-source collection script."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    print("NOTE: collect_nasa_samples.py is retained for compatibility.")
    print("The recommended command is: python scripts/collect_multisource_samples.py")
    raise SystemExit(subprocess.call([sys.executable, str(ROOT / "scripts/collect_multisource_samples.py"), *sys.argv[1:]], cwd=ROOT))
