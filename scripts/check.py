"""Run pytest using an isolated writable directory, including on Windows."""
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    root = Path(__file__).resolve().parents[1]
    scratch = root / ".local"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="qa-", dir=scratch) as work:
        folder = Path(work)
        cmd = [sys.executable, "-m", "pytest", "-q", *sys.argv[1:],
               f"--basetemp={folder / 'tmp'}", "-o", f"cache_dir={folder / 'cache'}"]
        return subprocess.call(cmd, cwd=root)


if __name__ == "__main__":
    raise SystemExit(main())