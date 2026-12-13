"""Run the project test suite with the local virtual environment when available."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    venv_python = project_root / ".venv" / "bin" / "python"
    python = sys.executable
    if venv_python.is_file() and os.access(venv_python, os.X_OK):
        python = str(venv_python)
    result = subprocess.run(
        [python, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=project_root,
        check=False,
    )
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
