"""Pages that show no table or chart must not load the ~80 MB table and chart libraries."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("page", ["digest", "agents", "lab"])
def test_empty_page_loads_no_pandas_or_altair(page, tmp_path):
    code = ("import sys; from streamlit.testing.v1 import AppTest; "
            f"at = AppTest.from_file('app_pages/{page}.py', default_timeout=60).run(); "
            "print(len(at.exception), [m for m in ('pandas', 'altair') if m in sys.modules])")
    home = str(tmp_path)
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=180,
                          env={**os.environ, "HOME": home, "LOG_DIR": home, "CHROMA_DIR": f"{home}/chroma",
                               "CHECKPOINT_DB": f"{home}/checkpoints.sqlite"})
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] == "0 []"
