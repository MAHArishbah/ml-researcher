"""Cohere, arXiv, YouTube ... : their calls keep their distance across threads AND processes."""
import subprocess
import sys
import time

import pytest

from ml_researcher import ratelimit, rerank, tools

GAP = 0.25
CHILD = """
import sys, time
from pathlib import Path
from ml_researcher import ratelimit
ratelimit.SHARED = Path(sys.argv[1])
for _ in range(4):
    ratelimit.space("cohere", float(sys.argv[2]))
    print(time.time(), flush=True)
"""


@pytest.fixture
def slots(tmp_path, monkeypatch):
    monkeypatch.setattr(ratelimit, "SHARED", tmp_path / "pacer.slot")
    monkeypatch.setattr(ratelimit, "_next_slot", {})
    return tmp_path


def test_two_processes_share_one_pace(slots):
    procs = [subprocess.Popen([sys.executable, "-c", CHILD, str(slots / "pacer.slot"), str(GAP)],
                              stdout=subprocess.PIPE, text=True) for _ in range(2)]
    times = sorted(float(t) for p in procs for t in p.communicate(timeout=60)[0].split())
    assert len(times) == 8
    assert times[-1] - times[0] >= 7 * GAP - 0.1                 # apart from each other, not two paces side by side


def test_cohere_and_the_research_apis_use_the_shared_pace(slots, monkeypatch):
    asked = []
    monkeypatch.setattr(ratelimit, "space", lambda service, gap: asked.append((service, gap)))
    monkeypatch.setattr(rerank, "COHERE_RPM", 9)
    rerank._pace()
    tools._pace("arxiv_api", 3.0)
    monkeypatch.setattr(rerank, "COHERE_RPM", 0)                 # 0 = no limit
    rerank._pace()
    assert asked == [("cohere", 60 / 9), ("arxiv_api", 3.0)]


def test_services_do_not_wait_for_each_other_or_touch_the_model_pace(slots):
    t0 = time.monotonic()
    ratelimit.space("cohere", 30)
    ratelimit.space("arxiv_api", 30)
    assert time.monotonic() - t0 < 5
    assert sorted(p.name for p in slots.iterdir()) == ["pacer.arxiv_api.slot", "pacer.cohere.slot"]


def test_a_clock_set_back_does_not_block_for_hours(slots):
    (slots / "pacer.cohere.slot").write_text(repr(time.time() + 7200))
    t0 = time.monotonic()
    ratelimit.space("cohere", 0.1)
    assert time.monotonic() - t0 < 5


def test_an_unusable_file_still_leaves_this_process_paced(slots, monkeypatch):
    monkeypatch.setattr(ratelimit, "SHARED", slots / "a_file" / "pacer.slot")
    (slots / "a_file").write_text("")
    t0 = time.monotonic()
    ratelimit.space("cohere", GAP)
    ratelimit.space("cohere", GAP)
    assert time.monotonic() - t0 >= GAP
