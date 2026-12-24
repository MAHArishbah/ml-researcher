"""PDFs read in the helper process give the same results, errors and captions as reading them in the app."""
import itertools
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import chromadb
import numpy as np
import pymupdf
import pytest

from ml_researcher import attachments, chat, ingest, jobs, pdfworker, readers, store_chroma

ROOT = Path(__file__).resolve().parent.parent
real_use = pdfworker.use                                            # conftest.py replaces it during a test


def _pdf(pages=3, text="1 Fisher metric\nNatural gradient text. " * 12, toc=True, picture=False) -> bytes:
    doc = pymupdf.open()
    for n in range(pages):
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 545, 400), f"{text}\npage {n}")
        for i in range(5):
            page.draw_line((50, 500 + 20 * i), (450, 500 + 20 * i))
            page.draw_line((50 + 100 * i, 500), (50 + 100 * i, 580))
        for r in range(4):
            for c in range(4):
                page.insert_text((55 + 100 * c, 514 + 20 * r), f"r{r}c{c}")
        if picture:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 300, 300))
            pix.clear_with(90)
            page.insert_image(pymupdf.Rect(50, 420, 450, 820), pixmap=pix)
    if toc:
        doc.set_toc([[1, "Intro \ud83d\ude00".encode("utf-16", "surrogatepass").decode("utf-16"), 1], [2, "Metric", 2]])
    return doc.tobytes()


def _stuck(pages=3, at=1) -> bytes:
    """A small, valid PDF with a page the library never finishes: a drawing that repeats another one ten times, which
    repeats another one ten times, 15 levels deep."""
    doc = pymupdf.open(stream=_pdf(pages, toc=False), filetype="pdf")
    other = pymupdf.open()
    other.new_page().insert_text((50, 50), "x")
    forms = [doc[at].show_pdf_page(doc[at].rect, other), *(doc.get_new_xref() for _ in range(15))]
    form = "<</Type/XObject/Subtype/Form/BBox[0 0 595 842]/Resources<<%s>>>>"
    for xref, inner in itertools.pairwise(forms):
        doc.update_object(xref, form % f"/XObject<</X {inner} 0 R>>")
        doc.update_stream(xref, b"/X Do " * 10)
    doc.update_object(forms[-1], form % "")
    doc.update_stream(forms[-1], b"q Q")
    return doc.tobytes()


def _wait_until(done, seconds=20) -> bool:
    end = time.monotonic() + seconds
    while not done() and time.monotonic() < end:
        time.sleep(0.05)
    return done()


def _helpers_first_run(monkeypatch, code):
    """Every helper started from now on runs this code before its own."""
    popen = subprocess.Popen
    code += "; import runpy; runpy.run_module('ml_researcher.pdfworker', run_name='__main__')"
    monkeypatch.setattr(pdfworker.subprocess, "Popen", lambda cmd, **k: popen(
        [cmd[0], "-c", code, *cmd[3:]] if "ml_researcher.pdfworker" in cmd else cmd, **k))


@pytest.fixture
def helper(monkeypatch):
    monkeypatch.setattr(pdfworker, "_on", True)
    monkeypatch.setattr(pdfworker, "_free", [])
    yield pdfworker
    for h in pdfworker._free:
        h.close()


def _here(monkeypatch, fn, *args, **kwargs):
    with monkeypatch.context() as m:
        m.setattr(pdfworker, "_on", False)
        return fn(*args, **kwargs)


def test_same_results_from_one_helper(helper, monkeypatch, tmp_path):
    p = tmp_path / "paper é.pdf"
    p.write_bytes(_pdf())
    calls = [(readers.read_sections, (p, 0)), (readers.pdf_bytes_sections, (p.read_bytes(),)),
             (readers.pdf_page_count, (p,)), (readers.pdf_page_png, (p, 2)), (readers.pdf_page_text, (p, 1)),
             (readers.pdf_interesting_pages, (p,)), (readers.check_pdf, (p.read_bytes(),))]
    for fn, args in calls:
        assert fn(*args) == _here(monkeypatch, fn, *args), fn.__name__
    assert "| r0c0 |" in readers.pdf_page_text(p, 1)
    assert len(helper._free) == 1


def test_same_errors(helper, monkeypatch):
    locked = pymupdf.open(stream=_pdf(1), filetype="pdf").tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="x", user_pw="x")
    for blob in (locked, b"not a pdf", b"%PDF-1.4 broken"):
        with pytest.raises(ValueError) as there:
            attachments.validate_document(blob, "pdf")
        with pytest.raises(ValueError) as here:
            _here(monkeypatch, attachments.validate_document, blob, "pdf")
        assert str(there.value) == str(here.value)
    assert len(helper._free) == 1                                   # an error of the function doesn't end the helper


def test_captions_are_made_by_the_app(helper, monkeypatch, tmp_path):
    p = tmp_path / "figures.pdf"
    p.write_bytes(_pdf(2, picture=True))
    seen = []
    monkeypatch.setattr(readers, "caption", lambda *a, **k: seen.append((a, k)) or f"CAP {len(seen)}")
    there, sent = readers.read_sections(p, 2), list(seen)
    seen.clear()
    assert there == _here(monkeypatch, readers.read_sections, p, 2) and sent == seen and len(sent) == 2
    assert "CAP 2" in str(there)


def test_a_failed_caption_raises_as_before(helper, monkeypatch, tmp_path):
    p = tmp_path / "figures.pdf"
    p.write_bytes(_pdf(1, picture=True))
    problem = ConnectionError("no network")

    def fail(*args, **kwargs):
        raise problem
    monkeypatch.setattr(readers, "caption", fail)
    with pytest.raises(ConnectionError) as e:
        readers.read_sections(p, 1)
    assert e.value is problem and not helper._free                  # stuck in the middle of a page: not reused
    assert readers.pdf_page_count(p) == 1


def test_idle_helper_exits_and_the_next_call_starts_another(helper, monkeypatch, tmp_path):
    monkeypatch.setattr(pdfworker, "IDLE_SECONDS", 0.3)
    p = tmp_path / "a.pdf"
    p.write_bytes(_pdf(2))
    assert readers.pdf_page_count(p) == 2
    first = helper._free[0].proc
    assert first.wait(timeout=20) == 0
    assert readers.pdf_page_count(p) == 2 and helper._free[0].proc.pid != first.pid


def test_a_crash_ends_the_helper_not_the_app(helper, monkeypatch, tmp_path):
    p = tmp_path / "a.pdf"
    p.write_bytes(_pdf(1, picture=True))
    monkeypatch.setattr(readers, "caption", lambda *a, **k: helper_proc[0].kill() or "x")
    helper_proc = []
    real = pdfworker._Helper.call
    monkeypatch.setattr(pdfworker._Helper, "call", lambda self, *a: helper_proc.append(self.proc) or real(self, *a))
    with pytest.raises(pdfworker.HelperDied):
        readers.read_sections(p, 1)
    assert readers.pdf_page_count(p) == 1


def test_reads_in_the_app_when_no_helper_can_start(helper, monkeypatch, tmp_path):
    p = tmp_path / "a.pdf"
    p.write_bytes(_pdf(2))

    def refuse(*args, **kwargs):
        raise BlockingIOError("Resource temporarily unavailable")
    monkeypatch.setattr(pdfworker.subprocess, "Popen", refuse)
    assert readers.pdf_page_count(p) == 2


def test_app_never_loads_the_pdf_library_and_the_helper_ends_with_it(tmp_path):
    p = tmp_path / "a.pdf"
    p.write_bytes(_pdf(2))
    code = ("import sys; from pathlib import Path; from ml_researcher import pdfworker, readers; pdfworker.use(); "
            f"n = readers.pdf_page_count(Path({str(p)!r})); "
            "print(n, 'pymupdf' in sys.modules, pdfworker._free[0].proc.pid)")
    done = subprocess.run([sys.executable, "-c", code], cwd=readers.Path(__file__).resolve().parent.parent,
                          capture_output=True, text=True, timeout=120, env={**os.environ, "HOME": str(tmp_path)})
    assert done.returncode == 0, done.stderr[-2000:]
    n, loaded, pid = done.stdout.split()[-3:]
    assert (n, loaded) == ("2", "False")
    end = time.monotonic() + 20
    while os.path.exists(f"/proc/{pid}") and time.monotonic() < end:
        time.sleep(0.05)
    assert not os.path.exists(f"/proc/{pid}")


def test_a_stuck_page_ends_only_its_own_helper(helper, monkeypatch, tmp_path):
    ok, stuck = tmp_path / "ok.pdf", tmp_path / "stuck.pdf"
    ok.write_bytes(_pdf())
    stuck.write_bytes(_stuck())
    want = _here(monkeypatch, readers.read_sections, ok, 0)
    assert readers.read_sections(ok, 0) == want
    other = helper._free.pop()                                      # a second helper, as if it was reading as well
    try:
        with monkeypatch.context() as m:
            m.setattr(pdfworker, "PAGE_SECONDS", 3)
            attachments.validate_document(stuck.read_bytes(), "pdf")    # nothing wrong with it so far
            first, start = helper._free[0].proc, time.monotonic()
            with pytest.raises(pdfworker.HelperDied, match=r"got stuck on this file \(over 3 s on one page\)"):
                readers.read_sections(stuck, 0)
        assert first.returncode == -signal.SIGALRM and time.monotonic() - start < 30
        assert not helper._free and not helper._busy and other.proc.poll() is None
        assert readers.read_sections(ok, 0) == want                 # straight after it, in a new helper
        assert helper._free[0].proc.pid not in (first.pid, other.proc.pid)
    finally:
        other.close()


def test_a_pdf_that_needs_too_much_memory_ends_only_its_own_helper(helper, monkeypatch, tmp_path):
    ok, big = tmp_path / "ok.pdf", tmp_path / "big.pdf"
    ok.write_bytes(_pdf(1))
    big.write_bytes(_pdf(1, "much more memory", toc=False))
    want = _here(monkeypatch, readers.read_sections, ok, 0)
    # 3 GB of addresses that nothing is written to don't count. "big" takes 0.8 GB (once), if nobody stops it
    _helpers_first_run(monkeypatch, "import mmap, pymupdf, time; unused = mmap.mmap(-1, 3 << 30); taken = []; "
                                    "read = pymupdf.Page.get_text; take = lambda: [(taken.append(b'x' * 10**7), "
                                    "time.sleep(.01)) for _ in range(80)]; pymupdf.Page.get_text = lambda *a, **k: "
                                    "(t := read(*a, **k), 'much more memory' in str(t) and not taken and take())[0]")
    monkeypatch.setattr(pdfworker.config, "PDF_MEMORY_MB", 550)
    assert readers.read_sections(ok, 0) == want
    first = helper._free[0].proc
    with pytest.raises(pdfworker.HelperDied, match=r"^the PDF reader needed over 550 MB of memory for this file"):
        readers.read_sections(big, 0)
    assert first.returncode == -signal.SIGKILL and not helper._free and not helper._busy     # no second try
    assert readers.read_sections(ok, 0) == want                     # straight after it, in a new helper
    monkeypatch.setattr(pdfworker.config, "PDF_MEMORY_MB", 0)       # no limit
    assert "much more memory" in str(readers.read_sections(big, 0))


def test_a_slow_pdf_is_read_to_the_end(helper, monkeypatch, tmp_path):
    """Every page has the full time: 4 pages of 1.2 s pass a limit of 3 s."""
    doc = pymupdf.open()
    for n in range(4):
        doc.new_page().insert_text((50, 50), f"page {n}")
    p = tmp_path / "slow.pdf"
    p.write_bytes(doc.tobytes())
    want = _here(monkeypatch, readers.read_sections, p, 0)
    _helpers_first_run(monkeypatch, "import pymupdf, time; read = pymupdf.Page.get_text; "
                                    "pymupdf.Page.get_text = lambda *a, **k: time.sleep(1.2) or read(*a, **k)")
    monkeypatch.setattr(pdfworker, "PAGE_SECONDS", 3)
    start = time.monotonic()
    assert readers.read_sections(p, 0) == want and "[Page 4]" in str(want)
    assert time.monotonic() - start > 4.8


@pytest.mark.parametrize("how", ["killed", "closed"])
def test_a_stuck_helper_ends_with_the_app(how, tmp_path):
    """Long before its 180 s are over. "closed": Python would first wait for the thread that waits for the helper."""
    stuck = tmp_path / "stuck.pdf"
    stuck.write_bytes(_stuck(1, at=0))
    code = ("import sys, time; from concurrent.futures import ThreadPoolExecutor; from pathlib import Path; "
            "from ml_researcher import pdfworker, readers; pdfworker.use(); pool = ThreadPoolExecutor(1); "
            f"pool.submit(readers.read_sections, Path({str(stuck)!r}), 0)\n"
            "while not pdfworker._busy: time.sleep(0.01)\n"
            "print(next(iter(pdfworker._busy)).proc.pid, flush=True); sys.stdin.readline()")
    app = subprocess.Popen([sys.executable, "-c", code], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                           text=True, env={**os.environ, "HOME": str(tmp_path)})
    try:
        pid = int(app.stdout.readline())
        main_thread = Path(f"/proc/{pid}/task/{pid}/stat")

        def on_the_page():                                          # it needs less than 1 s of work to get there
            user, system = main_thread.read_text().rsplit(")", 1)[1].split()[11:13]
            return (int(user) + int(system)) / os.sysconf("SC_CLK_TCK") > 2
        assert _wait_until(on_the_page, 60)
        if how == "killed":
            app.kill()
        app.stdin.close()
        assert app.wait(20) == (-signal.SIGKILL if how == "killed" else 0)
        assert _wait_until(lambda: not main_thread.exists(), 5)
    finally:
        app.kill()
        app.stdout.close()


def test_the_upload_check_says_that_the_reader_got_stuck(monkeypatch):
    def check(blob):
        raise pdfworker.HelperDied("the PDF reader got stuck on this file")
    monkeypatch.setattr(readers, "check_pdf", check)
    with pytest.raises(ValueError, match=r"^the PDF reader got stuck on this file$"):
        attachments.validate_document(b"%PDF", "pdf")


def test_the_table_model_does_not_keep_the_cores_busy_while_it_waits():
    """Its threads did, so three files read at once took twice as long. Asks the sessions PyMuPDF itself makes."""
    code = ("import sys\n"
            "from ml_researcher import pdfworker\n"
            "sys.argv[1] == 'helper' and pdfworker._threads_sleep_while_waiting()\n"
            "import onnxruntime as ort\n"
            "made, real = [], ort.InferenceSession\n"
            "def session(*args, **kwargs):\n"
            "    made.append(real(*args, **kwargs)); return made[-1]\n"
            "ort.InferenceSession = session\n"
            "import pymupdf\n"
            "page = pymupdf.open().new_page()\n"
            "for i in range(5):\n"
            "    page.draw_line((50, 50 + 20 * i), (250, 50 + 20 * i))\n"
            "    page.draw_line((50 + 50 * i, 50), (50 + 50 * i, 130))\n"
            "page.find_tables()\n"
            "def spins(s):\n"
            "    try: return s.get_session_options().get_session_config_entry('session.intra_op.allow_spinning')\n"
            "    except RuntimeError: return 'default'\n"
            "print(len(made) > 0, {spins(s) for s in made})\n")
    for how, want in (("helper", "True {'0'}"), ("as before", "True {'default'}")):
        done = subprocess.run([sys.executable, "-c", code, how], capture_output=True, text=True, timeout=60)
        assert done.stdout.splitlines()[-1:] == [want], done.stdout + done.stderr


def test_stays_off_on_windows(monkeypatch):
    monkeypatch.setattr(pdfworker, "_on", False)
    monkeypatch.setattr(sys, "platform", "win32")
    real_use()
    assert not pdfworker._on


def test_jobs_switch_the_helper_on(monkeypatch, tmp_path):
    events = []
    monkeypatch.setattr(pdfworker, "use", lambda: events.append("helper on"))
    monkeypatch.setattr(jobs, "setup_logging", lambda app: None)
    monkeypatch.setattr(jobs.ratelimit, "batch_mode", lambda: None)
    monkeypatch.setattr(jobs, "run_job", lambda job_id, conn: events.append(job_id))
    monkeypatch.setattr(sys, "argv", ["jobs", "run", "job1", "--db", str(tmp_path / "jobs.sqlite")])
    jobs.main()
    assert events == ["helper on", "job1"]


def test_the_terminal_chat_goes_on_after_a_pdf_that_ends_the_reader(monkeypatch, tmp_path, uploads, capsys):
    p = tmp_path / "stuck.pdf"
    p.write_bytes(_pdf(1))
    events, typed = [], iter([f"/file {p} what is it?", "/remember", "/quit"])

    def read(path, **kwargs):
        events.append(path.name)
        raise pdfworker.HelperDied("the PDF reader got stuck on this file")
    monkeypatch.setattr(pdfworker, "use", lambda: events.append("helper on"))
    monkeypatch.setattr(readers, "read_sections", read)
    monkeypatch.setattr(chat, "setup_logging", lambda app: None)
    monkeypatch.setattr(chat, "CHECKPOINT_DB", tmp_path / "chat.sqlite")
    monkeypatch.setattr(chat.memory, "command", lambda text: f"answer to {text}")
    monkeypatch.setattr("builtins.input", lambda prompt: next(typed))
    monkeypatch.setattr(sys, "argv", ["chat"])
    chat.main()
    assert events == ["helper on", "stuck.pdf"]
    out = capsys.readouterr().out
    assert "error: 'stuck.pdf': the PDF reader got stuck on this file\n" in out
    assert out.index("answer to /remember") > out.index("error:")


def test_save_to_notes_does_not_leave_a_pdf_that_ends_the_reader(uploads, tmp_path):
    """Every ingest run would lose up to 180 s on it and fail."""
    meta = attachments.save_doc_upload(_pdf(1), "paper.pdf")
    copy = tmp_path / "notes" / "Imported" / "paper.pdf"

    def save(error):
        def fail(p, mtime):
            assert p == copy and p.is_file()
            raise error
        with pytest.raises(type(error)):
            attachments.promote_to_notes(meta, tmp_path / "notes", SimpleNamespace(upsert_file=fail))
    save(pdfworker.HelperDied("stuck"))
    assert not copy.exists()
    save(ConnectionError("no network"))                             # as before: the next ingest adds it
    assert copy.exists()
    save(pdfworker.HelperDied("stuck"))                             # it was there already: not ours to delete
    assert copy.exists()


def test_a_read_cut_off_by_closing_the_app_is_not_blamed_on_the_pdf(helper, monkeypatch, tmp_path):
    """HelperDied would make "Save to Notes" delete its copy of a good PDF."""
    p = tmp_path / "a.pdf"
    p.write_bytes(_pdf(1, picture=True))
    monkeypatch.setattr(pdfworker, "_closing", False)
    monkeypatch.setattr(readers, "caption", lambda *a, **k: pdfworker._app_closes() or "x")
    for _ in range(2):                                              # while it is read, and before the next one
        with pytest.raises(RuntimeError, match=r"^the app is closing$") as e:
            readers.read_sections(p, 1)
        assert type(e.value) is RuntimeError and not helper._free


def test_ingest_switches_the_helper_on(monkeypatch, tmp_path):
    (tmp_path / "a.pdf").write_bytes(b"%PDF")
    events = []
    monkeypatch.setattr(pdfworker, "use", lambda: events.append("helper on"))
    monkeypatch.setattr(ingest, "STORE", SimpleNamespace(
        indexed_files=dict, upsert_file=lambda p, mtime: events.append(p.name) or 1, delete_paths=lambda paths: None,
        count=lambda: 1, mark_ingested=lambda: None))
    _run_ingest(monkeypatch, tmp_path)
    assert events == ["helper on", "a.pdf"]


def _run_ingest(monkeypatch, *args):
    with monkeypatch.context() as m:
        m.setattr(ingest, "setup_logging", lambda app: None)
        m.setattr(ingest.ratelimit, "batch_mode", lambda: None)
        m.setattr(sys, "argv", ["ingest", *map(str, args)])
        ingest.main()


def test_ingest_skips_a_stuck_or_crashing_pdf(helper, monkeypatch, tmp_path, caplog, capsys):
    """It is a failed file like any other: named in the log, its older chunks stay, the next run tries it again. All
    other PDFs get the same chunks as without a helper."""
    client = chromadb.PersistentClient(str(tmp_path / "chroma"))
    monkeypatch.setattr(store_chroma, "_chroma", lambda: client)
    monkeypatch.setattr(store_chroma, "CHROMA_DIR", tmp_path / "chroma")
    monkeypatch.setattr(store_chroma, "embed_batch", lambda texts, kind: [np.array([1.0, 0.0])] * len(texts))
    index = store_chroma.notes_index("notes", False)
    monkeypatch.setattr(ingest, "STORE", index)
    monkeypatch.setattr(readers, "caption", lambda png, *a, **k: f"A picture of {len(png)} bytes")
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "n.md").write_text("# Title\n" + "A note. " * 30)
    for name, pages in (("a.pdf", 1), ("crash.pdf", 1), ("stuck.pdf", 2), ("z.pdf", 7)):
        (notes / name).write_bytes(_pdf(pages, picture=name == "z.pdf"))
    _here(monkeypatch, _run_ingest, monkeypatch, notes)             # ingest reads all of them itself
    before = index.collection().get(include=["documents", "metadatas"])
    assert {Path(f).name for f in index.indexed_files()} == {"a.pdf", "crash.pdf", "stuck.pdf", "z.pdf", "n.md"}

    bad = {"crash.pdf": _pdf(2) + b"\n%crash", "stuck.pdf": _stuck()}
    for name, blob in bad.items():
        (notes / name).write_bytes(blob)
        os.utime(notes / name, (1_700_000_000, 1_700_000_000))
    _helpers_first_run(monkeypatch, "import os, pymupdf; read = pymupdf.open; "
                                    "pymupdf.open = lambda p, *a, **k: os.kill(os.getpid(), 9) "
                                    "if b'%crash' in open(p, 'rb').read() else read(p, *a, **k)")
    monkeypatch.setattr(pdfworker, "PAGE_SECONDS", 6)
    capsys.readouterr()
    with caplog.at_level("INFO", "ml_researcher.ingest"):
        _run_ingest(monkeypatch, notes, "--force")                  # reads all five again, smallest first
    done = {Path(r.json_fields["path"]).name: r.json_fields for r in caplog.records}
    assert {name: f["status"] for name, f in done.items()} == {
        "a.pdf": "ok", "crash.pdf": "failed", "stuck.pdf": "failed", "z.pdf": "ok", "n.md": "ok"}
    printed = capsys.readouterr().out
    for name, error in (("crash.pdf", "the PDF reader stopped unexpectedly"),
                        ("stuck.pdf", "the PDF reader got stuck on this file (over 6 s on one page)")):
        assert done[name]["error"] == error and f"failed {name}: {error}" in printed
        assert (notes / name).read_bytes() == bad[name] and (notes / name).stat().st_mtime == 1_700_000_000
    after = index.collection().get(include=["documents", "metadatas"])
    was, now = ({i: (text, meta) for i, text, meta in zip(d["ids"], d["documents"], d["metadatas"], strict=True)}
                for d in (before, after))
    assert was == now and "A picture of" in str(now)
    todo = ingest.plan(ingest.discover({"roots": [str(notes)]}) | {"roots": [str(notes)]})["todo"]
    assert sorted(Path(f["path"]).name for f in todo) == ["crash.pdf", "stuck.pdf"]    # not marked as indexed


def test_crashing_pdf_on_used_helper_is_tried_only_once(helper, monkeypatch, tmp_path):
    ok, crash = tmp_path / "ok.pdf", tmp_path / "crash.pdf"
    ok.write_bytes(_pdf(1))
    crash.write_bytes(_pdf(1) + b"\n%crash")
    starts = []
    _helpers_first_run(monkeypatch, "import os, pymupdf; read = pymupdf.open; "
                                    "pymupdf.open = lambda p, *a, **k: os.kill(os.getpid(), 9) "
                                    "if (isinstance(p, (str, os.PathLike)) and b'%crash' in open(p, 'rb').read()) "
                                    "else read(p, *a, **k)")
    popen = pdfworker.subprocess.Popen
    monkeypatch.setattr(pdfworker.subprocess, "Popen", lambda *a, **k: starts.append(1) or popen(*a, **k))
    assert readers.pdf_page_count(ok) == 1 and len(starts) == 1
    with pytest.raises(pdfworker.HelperDied):
        readers.pdf_page_count(crash)
    assert len(starts) == 1 and not helper._free and not helper._busy


def test_a_crashing_pdf_is_read_once_and_the_other_idle_helpers_survive(helper, monkeypatch, tmp_path):
    ok, crash, tries = tmp_path / "ok.pdf", tmp_path / "crash.pdf", tmp_path / "tries"
    ok.write_bytes(_pdf(1))
    crash.write_bytes(_pdf(1) + b"\n%crash")
    _helpers_first_run(monkeypatch, "import os, pymupdf; read = pymupdf.open; pymupdf.open = lambda p, *a, **k: "
                                    f"(open({str(tries)!r}, 'a').write('x'), os.kill(os.getpid(), 11)) "
                                    "if (isinstance(p, (str, os.PathLike)) and b'%crash' in open(p, 'rb').read()) "
                                    "else read(p, *a, **k)")
    idle = []
    for _ in range(3):                                              # as after three files read at once
        assert readers.pdf_page_count(ok) == 1
        idle.append(helper._free.pop())
    helper._free.extend(idle)
    with pytest.raises(pdfworker.HelperDied, match=r"^the PDF reader stopped unexpectedly$"):
        readers.pdf_page_count(crash)
    assert tries.read_text() == "x" and idle[2].proc.returncode == -signal.SIGSEGV
    assert helper._free == idle[:2] and [h.proc.poll() for h in idle[:2]] == [None, None]

    idle[1].proc.kill()                                             # the next one to be used, while it is idle
    idle[1].proc.wait(timeout=10)
    assert readers.pdf_page_count(ok) == 1 and helper._free == idle[:1] and not helper._busy


def test_helper_killed_while_idle_then_good_pdf_reads_normally(helper, tmp_path):
    p = tmp_path / "ok.pdf"
    p.write_bytes(_pdf(2))
    assert readers.pdf_page_count(p) == 2
    first = helper._free[0].proc
    first.kill()
    first.wait(timeout=10)
    assert readers.pdf_page_count(p) == 2
    assert len(helper._free) == 1 and helper._free[0].proc.pid != first.pid


def test_idle_exit_at_same_moment_as_request_still_works(helper, monkeypatch, tmp_path):
    p = tmp_path / "ok.pdf"
    p.write_bytes(_pdf(2))
    assert readers.pdf_page_count(p) == 2
    first = helper._free[0]
    first_pid = first.proc.pid
    real_send = pdfworker._send

    def send_as_idle_exits(pipe, msg):
        if pipe is first.proc.stdin:
            first.proc.stdin.close()         # helper receives EOF -> exits cleanly with code 0 right now
            first.proc.wait(timeout=10)
            raise BrokenPipeError("idle exit race")
        return real_send(pipe, msg)

    monkeypatch.setattr(pdfworker, "_send", send_as_idle_exits)
    assert readers.pdf_page_count(p) == 2
    assert len(helper._free) == 1 and helper._free[0].proc.pid != first_pid

