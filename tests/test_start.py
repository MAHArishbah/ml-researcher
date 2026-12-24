"""start.py must behave like `streamlit run ui.py`, with the first page's libraries loaded a little earlier."""
import json
import ssl
from types import SimpleNamespace

import pytest

import start


def test_saved_theme_is_used_from_the_start(tmp_path, monkeypatch):
    from ml_researcher import config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    assert start.options(["--server.port", "1"]) == ["--server.port", "1"]                  # nothing saved
    (tmp_path / "ui_prefs.json").write_text(json.dumps({"theme": "light"}))
    assert start.options(["--server.port", "1"]) == ["--theme.base", "light", "--server.port", "1"]
    assert start.options(["--theme.base=dark"]) == ["--theme.base=dark"]                    # the user's choice wins
    (tmp_path / "ui_prefs.json").write_text(json.dumps({"theme": "pink; rm"}))
    assert start.options([]) == []


def test_a_broken_library_does_not_stop_the_app(monkeypatch):
    asked = []

    def broken(name):
        asked.append(name)
        raise ImportError(name)
    monkeypatch.setattr(start, "wait_for_server", lambda: None)
    monkeypatch.setattr(start.importlib, "import_module", broken)
    start.load_first_page()
    assert asked == ["app_pages.first_load"]


@pytest.mark.parametrize("cert", [None, "cert.pem"])
def test_waits_for_the_server_with_http_and_https(cert, monkeypatch):
    """Asks this computer only, and accepts any certificate for this one request. No answer yet is not an error."""
    from streamlit import config, runtime
    tries, asked = [ConnectionRefusedError(), ssl.SSLError("handshake"), start.http.client.BadStatusLine("x"), None], []

    class Connection:
        def __init__(self, host, port, timeout, context=None):
            asked.append((type(self).__name__, host, port, context and (context.check_hostname, context.verify_mode)))

        def request(self, method, path):
            if error := tries.pop(0):
                raise error

        def getresponse(self):
            asked.append("answered")

        def close(self):
            pass
    before = ssl._create_default_https_context
    monkeypatch.setattr(start.http.client, "HTTPConnection", type("HTTP", (Connection,), {}))
    monkeypatch.setattr(start.http.client, "HTTPSConnection", type("HTTPS", (Connection,), {}))
    monkeypatch.setattr(runtime, "exists", lambda: True)
    monkeypatch.setattr(config, "get_option", {"server.port": 8501, "server.sslCertFile": cert}.get)
    start.wait_for_server(5)
    want = ("HTTPS", "127.0.0.1", 8501, (False, ssl.CERT_NONE)) if cert else ("HTTP", "127.0.0.1", 8501, None)
    assert asked == [want] * 4 + ["answered"]
    assert ssl._create_default_https_context is before and ssl.create_default_context().check_hostname


def test_waiting_for_the_server_never_takes_longer_than_said(monkeypatch):
    """Each try gets the time that is left, not all of it again."""
    from streamlit import runtime
    clock, given = SimpleNamespace(now=100.0), []

    def sleep(seconds):
        clock.now += seconds

    def no_answer(port, https, seconds):
        given.append(seconds)
        clock.now += min(seconds, 4)                                    # the server accepts, then says nothing
        raise TimeoutError
    monkeypatch.setattr(start, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))
    monkeypatch.setattr(start, "ask_server", no_answer)
    monkeypatch.setattr(runtime, "exists", lambda: True)
    start.wait_for_server(15)
    assert len(given) == 4 and all(0 < left <= 15 - 4 * n for n, left in enumerate(given))
    assert clock.now <= 115.1


def test_only_this_computer_can_open_the_app_by_default(tmp_path, monkeypatch):
    from streamlit import config
    monkeypatch.chdir(tmp_path)                         # must not depend on the folder it is started from
    monkeypatch.delenv("STREAMLIT_SERVER_ADDRESS", raising=False)
    monkeypatch.setattr(config, "_main_script_path", str(start.UI))
    before = config.get_config_options()
    try:
        assert config.get_config_options(True, {})["server.address"].value == "localhost"
        assert config.get_config_options(True, {"server.address": "0.0.0.0"})["server.address"].value == "0.0.0.0"
    finally:
        config._config_options = before
