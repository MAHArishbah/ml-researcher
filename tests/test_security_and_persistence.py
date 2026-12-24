"""Security guards (secret redaction, SSRF host checks) and atomic JSON / thread-safe memory persistence."""
import socket
from pathlib import Path

import chromadb
import numpy as np
import pytest

from ml_researcher import codeindex, config, memory, urlreader


def test_secret_files_and_redaction():
    for secret_name in (".env", ".env.local", "id_rsa", "cert.pem", "gcp_service_account.json", "my_secrets.yaml"):
        assert codeindex.is_secret_file(Path(secret_name)), secret_name
    for safe_name in ("train.py", "model_config.yaml", "tokenizer.json"):
        assert not codeindex.is_secret_file(Path(safe_name)), safe_name

    src = (
        'OPENAI = "sk-proj-1234567890abcdefghijklmnop"\n'
        'GH = "ghp_1234567890abcdefghijklmnopqrstuvwxyz"\n'
        'api_key = "MySuperSecretKey123"\n'
        'pad_token = "<eos>"\n'
        'special_token = "bos_token_value_123"\n'
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA...\n-----END RSA PRIVATE KEY-----\n"
    )
    cleaned, count = codeindex.redact(src)
    assert count == 4
    assert "sk-proj-" not in cleaned and "ghp_" not in cleaned and "MySuperSecretKey123" not in cleaned
    assert "BEGIN RSA PRIVATE KEY" not in cleaned
    assert 'pad_token = "<eos>"' in cleaned
    assert 'special_token = "bos_token_value_123"' in cleaned


@pytest.mark.parametrize("line", [
    "api_key: a8f3b2c9d1e4f6a7", "  - db_password: mypassword123  # prod", "export API_KEY=abcdef123456",
    "API_KEY=abcdef123456 python run.py", "api_key = a8f3b2c9d1e4f6a7", "run --api-key abcdef123456 --x",
    '{"password": "abcdef123456"}', 'os.environ["HF_TOKEN"] = "abcdef123456"', "password: abcdef123456\r",
    'curl -H "Authorization: Bearer abcdefghij1234567890"', "{api_key: a8f3b2c9d1e4f6a7, x: 1}",
])
def test_redact_hides_secrets_in_config_and_shell(line):
    cleaned, count = codeindex.redact(line)
    assert count == 1 and "<redacted>" in cleaned and "123456" not in cleaned and "a8f3" not in cleaned


@pytest.mark.parametrize("line", [
    "tokenizer: meta-llama/Llama-2-7b-hf", "token = batch_tokens_v2", "tokens: Float32Tensor", "TOKEN=$OTHER_TOKEN_123",
    "max_tokens=args.max_tokens_1024", "token_url: https://auth.example.com/v2/oauth", "pad_token: endoftext_50256",
    "if token == expected_token_12:", "token = get_token(x1, y2)", "def f(tokens: Float32Tensor, n): pass",
])
def test_redact_leaves_ordinary_code_alone(line):
    assert codeindex.redact(line) == (line, 0)


def test_urlreader_parse_and_ssrf_guards(monkeypatch):
    assert urlreader.parse_read("https://example.com/post.html") is None            # opt-in /read required
    assert urlreader.parse_read("/read https://example.com/p, explain this") == (
        "https://example.com/p", "explain this")

    with pytest.raises(urlreader.ReadError, match="only https://"):
        urlreader._check_host("http://example.com/page")

    def fake_dns(ip_list):
        return lambda *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 443)) for ip in ip_list]

    for blocked in (["127.0.0.1"], ["10.0.0.5"], ["169.254.169.254"], ["93.184.216.34", "192.168.1.1"], ["::1"]):
        monkeypatch.setattr(urlreader.socket, "getaddrinfo", fake_dns(blocked))
        with pytest.raises(urlreader.ReadError, match="non-public"):
            urlreader._check_host("https://example.com/page")

    monkeypatch.setattr(urlreader.socket, "getaddrinfo", fake_dns(["93.184.216.34"]))
    assert urlreader._check_host("https://example.com/page") == "93.184.216.34"


def test_atomic_json_handles_corrupt_and_leaves_no_temps(tmp_path):
    target = tmp_path / "cache.json"
    assert config.read_json(target) == {}

    target.write_text("{truncated json", encoding="utf-8")
    assert config.read_json(target) == {}                                           # corrupt file doesn't crash

    config.write_json(target, {"k": "v", "unicode": "∇L"})
    assert config.read_json(target) == {"k": "v", "unicode": "∇L"}
    assert list(tmp_path.iterdir()) == [target]                                     # no leftover .tmp files


def test_memory_profile_dedupe_and_cleanup(tmp_path, monkeypatch):
    client = chromadb.PersistentClient(str(tmp_path / "chroma"))
    monkeypatch.setattr(memory, "_chroma", lambda: client)
    monkeypatch.setattr(memory, "_col", None)
    monkeypatch.setattr(memory, "MEMORY_FILE", tmp_path / "memory.json")
    monkeypatch.setattr(memory, "embed", lambda text, kind: np.array([1.0, 0.0] if "jax" in text.lower()
                                                                     else [0.0, 1.0], dtype=np.float32))

    note = memory.command("/remember learning style: bottom-up")
    assert "learning_style" in note and memory.profile() == {"learning_style": "bottom-up"}
    memory.set_profile("learning_style", None)
    assert memory.profile() == {}

    m1 = memory.add("Uses JAX for diffusion models", 6, "fact", thread_id="t1")
    m2 = memory.add("Uses JAX for score-based models", 8, "fact", thread_id="t1")   # same vector -> deduped
    assert m1 == m2
    m3 = memory.add("Prefers step-by-step derivations", 7, "preference", thread_id="t2")
    all_mems = memory.all_memories()
    assert len(all_mems) == 2
    assert next(m for m in all_mems if m["id"] == m1)["importance"] == 8

    memory.forget_thread("t1")
    assert [m["id"] for m in memory.all_memories()] == [m3]
    memory.delete(m3)
    assert memory.all_memories() == []
