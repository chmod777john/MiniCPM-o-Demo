"""Recorder root configuration is independent of Gateway application pages."""
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize(("configured", "environment", "recording", "expected"), [
    ("/cli/root", "/env/root", "/config/root", "/cli/root"),
    (None, "/env/root", "/config/root", "/env/root"),
    (None, None, "/config/root", "/config/root"),
    (None, None, None, "data/sessions"),
])
def test_sessions_root_precedence(monkeypatch, tmp_path, configured, environment, recording, expected):
    import config
    import gateway
    cfg = SimpleNamespace(recording=SimpleNamespace(dir=recording), data_dir="data")
    monkeypatch.setattr(config, "get_config", lambda: cfg)
    monkeypatch.setattr(gateway, "_BASE_DIR", str(tmp_path))
    monkeypatch.setitem(gateway.GATEWAY_CONFIG, "session_dir", configured)
    if environment:
        monkeypatch.setenv("O5_SESSION_DATA_DIR", environment)
    else:
        monkeypatch.delenv("O5_SESSION_DATA_DIR", raising=False)
    target = Path(expected) if expected.startswith("/") else tmp_path / expected
    assert Path(gateway._sessions_root()) == target.resolve()
