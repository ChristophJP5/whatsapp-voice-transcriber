import pytest

from src.integrations.whatsapp_bridge import WhatsAppBridge


def test_qr_event_prefers_ascii_payload(tmp_path):
    received = []

    bridge = WhatsAppBridge(
        temp_dir=str(tmp_path / "temp"),
        session_dir=str(tmp_path / "session"),
        on_qr=received.append,
    )

    bridge._handle_event(
        {
            "event": "qr",
            "data": {
                "qr": "raw-token",
                "qr_ascii": "██\n██",
            },
        }
    )

    assert received == ["██\n██"]


def test_qr_event_falls_back_to_raw_payload(tmp_path):
    received = []

    bridge = WhatsAppBridge(
        temp_dir=str(tmp_path / "temp"),
        session_dir=str(tmp_path / "session"),
        on_qr=received.append,
    )

    bridge._handle_event(
        {
            "event": "qr",
            "data": {
                "qr": "raw-token",
            },
        }
    )

    assert received == ["raw-token"]


def test_bridge_uses_bundled_browser_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("PUPPETEER_EXECUTABLE_PATH", raising=False)

    bridge = WhatsAppBridge(
        temp_dir=str(tmp_path / "temp"),
        session_dir=str(tmp_path / "session"),
    )

    assert bridge._configured_browser_path() is None


def test_bridge_uses_explicit_browser_override(tmp_path, monkeypatch):
    monkeypatch.setenv("PUPPETEER_EXECUTABLE_PATH", "/custom/chrome")

    bridge = WhatsAppBridge(
        temp_dir=str(tmp_path / "temp"),
        session_dir=str(tmp_path / "session"),
    )

    assert bridge._configured_browser_path() == "/custom/chrome"


def test_bridge_runtime_check_reports_missing_npm_dependencies(tmp_path, monkeypatch):
    bridge = WhatsAppBridge(
        temp_dir=str(tmp_path / "temp"),
        session_dir=str(tmp_path / "session"),
    )

    monkeypatch.setattr("src.integrations.whatsapp_bridge.shutil.which", lambda _: "/usr/bin/node")
    monkeypatch.setattr(bridge, "_project_root", lambda: tmp_path)

    with pytest.raises(RuntimeError, match="npm install"):
        bridge._ensure_bridge_runtime()


def test_bridge_runtime_check_accepts_installed_npm_dependencies(tmp_path, monkeypatch):
    node_modules = tmp_path / "node_modules"
    for package_name in ("whatsapp-web.js", "qrcode-terminal", "mime-types"):
        package_dir = node_modules / package_name
        package_dir.mkdir(parents=True)
        (package_dir / "package.json").write_text("{}")

    bridge = WhatsAppBridge(
        temp_dir=str(tmp_path / "temp"),
        session_dir=str(tmp_path / "session"),
    )

    monkeypatch.setattr("src.integrations.whatsapp_bridge.shutil.which", lambda _: "/usr/bin/node")
    monkeypatch.setattr(bridge, "_project_root", lambda: tmp_path)

    bridge._ensure_bridge_runtime()


def test_audio_downloaded_prefers_chat_id_for_reply_target(tmp_path):
    received = []

    bridge = WhatsAppBridge(
        temp_dir=str(tmp_path / "temp"),
        session_dir=str(tmp_path / "session"),
        on_voice_message=lambda *args: received.append(args),
    )

    bridge._handle_event(
        {
            "event": "audio_downloaded",
            "data": {
                "filepath": "/tmp/audio.ogg",
                "chatId": "120363025000000000@g.us",
                "sender": "+491111",
                "messageId": "abc123",
            },
        }
    )

    assert received == [('/tmp/audio.ogg', '120363025000000000@g.us', '+491111', 'abc123')]