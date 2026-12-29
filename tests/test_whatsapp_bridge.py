import io
import json
import logging
import subprocess
from types import SimpleNamespace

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


class FakeProcess:
    def __init__(self, quit_exits=True, terminate_exits=True):
        self.stdin = io.StringIO()
        self.quit_exits = quit_exits
        self.terminate_exits = terminate_exits
        self.terminated = False
        self.killed = False
        self.wait_timeouts = []
        self.returncode = None

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.wait_timeouts.append(timeout)
        if timeout == 10 and self.quit_exits:
            self.returncode = 0
            return 0
        if timeout == 5 and self.terminate_exits:
            self.returncode = 0
            return 0
        raise subprocess.TimeoutExpired(cmd="node", timeout=timeout)

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True


def test_ready_event_sets_ready_state_and_calls_callback(tmp_path):
    ready_calls = []
    bridge = WhatsAppBridge(
        temp_dir=str(tmp_path / "temp"),
        session_dir=str(tmp_path / "session"),
        on_ready=lambda: ready_calls.append(True),
    )

    bridge._handle_event({"event": "ready", "data": {}})

    assert bridge.is_ready() is True
    assert ready_calls == [True]

    bridge._handle_event({"event": "disconnected", "data": {"reason": "logout"}})

    assert bridge.is_ready() is False


def test_unknown_events_are_ignored(tmp_path):
    bridge = WhatsAppBridge(
        temp_dir=str(tmp_path / "temp"),
        session_dir=str(tmp_path / "session"),
    )

    bridge._handle_event({"event": "unheard-of", "data": {}})


def test_audio_downloaded_falls_back_to_shorter_voice_callbacks(tmp_path):
    received_three = []
    bridge = WhatsAppBridge(
        temp_dir=str(tmp_path / "temp"),
        session_dir=str(tmp_path / "session"),
        on_voice_message=lambda filepath, chat_id, sender: received_three.append(
            (filepath, chat_id, sender)
        ),
    )
    bridge._handle_event(
        {
            "event": "audio_downloaded",
            "data": {"filepath": "/tmp/audio.ogg", "sender": "+491111", "messageId": "m"},
        }
    )

    assert received_three == [("/tmp/audio.ogg", "+491111", "+491111")]

    received_two = []
    bridge.on_voice_message = lambda filepath, chat_id: received_two.append((filepath, chat_id))
    bridge._handle_event(
        {
            "event": "audio_downloaded",
            "data": {"filepath": "/tmp/audio.ogg", "chatId": "chat-1"},
        }
    )

    assert received_two == [("/tmp/audio.ogg", "chat-1")]


def test_audio_downloaded_without_callback_is_ignored(tmp_path):
    bridge = WhatsAppBridge(
        temp_dir=str(tmp_path / "temp"),
        session_dir=str(tmp_path / "session"),
    )

    bridge._handle_event(
        {"event": "audio_downloaded", "data": {"filepath": "/tmp/audio.ogg"}}
    )


def test_event_logging_levels(tmp_path, caplog):
    bridge = WhatsAppBridge(
        temp_dir=str(tmp_path / "temp"),
        session_dir=str(tmp_path / "session"),
    )

    with caplog.at_level(logging.INFO):
        bridge._handle_event({"event": "authenticated", "data": {}})
        bridge._handle_event({"event": "auth_failure", "data": {"message": "bad"}})
        bridge._handle_event({"event": "voice_message", "data": {"from": "+491111"}})
        bridge._handle_event({"event": "sent", "data": {"success": True, "to": "+49111"}})
        bridge._handle_event(
            {"event": "sent", "data": {"success": False, "to": "+49111", "error": "nope"}}
        )
        bridge._handle_event({"event": "error", "data": {"error": "boom"}})
        bridge._handle_event({"event": "status", "data": {"phase": "loading_screen"}})
        bridge._handle_event({"event": "startup", "data": {"headless": True}})

    assert "WhatsApp authenticated" in caplog.text
    assert "Auth failure: bad" in caplog.text
    assert "Voice message from +491111" in caplog.text
    assert "Message sent to +49111" in caplog.text
    assert "Failed to send to +49111: nope" in caplog.text
    assert "Bridge error: {'error': 'boom'}" in caplog.text
    assert "Bridge status: {'phase': 'loading_screen'}" in caplog.text
    assert "Bridge startup: {'headless': True}" in caplog.text


def test_read_loop_skips_blank_lines_and_reports_bad_payloads(tmp_path, caplog):
    def fail_on_qr(qr):
        raise RuntimeError("callback failed")

    bridge = WhatsAppBridge(
        temp_dir=str(tmp_path / "temp"),
        session_dir=str(tmp_path / "session"),
        on_qr=fail_on_qr,
    )
    bridge._process = SimpleNamespace(
        stdout=["", "   \n", "not json", '{"event": "qr", "data": {"qr": "token"}}']
    )

    with caplog.at_level(logging.INFO):
        bridge._read_loop()

    assert "Invalid JSON from bridge" in caplog.text
    assert "Error handling event: callback failed" in caplog.text


def test_read_loop_dispatches_events(tmp_path):
    received = []
    bridge = WhatsAppBridge(
        temp_dir=str(tmp_path / "temp"),
        session_dir=str(tmp_path / "session"),
        on_qr=received.append,
    )
    bridge._process = SimpleNamespace(
        stdout=['{"event": "qr", "data": {"qr": "token"}}']
    )

    bridge._read_loop()

    assert received == ["token"]


@pytest.mark.parametrize(
    ("kwargs", "expected_reply"),
    [
        ({"reply_to": "reply"}, "reply"),
        ({"message_id": "message"}, "message"),
        ({"replyTo": "kwarg-reply"}, "kwarg-reply"),
        ({"quoted_message_id": "kwarg-quoted"}, "kwarg-quoted"),
        ({}, None),
    ],
)
def test_send_message_writes_json_line_with_expected_reply(tmp_path, kwargs, expected_reply):
    bridge = WhatsAppBridge(
        temp_dir=str(tmp_path / "temp"),
        session_dir=str(tmp_path / "session"),
    )
    bridge._process = FakeProcess()

    assert bridge.send_message("49123@c.us", "Hallo", **kwargs) is True

    written = json.loads(bridge._process.stdin.getvalue())
    expected = {"action": "send", "to": "49123@c.us", "text": "Hallo"}
    if expected_reply is not None:
        expected["replyTo"] = expected_reply
    assert written == expected


def test_send_message_fails_without_running_bridge(tmp_path):
    bridge = WhatsAppBridge(
        temp_dir=str(tmp_path / "temp"),
        session_dir=str(tmp_path / "session"),
    )

    assert bridge.send_message("49123@c.us", "Hallo") is False


def test_send_message_fails_when_bridge_process_exited(tmp_path):
    bridge = WhatsAppBridge(
        temp_dir=str(tmp_path / "temp"),
        session_dir=str(tmp_path / "session"),
    )
    process = FakeProcess()
    process.returncode = 1
    bridge._process = process

    assert bridge.send_message("49123@c.us", "Hallo") is False
    assert process.stdin.getvalue() == ""


def test_send_message_reports_write_errors(tmp_path, caplog):
    class BrokenStdin:
        def write(self, line):
            raise OSError("pipe closed")

        def flush(self):
            raise AssertionError("flush must not run after a failed write")

    bridge = WhatsAppBridge(
        temp_dir=str(tmp_path / "temp"),
        session_dir=str(tmp_path / "session"),
    )
    bridge._process = SimpleNamespace(stdin=BrokenStdin(), poll=lambda: None)

    with caplog.at_level(logging.ERROR):
        assert bridge.send_message("49123@c.us", "Hallo") is False

    assert "Failed to send command" in caplog.text


def test_stop_without_process_is_a_noop(tmp_path):
    bridge = WhatsAppBridge(
        temp_dir=str(tmp_path / "temp"),
        session_dir=str(tmp_path / "session"),
    )

    bridge.stop()


def test_stop_quits_gracefully_without_terminating(tmp_path):
    bridge = WhatsAppBridge(
        temp_dir=str(tmp_path / "temp"),
        session_dir=str(tmp_path / "session"),
    )
    process = FakeProcess(quit_exits=True)
    bridge._process = process

    bridge.stop()

    assert json.loads(process.stdin.getvalue()) == {"action": "quit"}
    assert process.terminated is False
    assert process.killed is False


def test_stop_terminates_when_quit_times_out(tmp_path):
    bridge = WhatsAppBridge(
        temp_dir=str(tmp_path / "temp"),
        session_dir=str(tmp_path / "session"),
    )
    process = FakeProcess(quit_exits=False, terminate_exits=True)
    bridge._process = process

    bridge.stop()

    assert process.terminated is True
    assert process.killed is False
    assert process.wait_timeouts == [10, 5]


def test_stop_kills_when_terminate_times_out(tmp_path):
    bridge = WhatsAppBridge(
        temp_dir=str(tmp_path / "temp"),
        session_dir=str(tmp_path / "session"),
    )
    process = FakeProcess(quit_exits=False, terminate_exits=False)
    bridge._process = process

    bridge.stop()

    assert process.terminated is True
    assert process.killed is True


def test_is_alive_tracks_process_state(tmp_path):
    bridge = WhatsAppBridge(
        temp_dir=str(tmp_path / "temp"),
        session_dir=str(tmp_path / "session"),
    )

    assert bridge.is_alive() is False

    bridge._process = FakeProcess()
    assert bridge.is_alive() is True

    bridge._process.returncode = 0
    assert bridge.is_alive() is False