import json
import logging
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)

class WhatsAppBridge:
    """
    Python wrapper around the Node.js whatsapp-web.js bridge.
    Communicates via JSON lines over stdin/stdout.
    """
    
    def __init__(self, 
                 temp_dir: str = "./temp",
                 session_dir: str = "./.wa-session",
                 on_voice_message: Optional[Callable[..., None]] = None,
                 on_qr: Optional[Callable[[str], None]] = None,
                 on_ready: Optional[Callable[[], None]] = None):
        self.temp_dir = Path(temp_dir)
        self.session_dir = Path(session_dir)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        
        self.on_voice_message = on_voice_message
        self.on_qr = on_qr
        self.on_ready = on_ready
        
        self._process: Optional[subprocess.Popen] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._ready = threading.Event()
        self._lock = threading.Lock()

    def _configured_browser_path(self) -> Optional[str]:
        browser_path = os.environ.get("PUPPETEER_EXECUTABLE_PATH", "").strip()
        if browser_path:
            logger.info(f"Using configured browser for Puppeteer: {browser_path}")
            return browser_path

        logger.info("Using Puppeteer's bundled browser")
        return None
    
    def _bridge_script_path(self) -> str:
        return str(Path(__file__).parent / "wa-bridge.js")

    def _project_root(self) -> Path:
        return Path(__file__).resolve().parents[2]

    def _missing_node_dependency(self) -> Optional[str]:
        node_modules = self._project_root() / "node_modules"
        for package_name in ("whatsapp-web.js", "qrcode-terminal", "mime-types"):
            package_json = node_modules / package_name / "package.json"
            if not package_json.exists():
                return package_name
        return None

    def _ensure_bridge_runtime(self):
        if shutil.which("node") is None:
            raise RuntimeError(
                "Node.js is required for the WhatsApp Web bridge. Install Node.js and rerun the daemon."
            )

        missing_dependency = self._missing_node_dependency()
        if missing_dependency:
            raise RuntimeError(
                "The WhatsApp integration uses a small Node.js bridge. "
                f"Missing npm dependency '{missing_dependency}'. "
                f"Run 'npm install' in {self._project_root()} and start again."
            )
    
    def start(self):
        self._ensure_bridge_runtime()

        env = os.environ.copy()
        env["WA_TEMP_DIR"] = str(self.temp_dir.absolute())
        env["WA_SESSION_DIR"] = str(self.session_dir.absolute())
        if "WA_HEADLESS" not in env:
            env["WA_HEADLESS"] = "false" if sys.stdout.isatty() else "true"
        logger.info(f"WhatsApp bridge headless mode: {env['WA_HEADLESS']}")
        browser_path = self._configured_browser_path()
        if browser_path:
            env["PUPPETEER_EXECUTABLE_PATH"] = browser_path
        else:
            env.pop("PUPPETEER_EXECUTABLE_PATH", None)
        
        cmd = ["node", self._bridge_script_path()]
        
        logger.info(f"Starting WhatsApp bridge: {' '.join(cmd)}")
        self._process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            cwd=str(self._project_root()),
        )
        
        self._reader_thread = threading.Thread(target=self._read_loop, daemon=True)
        self._reader_thread.start()
        
        # Also start stderr reader for debugging
        self._stderr_thread = threading.Thread(target=self._stderr_loop, daemon=True)
        self._stderr_thread.start()
        
        logger.info("WhatsApp bridge started")
    
    def _read_loop(self):
        """Read JSON lines from stdout."""
        for line in self._process.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
                self._handle_event(payload)
            except json.JSONDecodeError:
                logger.warning(f"Invalid JSON from bridge: {line[:200]}")
            except Exception as e:
                logger.error(f"Error handling event: {e}")
    
    def _stderr_loop(self):
        """Read stderr for debug logging."""
        for line in self._process.stderr:
            line = line.strip()
            if line:
                logger.info(f"[Node] {line}")
    
    def _handle_event(self, payload: dict):
        event = payload.get("event")
        data = payload.get("data", {})
        
        if event == "qr":
            qr = data.get("qr_ascii") or data.get("qr", "")
            logger.info("QR code received — scan with WhatsApp")
            if self.on_qr:
                self.on_qr(qr)
        
        elif event == "authenticated":
            logger.info("WhatsApp authenticated")
        
        elif event == "auth_failure":
            logger.error(f"Auth failure: {data.get('message')}")
        
        elif event == "ready":
            logger.info("WhatsApp ready")
            self._ready.set()
            if self.on_ready:
                self.on_ready()
        
        elif event == "disconnected":
            logger.warning(f"WhatsApp disconnected: {data.get('reason')}")
            self._ready.clear()
        
        elif event == "voice_message":
            logger.info(f"Voice message from {data.get('from')}")
        
        elif event == "audio_downloaded":
            filepath = data.get("filepath")
            chat_id = data.get("chatId") or data.get("sender")
            sender = data.get("sender") or chat_id
            msg_id = data.get("messageId")
            logger.info(f"Audio downloaded: {filepath} from {sender} in chat {chat_id}")
            if self.on_voice_message:
                try:
                    self.on_voice_message(filepath, chat_id, sender, msg_id)
                except TypeError:
                    try:
                        self.on_voice_message(filepath, chat_id, sender)
                    except TypeError:
                        self.on_voice_message(filepath, chat_id)
        
        elif event == "sent":
            if data.get("success"):
                logger.info(f"Message sent to {data.get('to')}")
            else:
                logger.error(f"Failed to send to {data.get('to')}: {data.get('error')}")
        
        elif event == "error":
            logger.error(f"Bridge error: {data}")
        
        elif event == "status":
            logger.info(f"Bridge status: {data}")

        elif event == "startup":
            logger.info(f"Bridge startup: {data}")
    
    def send_message(self, to: str, text: str, reply_to: str = None, message_id: str = None, **kwargs) -> bool:
        """Send a text message, optionally as a reply to an original message."""
        reply_target = reply_to if reply_to is not None else message_id
        if reply_target is None:
            reply_target = kwargs.get("replyTo") or kwargs.get("quoted_message_id")
        with self._lock:
            if not self._process or self._process.poll() is not None:
                logger.error("Bridge process not running")
                return False
            
            cmd = {"action": "send", "to": to, "text": text}
            if reply_target is not None:
                cmd["replyTo"] = reply_target
            try:
                line = json.dumps(cmd) + "\n"
                self._process.stdin.write(line)
                self._process.stdin.flush()
                return True
            except Exception as e:
                logger.error(f"Failed to send command: {e}")
                return False
    
    def wait_for_ready(self, timeout: Optional[float] = 60.0) -> bool:
        """Wait for WhatsApp to be ready (after QR scan); None waits forever."""
        return self._ready.wait(timeout)
    
    def is_ready(self) -> bool:
        return self._ready.is_set()

    def is_alive(self) -> bool:
        """True while the Node bridge process still runs."""
        return self._process is not None and self._process.poll() is None
    
    def stop(self):
        """Gracefully stop the bridge."""
        if not self._process:
            return
        
        try:
            cmd = {"action": "quit"}
            line = json.dumps(cmd) + "\n"
            self._process.stdin.write(line)
            self._process.stdin.flush()
            self._process.wait(timeout=10)
        except Exception:
            pass
        
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except Exception:
                self._process.kill()
        
        logger.info("WhatsApp bridge stopped")
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, *args):
        self.stop()
