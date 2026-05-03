import json
import logging
import os
import subprocess
import sys
import threading
import time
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
                 on_voice_message: Optional[Callable[[str, str], None]] = None,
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
        
        # Find Chrome/Chromium
        self._chrome_path = self._find_chrome()
    
    def _find_chrome(self) -> Optional[str]:
        candidates = [
            "/usr/bin/chromium",
            "/usr/bin/chromium-browser",
            "/usr/bin/google-chrome",
            "/usr/bin/google-chrome-stable",
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
        ]
        for c in candidates:
            if os.path.exists(c):
                logger.info(f"Found Chrome at: {c}")
                return c
        
        # Try which
        for cmd in ["chromium", "chromium-browser", "google-chrome", "chrome"]:
            try:
                result = subprocess.run(["which", cmd], capture_output=True, text=True, timeout=5)
                if result.returncode == 0 and result.stdout.strip():
                    path = result.stdout.strip()
                    logger.info(f"Found Chrome via 'which {cmd}': {path}")
                    return path
            except Exception:
                pass
        
        logger.warning("No Chrome/Chromium found. Puppeteer will use bundled version.")
        return None
    
    def _bridge_script_path(self) -> str:
        return str(Path(__file__).parent / "wa-bridge.js")
    
    def start(self):
        env = os.environ.copy()
        env["WA_TEMP_DIR"] = str(self.temp_dir.absolute())
        env["WA_SESSION_DIR"] = str(self.session_dir.absolute())
        if self._chrome_path:
            env["PUPPETEER_EXECUTABLE_PATH"] = self._chrome_path
        
        cmd = ["node", self._bridge_script_path()]
        
        logger.info(f"Starting WhatsApp bridge: {' '.join(cmd)}")
        self._process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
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
                logger.debug(f"[Node stderr] {line}")
    
    def _handle_event(self, payload: dict):
        event = payload.get("event")
        data = payload.get("data", {})
        
        if event == "qr":
            qr = data.get("qr", "")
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
            sender = data.get("sender")
            msg_id = data.get("messageId")
            logger.info(f"Audio downloaded: {filepath} from {sender}")
            if self.on_voice_message:
                self.on_voice_message(filepath, sender)
        
        elif event == "sent":
            if data.get("success"):
                logger.info(f"Message sent to {data.get('to')}")
            else:
                logger.error(f"Failed to send to {data.get('to')}: {data.get('error')}")
        
        elif event == "error":
            logger.error(f"Bridge error: {data}")
        
        elif event == "status":
            logger.debug(f"Status: ready={data.get('ready')}")
    
    def send_message(self, to: str, text: str) -> bool:
        """Send a text message."""
        with self._lock:
            if not self._process or self._process.poll() is not None:
                logger.error("Bridge process not running")
                return False
            
            cmd = {"action": "send", "to": to, "text": text}
            try:
                line = json.dumps(cmd) + "\n"
                self._process.stdin.write(line)
                self._process.stdin.flush()
                return True
            except Exception as e:
                logger.error(f"Failed to send command: {e}")
                return False
    
    def wait_for_ready(self, timeout: float = 60.0) -> bool:
        """Wait for WhatsApp to be ready (after QR scan)."""
        return self._ready.wait(timeout)
    
    def is_ready(self) -> bool:
        return self._ready.is_set()
    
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
