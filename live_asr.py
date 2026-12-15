"""One resident, loopback-only CrispASR process for recognition."""
from __future__ import annotations

import http.client
import hashlib
import io
import json
import os
import secrets
import socket
import subprocess
import threading
import time

import numpy as np
import soundfile as sf


class LocalRecognizer:
    HOST = "127.0.0.1"

    def __init__(self, command: list[str]):
        self.command = command
        self._key = secrets.token_hex(24)
        self._process = None
        self._lock = threading.Lock()
        self._inference = threading.Lock()
        self._last_preview = None
        self._closed = threading.Event()
        self._initialized = threading.Event()
        self._port = 0
        self.error = ""

    @property
    def starting(self):
        return not self._initialized.is_set()

    @property
    def ready(self):
        return (self._initialized.is_set() and not self._closed.is_set() and
                self._process is not None and self._process.poll() is None)

    def start(self):
        threading.Thread(target=self._start, daemon=True, name="ASR warmup").start()

    def _start(self):
        try:
            with socket.socket() as sock:
                sock.bind((self.HOST, 0))
                self._port = sock.getsockname()[1]
            args = self.command + ["--server", "--host", self.HOST, "--port", str(self._port)]
            with self._lock:
                if self._closed.is_set():
                    return
                self._process = subprocess.Popen(
                    args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    env={**os.environ, "CRISPASR_API_KEYS": self._key},
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self._wait_for_server()
            # Wav2Vec2's built-in server warmup can be a no-op. Exercise both
            # short and full-word GPU graphs before passing any mic input.
            for samples in (3200, 16000):
                if self._closed.is_set():
                    return
                self._decode(np.zeros(samples, dtype=np.float32), timeout=12)
        except Exception as exc:
            self.fail(exc)
        finally:
            self._initialized.set()

    def _wait_for_server(self):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and not self._closed.is_set():
            if self._process.poll() is not None:
                raise RuntimeError(f"CrispASR server exited ({self._process.returncode})")
            conn = http.client.HTTPConnection(self.HOST, self._port, timeout=.2)
            try:
                conn.request("GET", "/health")
                response = conn.getresponse()
                if response.status == 200 and json.loads(response.read()).get("status") == "ok":
                    return
            except (OSError, http.client.HTTPException):
                pass  # The model may still be loading.
            finally:
                conn.close()
            self._closed.wait(.05)
        raise TimeoutError("CrispASR server was not ready")

    def _decode(self, audio, timeout):
        # HTTPConnection goes directly to loopback, ignoring system proxies.
        wav = io.BytesIO()
        sf.write(wav, audio, 16000, format="WAV", subtype="PCM_16")
        boundary = secrets.token_hex(12)
        body = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
                'filename="word.wav"\r\nContent-Type: audio/wav\r\n\r\n').encode()
        body += wav.getvalue() + f"\r\n--{boundary}--\r\n".encode()
        conn = http.client.HTTPConnection(self.HOST, self._port, timeout=timeout)
        try:
            conn.request("POST", "/v1/audio/transcriptions", body, {
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Authorization": f"Bearer {self._key}",
            })
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"CrispASR returned HTTP {response.status}")
            text = json.loads(response.read())["text"]
            if not isinstance(text, str):
                raise ValueError("Invalid transcription response")
            return text.strip()
        finally:
            conn.close()

    def transcribe(self, audio, *, preview=False, stop=None):
        if not preview:
            self._initialized.wait(8)
        if not self.ready:
            return None
        # CrispASR serializes requests. Don't queue a preview behind a final.
        if not self._inference.acquire(blocking=not preview):
            return None
        try:
            if not self.ready or (stop is not None and stop.is_set()):
                return None
            # On release the last preview can already contain the entire
            # trimmed utterance. Never reuse a partial if any samples differ.
            digest = hashlib.sha256(audio).digest()
            cached, self._last_preview = self._last_preview, None
            if not preview and cached is not None and cached[0] == digest:
                return cached[1]
            text = self._decode(audio, timeout=3 if preview else 10)
            if preview:
                self._last_preview = (digest, text)
            return text
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, RuntimeError) as exc:
            self.fail(exc)
            return None
        finally:
            self._inference.release()

    def fail(self, exc):
        if not self._closed.is_set():
            self.error = str(exc)
            self.close()

    def close(self):
        self._closed.set()
        self._initialized.set()
        with self._lock:
            proc = self._process
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
