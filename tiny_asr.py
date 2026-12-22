"""Resident TinyASR worker-process client.

The GPL TinyASR implementation lives in ``tinyasr-worker.exe`` rather than in
the Python process.  The worker accepts a small binary stdin protocol so the
GUI can keep the same low-latency resident-engine interface as CrispASR.
"""
from __future__ import annotations

import os
import queue
import subprocess
import threading

import numpy as np


class TinyRecognizer:
    """One resident TinyASR process for a single Persian recognition session."""

    def __init__(self, command: list[str]):
        self.command = command
        self._process = None
        self._closed = threading.Event()
        self._initialized = threading.Event()
        self._responses: queue.Queue[str] = queue.Queue()
        self._io_lock = threading.Lock()
        self._inference = threading.Lock()
        self._sent_audio = np.zeros(0, dtype=np.float32)
        self._last_preview = None
        self.error = ""

    @property
    def starting(self):
        return not self._initialized.is_set()

    @property
    def ready(self):
        return (self._initialized.is_set() and not self._closed.is_set() and
                self._process is not None and self._process.poll() is None)

    def start(self):
        threading.Thread(target=self._start, daemon=True, name="TinyASR warmup").start()

    def _start(self):
        try:
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            with self._io_lock:
                if self._closed.is_set():
                    return
                self._process = subprocess.Popen(
                    self.command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    creationflags=flags,
                )
            threading.Thread(target=self._read_responses, daemon=True,
                             name="TinyASR responses").start()
            ready = self._responses.get(timeout=20)
            if not ready.startswith("READY "):
                raise RuntimeError(f"TinyASR worker handshake failed: {ready}")
        except (OSError, queue.Empty, RuntimeError) as exc:
            self.fail(exc)
        finally:
            self._initialized.set()

    def _read_responses(self):
        process = self._process
        stream = process.stdout if process is not None else None
        try:
            while not self._closed.is_set() and stream is not None:
                raw = stream.readline()
                if not raw:
                    break
                self._responses.put(raw.decode("utf-8", errors="replace").strip())
        except (OSError, ValueError):
            pass
        if not self._closed.is_set() and not self._initialized.is_set():
            self.fail(RuntimeError("TinyASR worker exited during startup."))

    def _request(self, command: bytes, audio: np.ndarray | None = None,
                 timeout: float = 15) -> str:
        process = self._process
        if process is None or process.stdin is None:
            raise RuntimeError("TinyASR worker is not running.")
        with self._io_lock:
            if self._closed.is_set() or process.poll() is not None:
                raise RuntimeError(self.error or "TinyASR worker stopped.")
            if audio is None:
                process.stdin.write(command + b"\n")
            else:
                samples = np.ascontiguousarray(audio, dtype=np.dtype("<f4"))
                process.stdin.write(command + f" {len(samples)}\n".encode("ascii"))
                process.stdin.write(samples.tobytes())
            process.stdin.flush()
            try:
                return self._responses.get(timeout=timeout)
            except queue.Empty as exc:
                raise TimeoutError("TinyASR worker did not respond in time.") from exc

    @staticmethod
    def _normal_audio(audio) -> np.ndarray:
        samples = np.ascontiguousarray(np.asarray(audio, dtype=np.float32))
        if samples.ndim != 1:
            samples = samples.reshape(-1)
        if not np.isfinite(samples).all():
            samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
        return np.clip(samples, -1.0, 1.0)

    def _push_audio(self, audio: np.ndarray) -> str:
        if len(audio) >= len(self._sent_audio) and np.array_equal(
                audio[:len(self._sent_audio)], self._sent_audio):
            delta = audio[len(self._sent_audio):]
        else:
            response = self._request(b"RESET")
            if response != "OK":
                raise RuntimeError(f"TinyASR reset failed: {response}")
            self._sent_audio = np.zeros(0, dtype=np.float32)
            delta = audio
        if len(delta):
            response = self._request(b"PUSH", delta, timeout=15)
            self._sent_audio = audio.copy()
            return response
        return self._last_preview[1] if self._last_preview is not None else ""

    def transcribe(self, audio, *, preview=False, stop=None):
        if not preview:
            self._initialized.wait(8)
        if not self.ready:
            return None
        if stop is not None and stop.is_set():
            return None
        if not self._inference.acquire(blocking=not preview):
            return None
        try:
            if not self.ready or (stop is not None and stop.is_set()):
                return None
            samples = self._normal_audio(audio)
            if preview:
                text = self._push_audio(samples)
                self._last_preview = (len(samples), text)
                return text

            # A non-live/on-demand recording has not gone through PUSH, so
            # use TinyASR's optimized finished-recording path directly. Live
            # mode keeps its resident Session state and uses FINISH below.
            if not self._sent_audio.size and self._last_preview is None:
                text = self._request(b"TRANSCRIBE", samples, timeout=20)
                self._sent_audio = np.zeros(0, dtype=np.float32)
                return text.strip()

            # Keep the incremental stream when the final recording extends a
            # preview; otherwise reset and send the complete recording.
            self._push_audio(samples)
            text = self._request(b"FINISH", timeout=20)
            self._sent_audio = np.zeros(0, dtype=np.float32)
            self._last_preview = None
            return text.strip()
        except (OSError, RuntimeError, TimeoutError, ValueError, queue.Empty) as exc:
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
        with self._io_lock:
            process, self._process = self._process, None
            if process is None:
                return
            try:
                if process.stdin is not None and process.poll() is None:
                    process.stdin.write(b"QUIT\n")
                    process.stdin.flush()
            except (OSError, ValueError):
                pass
            for stream in (process.stdin, process.stdout):
                try:
                    if stream is not None:
                        stream.close()
                except (OSError, ValueError):
                    pass
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
