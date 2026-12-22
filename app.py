"""Vazhe (واژه) - say a hard Persian word, hear its synonym.

    python app.py
"""
from __future__ import annotations

import math
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import soundfile as sf
from PySide6.QtCore import QObject, QPointF, QRectF, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (QColor, QDesktopServices, QFont, QFontDatabase, QIcon, QPainter,
                           QPen, QPixmap, QTextOption)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QComboBox,
                               QFileDialog, QFrame, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMainWindow, QPlainTextEdit, QPushButton,
                               QScrollArea, QSizePolicy, QSlider, QSpinBox, QSplitter, QStackedWidget, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

import core
from core import (APP_DIR, MODELS_DIR, Config, MatchResult, Player, Recorder, SttEngine, TtsEngine,
                  WordStore)

# ------------------------------------------------------------------ theme
BG, PANEL, CARD, BORDER = "#151517", "#1c1c1f", "#202023", "#343438"
TEXT, MUTED = "#f4f2f4", "#aba8b0"
ACCENT, REC, GOOD, WARN, BUSY = "#ffa6cd", "#ff8194", "#84d7ac", "#ecc38b", "#bbaaff"

QSS = """
* { font-size: 14px; color: @TEXT; }
QMainWindow, QWidget#root, QWidget#settingsBody, QWidget#listenBody { background: @BG; }
QWidget#sidebar { background: @PANEL; border-right: 1px solid @BORDER; }
QLabel#logoFa { font-size: 23px; font-weight: 600; color: @ACCENT; }
QLabel#logoEn { font-size: 22px; font-weight: 700; }
QLabel#h1 { font-size: 26px; font-weight: 600; }
QLabel#h2 { font-size: 16px; font-weight: 600; }
QLabel#muted { color: @MUTED; font-size: 13px; }
QLabel#hint { color: #c1bdc4; font-size: 15px; }
QLabel#key { background: #28282d; border: 1px solid #48474e; border-bottom-width: 2px;
             border-radius: 5px; font-weight: 600; font-size: 12px; padding: 2px 7px; }
QLabel#status { font-size: 20px; font-weight: 600; }
QLabel#word { font-size: 32px; font-weight: 600; color: @ACCENT; }
QLabel#meaning { font-size: 20px; }
QLabel#heard { font-size: 17px; }
QLabel#badge { color: @ACCENT; font-weight: 600; font-size: 13px; }
QLabel#connectionStatus { font-size: 13px; font-weight: 600; }
QFrame#card { background: @CARD; border: 1px solid @BORDER; border-radius: 12px; }
QFrame#rule { background: @BORDER; border: none; }
QFrame#notification { background: #242428; border: 1px solid #39393f; border-radius: 9px; }
QFrame#notification[kind="error"] { background: #2c2025; border-color: #53323b; }
QFrame#notification[kind="setup"] { background: #292521; border-color: #453a2e; }
QLabel#message { font-size: 13px; }
QPushButton { background: #2b2b30; border: 1px solid #414147; border-radius: 7px; padding: 7px 12px; min-height: 20px; }
QPushButton:hover { background: #35353b; border-color: #56565e; }
QPushButton:pressed { background: #212125; }
QPushButton:disabled { color: #8c8994; background: #242428; border-color: #303034; }
QPushButton#nav { text-align: left; padding: 10px 13px; border: 1px solid transparent; border-radius: 8px;
                  color: #c5c2ca; background: transparent; font-weight: 500; }
QPushButton#nav:hover { background: #27272b; color: @TEXT; }
QPushButton#nav:checked { background: #392b33; color: @ACCENT; font-weight: 600; }
QPushButton#flat { background: transparent; border: 1px solid transparent; font-size: 13px; padding: 3px 6px; color: @MUTED; }
QPushButton#flat:hover { color: @TEXT; background: #343438; }
QPushButton#primary { background: @ACCENT; color: #21151c; border: 1px solid transparent; font-weight: 600; }
QPushButton#primary:hover { background: #ffc0dc; }
QPushButton#danger:hover { border-color: @REC; color: @REC; }
QLineEdit, QPlainTextEdit, QComboBox, QSpinBox {
    background: #18181b; border: 1px solid #3a3a40; border-radius: 7px; padding: 7px 10px; min-height: 20px;
    selection-background-color: #653e52; selection-color: @TEXT; placeholder-text-color: #949199; }
QPlainTextEdit { font-size: 17px; }
QComboBox, QSpinBox { padding-right: 28px; }
QComboBox::drop-down { border: none; width: 28px; }
QComboBox::down-arrow, QSpinBox::down-arrow { image: url("@ASSETS/down.svg"); width: 14px; height: 12px; }
QSpinBox::up-arrow { image: url("@ASSETS/up.svg"); width: 14px; height: 12px; }
QSpinBox::up-button, QSpinBox::down-button { width: 28px; border: none; }
QComboBox QAbstractItemView { color: @TEXT; background: @CARD; border: 1px solid #414147; selection-background-color: #493444; selection-color: @TEXT; outline: none; }
QListWidget, QTableWidget { background: transparent; border: none; outline: none; selection-background-color: #412f39; selection-color: @TEXT; }
QListWidget::item { border-top: 1px solid #2c2c30; }
QListWidget::item:hover { background: #242427; }
QListWidget::item:selected { background: #34272f; }
QHeaderView, QHeaderView::section { background: #28282d; color: @MUTED; border: none; padding: 7px 14px; font-size: 13px; font-weight: 600; }
QHeaderView { padding: 0; }
QTableWidget { font-size: 17px; }
QTableWidget::item { padding: 0 14px; border-bottom: 1px solid #2e2e32; }
QTableWidget::item:hover { background: #28282c; }
QCheckBox { spacing: 9px; }
QCheckBox::indicator { width: 16px; height: 16px; border-radius: 4px; border: 1px solid #64626c; background: #17171b; }
QCheckBox::indicator:checked { background: @ACCENT; border-color: @ACCENT; image: url("@ASSETS/check.svg"); }
QPushButton:focus, QPushButton#nav:focus, QPushButton#flat:focus, QLineEdit:focus, QPlainTextEdit:focus,
QComboBox:focus, QSpinBox:focus, QCheckBox:focus::indicator { border-color: #bd7fa1; }
QSlider::groove:horizontal { height: 5px; background: @BORDER; border-radius: 2px; }
QSlider::handle:horizontal { background: @ACCENT; width: 16px; margin: -6px 0; border: 2px solid @BG; border-radius: 8px; }
QSlider::sub-page:horizontal { background: @ACCENT; border-radius: 2px; }
QScrollArea { border: none; background: @BG; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 4px 1px; }
QScrollBar::handle:vertical { background: #44414a; border-radius: 5px; min-height: 34px; }
QScrollBar::handle:vertical:hover { background: #68616e; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QSplitter::handle { background: transparent; }
QSplitter::handle:hover { background: @BORDER; margin: 7px 0; }
QToolTip { background: #28252c; color: @TEXT; border: 1px solid #4a414c; padding: 6px 8px; }
"""
for _k, _v in dict(TEXT=TEXT, MUTED=MUTED, BG=BG, PANEL=PANEL, CARD=CARD, BORDER=BORDER,
                   ACCENT=ACCENT, REC=REC, ASSETS=core.ASSETS_DIR.as_posix()).items():
    QSS = QSS.replace("@" + _k, _v)


def load_app_font(app: QApplication) -> str:
    """Load an available Arabic-capable font, without requiring a font download."""
    fonts_dir = core.ASSETS_DIR / "fonts"
    for path in fonts_dir.glob("*.ttf"):
        QFontDatabase.addApplicationFont(str(path))

    # Qt's offscreen platform may not enumerate the system font directory.
    if sys.platform == "win32" and "Segoe UI" not in QFontDatabase.families():
        for name in ("segoeui.ttf", "seguisb.ttf", "segoeuib.ttf", "tahoma.ttf"):
            path = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / name
            if path.is_file():
                QFontDatabase.addApplicationFont(str(path))

    available = {family.casefold(): family for family in QFontDatabase.families()}
    for name in ("Vazirmatn", "Segoe UI", "Noto Sans Arabic", "Tahoma", "Dubai", "Arial"):
        family = available.get(name.casefold())
        if family:
            app.setFont(QFont(family, 10))
            return family
    return app.font().family()

STATE_TEXT = {
    "idle": "Ready", "loading": "Loading speech model...", "listening": "Listening...",
    "transcribing": "Recognizing...", "synth": "Generating voice...", "speaking": "Speaking...",
}
HOTKEYS = ["f6", "f7", "f8", "f9", "f10", "f11", "f12", "pause", "scroll_lock", "insert",
           "ctrl_r", "alt_r", "caps_lock", "num_lock", "page_up", "page_down"]
KIND_TEXT = {"exact": "Exact match", "variant": "Spelling variant", "sound-alike": "Sound-alike match",
             "fuzzy": "Closest match", "none": "No match"}


def rtl(widget: QWidget) -> QWidget:
    widget.setLayoutDirection(Qt.RightToLeft)
    return widget


def card() -> QFrame:
    f = QFrame()
    f.setObjectName("card")
    return f


def label(text, style="muted", alignment=Qt.AlignLeft | Qt.AlignVCenter):
    w = QLabel(text, alignment=alignment)
    w.setObjectName(style)
    w.setTextFormat(Qt.PlainText)
    return w


# A shared 24-unit grid keeps the small line icons crisp at fractional display scales.
_PATHS = {
    "Listen": "M2 10v4m5-9v14m5-17v20m5-15v10m5-7v4",
    "Words": "M12 6Q8 3 2 4v15q6-1 10 2 4-3 10-2V4q-6-1-10 2v15",
    "Settings": "M3 6h4m4 0h10M3 12h10m4 0h4M3 18h4m4 0h10M7 6a2 2 0 1 0 4 0 2 2 0 1 0-4 0M13 12a2 2 0 1 0 4 0 2 2 0 1 0-4 0M7 18a2 2 0 1 0 4 0 2 2 0 1 0-4 0",
    "mic": "M8 6a4 4 0 0 1 8 0v5a4 4 0 0 1-8 0ZM4.5 11a7.5 7.5 0 0 0 15 0M12 18.5V22m-3 0h6",
    "history": "M3 4v5h5M3 9a9 9 0 1 1 .6 7M12 7v5l3 2",
    "play": "M4 9h4l5-5v16l-5-5H4ZM16 9a5 5 0 0 1 0 6m3-9a9 9 0 0 1 0 12",
    "close": "M6 6l12 12M6 18 18 6",
    "info": "M3 12a9 9 0 1 0 18 0 9 9 0 1 0-18 0M12 7v6m0 3v.2",
    "search": "M3 10a7 7 0 1 0 14 0 7 7 0 1 0-14 0m12 5 6 6",
}


def icon(name, color=MUTED, active=None):
    result = QIcon()
    for state, ink in ((QIcon.Off, color), (QIcon.On, active)):
        if not ink:
            continue
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
               f'stroke="{ink}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
               f'<path d="{_PATHS[name]}"/></svg>')
        image = QPixmap(96, 96)
        image.fill(Qt.transparent)
        painter = QPainter(image)
        QSvgRenderer(svg.encode()).render(painter)
        painter.end()
        result.addPixmap(image, QIcon.Normal, state)
    return result


# ------------------------------------------------------------------ pipeline
class Pipeline(QObject):
    state = Signal(str)
    level = Signal(float)
    heard = Signal(str)
    result = Signal(object)
    info = Signal(str)
    error = Signal(str)
    progress = Signal(str)
    partial = Signal(object, str)
    recognized = Signal(int)
    engine_status = Signal(str)

    def __init__(self, cfg: Config, store: WordStore):
        super().__init__()
        self.cfg, self.store = cfg, store
        self.stt, self.tts = SttEngine(cfg), TtsEngine(cfg)
        self.rec, self.player = Recorder(), Player()
        self.current = "idle"
        self._closed = False
        self._turn = 0
        self._preview_stop = threading.Event()
        self.partial.connect(self._show_preview)
        self._warmup = QTimer(self)
        self._warmup.setInterval(200)
        self._warmup.timeout.connect(self._check_engine)
        self.recognized.connect(self._check_engine)
        self._cancel_pregen = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.stop_and_process)

    def _set(self, s: str):
        self.current = s
        self.state.emit(s)

    # -- control --------------------------------------------------------
    def trigger(self):
        if self.current == "listening":
            self.stop_and_process()
        elif self.current in ("idle", "speaking"):
            self.start_listening()

    def start_listening(self):
        if self._closed or self.current not in ("idle", "speaking"):
            return
        self._turn += 1
        if self.current == "speaking":
            self.player.stop()
        try:
            self.rec.start(self.cfg.input_device, on_level=self.level.emit)
        except Exception as e:
            self._set("idle")
            self.error.emit(f"Microphone error: {e}")
            return
        self._preview_stop = threading.Event()
        self._set("listening")
        self._timer.start(int(self.cfg.max_record_seconds * 1000))
        if self.cfg.stt_mode == "live" and self.stt.local is not None:
            threading.Thread(target=self._preview, args=(self._preview_stop, self.stt.local),
                             name="Live captions", daemon=True).start()

    def _preview(self, stop, server):
        # One request at a time. If decoding is slow, sample the newest audio
        # instead of building up a queue of outdated partials.
        next_decode = time.monotonic() + .18
        previous = None
        while not stop.wait(max(.005, next_decode - time.monotonic())):
            next_decode = time.monotonic() + .05
            if not server.ready:
                continue
            # TinyASR is genuinely incremental: feed the growing turn so it
            # can retain committed words. CrispASR keeps the old two-second
            # preview window because each request is independently decoded.
            window = self.rec.snapshot() if isinstance(server, core.TinyRecognizer) else self.rec.snapshot(seconds=2)
            audio = core.trim_silence(window)
            if len(audio) < 2880 or stop.is_set():
                continue
            if previous is not None and np.array_equal(previous, audio):
                continue
            # During a pause, let release take priority over another decode
            # of the same speech plus a few more milliseconds of silence.
            if previous is not None and len(audio) > len(previous) and np.array_equal(audio[:len(previous)], previous):
                tail = audio[len(previous):]
                if len(tail) < 3200 and not core.trim_silence(tail).size:
                    continue
            previous = audio
            # Leave some GPU time for an immediate final pass on key release.
            next_decode = time.monotonic() + .16
            text = server.transcribe(audio, preview=True, stop=stop)
            if text and not stop.is_set():
                self.partial.emit(stop, text)

    def _show_preview(self, stop, text):
        if stop is self._preview_stop and not stop.is_set() and self.current == "listening":
            self.heard.emit(text)

    def stop_and_process(self):
        if self.current != "listening":
            return
        released = time.perf_counter()
        self._preview_stop.set()
        self._timer.stop()
        self.level.emit(0.0)
        self._set("transcribing")
        threading.Thread(target=self._work, args=(self._turn, released), daemon=True).start()

    def config_changed(self):
        self._preview_stop.set()
        self.preload()

    def preload(self):
        if self._closed:
            return
        try:
            self.stt.load()
        except ValueError as exc:
            self.error.emit(f"Invalid recognition arguments: {exc}")
        self._check_engine()

    def _check_engine(self):
        if self._closed:
            return
        server = self.stt.local
        if server is not None and server.starting:
            if not self._warmup.isActive():
                self._warmup.start()
                self.engine_status.emit("Warming up…")
            return
        self._warmup.stop()
        if server is None:
            self.engine_status.emit("On demand" if self.cfg.stt_mode == "on-demand" else "")
        elif server.error and not server.ready and self.cfg.stt_engine == "tinyasr" and self.stt._crisp_status()[0]:
            self._warmup.stop()
            self.engine_status.emit("CrispASR fallback")
        elif server.error and not server.ready:
            self._warmup.stop()
            self.engine_status.emit("Recognition engine error")
        elif self.cfg.stt_engine == "tinyasr" and not self.stt._tiny_status()[0]:
            self.engine_status.emit("CrispASR fallback")
        elif server.ready:
            self.engine_status.emit("Live ready" if self.cfg.stt_mode == "live" else "Preloaded")
        else:
            self.engine_status.emit("On demand")

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._turn += 1
        self._cancel_pregen = True
        self._preview_stop.set()
        self._timer.stop()
        self._warmup.stop()
        self.stt.close()
        if self.current == "listening":
            self.rec.stop()
        self.player.stop()

    # -- worker ---------------------------------------------------------
    def _work(self, turn, released):
        try:
            audio = core.trim_silence(self.rec.stop())
            if turn != self._turn:
                return
            if len(audio) < 4000:
                self.heard.emit("")
                self.info.emit("I didn't catch anything - try again.")
                return
            server = self.stt.local
            if server is not None and server.starting:
                self._set("loading")
            text = self.stt.transcribe(audio)
            if turn != self._turn:
                return
            self.heard.emit(text)
            res = self.store.lookup(text, self.cfg.fuzzy, self.cfg.fuzzy_threshold, self.cfg.lookup_mode)
            self.recognized.emit(round((time.perf_counter() - released) * 1000))
            self.result.emit(res)
            if res.kind == "none":
                self.info.emit("That word isn't in your list.")
                return
            self._speak(res, turn)
        except Exception as e:
            if turn == self._turn:
                self.error.emit(str(e))
        finally:
            if turn == self._turn:
                self._set("idle")

    def _speak(self, res: MatchResult, turn):
        parts = res.speech(self.cfg.speak_word_first)
        for part in parts:
            if turn != self._turn:
                return
            self._set("speaking" if self.tts.is_cached(part) else "synth")
            wav = self.tts.synth(part)
            if turn != self._turn:
                return
            self._set("speaking")
            self.player.play(wav, self.cfg.output_device)

    def replay(self, res: MatchResult):
        if self._closed or self.current != "idle" or not res.meanings:
            return
        self._turn += 1
        turn = self._turn
        self._set("speaking")

        def go():
            try:
                self._speak(res, turn)
            except Exception as e:
                self.error.emit(str(e))
            finally:
                if turn == self._turn:
                    self._set("idle")
        threading.Thread(target=go, daemon=True).start()

    def pregenerate(self):
        if self.current != "idle":
            return
        if self.tts.covers_dictionary(self.store):
            self.progress.emit("Speech cache ready.")
            return
        ok, why = self.tts.status()
        if not ok:
            self.error.emit(why)
            return
        self._cancel_pregen = False
        items = [m for m in self.store.speech_items(self.cfg) if not self.tts.is_cached(m)]

        def go():
            try:
                for i, m in enumerate(items, 1):
                    if self._cancel_pregen:
                        break
                    self.progress.emit(f"Caching speech {i}/{len(items)}")
                    self.tts.synth(m)
                self.progress.emit("Speech cache ready." if not self._cancel_pregen else "Stopped.")
            except Exception as e:
                self.error.emit(str(e))
        threading.Thread(target=go, daemon=True).start()


class Hotkeys(QObject):
    pressed, released, failed = Signal(), Signal(), Signal(str)

    def __init__(self):
        super().__init__()
        self._listener = None
        self._down = False

    def configure(self, name: str):
        self.stop()
        try:
            from pynput import keyboard
        except Exception as e:
            self.failed.emit(f"Global shortcut unavailable (pynput): {e}")
            return
        target = getattr(keyboard.Key, name, None)
        if target is None and len(name) == 1:
            target = keyboard.KeyCode.from_char(name)
        if target is None:
            self.failed.emit(f"Unknown key '{name}'")
            return

        def on_press(k):
            if k == target and not self._down:
                self._down = True
                self.pressed.emit()

        def on_release(k):
            if k == target:
                self._down = False
                self.released.emit()

        try:
            self._listener = keyboard.Listener(on_press=on_press, on_release=on_release)
            self._listener.daemon = True
            self._listener.start()
        except Exception as e:
            self.failed.emit(f"Global shortcut failed: {e}")

    def stop(self):
        if self._listener:
            self._listener.stop()
            self._listener = None


# ------------------------------------------------------------------ widgets
class MicButton(QWidget):
    clicked = Signal()

    def __init__(self):
        super().__init__()
        self.setFixedSize(158, 158)
        self._mic = icon("mic", "#271a21")
        self.setCursor(Qt.PointingHandCursor)
        self._state, self._lvl, self._target, self._angle, self._phase = "idle", 0.0, 0.0, 0.0, 0.0
        t = QTimer(self)
        t.timeout.connect(self._tick)
        t.start(33)

    def set_state(self, s: str):
        self._state = s
        self.update()

    def set_level(self, v: float):
        self._target = max(self._target, v)

    def _tick(self):
        if self._state == "idle" and self._lvl < 0.001 and self._target < 0.001:
            return
        self._lvl += (self._target - self._lvl) * 0.35
        self._target *= 0.8
        self._angle = (self._angle - 9) % 360
        self._phase = (self._phase + 0.025) % 1.0
        self.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.clicked.emit()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter):
            if not e.isAutoRepeat():
                self.clicked.emit()
        else:
            super().keyPressEvent(e)

    def enterEvent(self, event):
        self.update()

    def leaveEvent(self, event):
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        c, r = QPointF(self.width() / 2, self.height() / 2), self.width() * .375
        busy = self._state in ("loading", "transcribing", "synth")
        col = QColor({"idle": ACCENT, "listening": REC, "speaking": GOOD}.get(self._state, BUSY))
        ring = QColor(col)
        ring.setAlpha(230 if self.hasFocus() else 100 if self.underMouse() else 54)
        p.setPen(QPen(ring, 1.5 if self.hasFocus() else 1))
        ring.setAlpha(15)
        p.setBrush(ring)
        amount = self._phase if self._state == "speaking" else self._lvl
        rr = r + 8 + amount * 10
        p.drawEllipse(c, rr, rr)
        p.setPen(Qt.NoPen)
        p.setBrush(col.lighter(110) if self.underMouse() else col)
        p.drawEllipse(c, r, r)
        ink = QColor("#1a1014")
        p.translate(c)
        p.scale(r / 60, r / 60)
        if busy:
            pen = QPen(ink, 4)
            pen.setCapStyle(Qt.RoundCap)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            p.drawArc(QRectF(-21, -21, 42, 42), int(self._angle * 16), 245 * 16)
        elif self._state == "listening":
            p.setBrush(ink)
            p.drawRoundedRect(QRectF(-16, -16, 32, 32), 5, 5)
        else:
            self._mic.paint(p, -26, -26, 52, 52)


class LevelBars(QWidget):
    """Mirror the input envelope on both sides of the record button."""
    def __init__(self, n=44):
        super().__init__()
        self.mic = MicButton()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.mic, 0, Qt.AlignCenter)
        self.vals = deque([0.0] * n, maxlen=n)
        self.color = QColor(ACCENT)
        t = QTimer(self)
        t.timeout.connect(self._decay)
        t.start(40)

    def push(self, v: float):
        self.vals.append(v)

    def _decay(self):
        if not any(self.vals):
            return
        self.vals.append(self.vals[-1] * 0.6 if self.vals[-1] > 0.001 else 0.0)
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        x, y = self.width() / 2, self.height() / 2
        start = self.mic.width() / 2 + 14
        n = min(len(self.vals), int((x - start - 8) / 7))
        for i in range(n):
            v = self.vals[-1-i]
            falloff = 1 - i / n
            base = 1 + 13 * falloff * (1 + math.cos(i * .54)) * (.6 + .4 * math.cos(i * 1.75))
            height = max(base, min(y - 3, v * y))
            col = QColor(self.color)
            col.setAlphaF(min(1, .13 + .38 * falloff + v))
            p.setPen(QPen(col, 2.8, Qt.SolidLine, Qt.RoundCap))
            for side in (-1, 1):
                xx = x + side * (start + i * 7)
                p.drawLine(QPointF(xx, y - height), QPointF(xx, y + height))


def hline() -> QFrame:
    f = QFrame()
    f.setObjectName("rule")
    f.setFixedHeight(1)
    return f


# ------------------------------------------------------------------ pages
class HomePage(QWidget):
    def __init__(self, pipe: Pipeline, cfg: Config):
        super().__init__()
        self.pipe, self.cfg = pipe, cfg
        self.last: MatchResult | None = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        body.setObjectName("listenBody")
        lay = QVBoxLayout(body)
        lay.setContentsMargins(34, 25, 34, 20)
        lay.setSpacing(14)
        scroll.setWidget(body)
        outer.addWidget(scroll)
        heading = QHBoxLayout()
        heading.addWidget(label("Listen", "h1"))
        heading.addStretch()
        self.device = QPushButton(icon("mic"), "")
        self.device.setObjectName("flat")
        self.device.setToolTip("Microphone settings")
        heading.addWidget(self.device)
        lay.addLayout(heading)

        studio = QVBoxLayout()
        studio.setSpacing(8)
        studio.addStretch(2)
        self.bars = LevelBars()
        self.mic = self.bars.mic
        self.mic.setAccessibleName("Start or stop voice recording")
        self.mic.setToolTip("Click to start or stop recording")
        self.mic.setFocusPolicy(Qt.StrongFocus)
        studio.addWidget(self.bars)
        self.status = label("", "status", Qt.AlignCenter)
        studio.addWidget(self.status)
        shortcut = QHBoxLayout()
        self.action = label("")
        self.keycap = label("", "key")
        self.hint = label("")
        shortcut.addStretch()
        for w in (self.action, self.keycap, self.hint):
            shortcut.addWidget(w, 0, Qt.AlignVCenter)
        shortcut.addStretch()
        studio.addLayout(shortcut)
        studio.addStretch(3)
        lay.addLayout(studio, 3)

        # heard
        hc = card()
        hl = QVBoxLayout(hc)
        hl.setContentsMargins(20, 13, 20, 13)
        hl.setSpacing(0)
        transcript = QHBoxLayout()
        self.heard_label = label("I heard")
        transcript.addWidget(self.heard_label)
        self.timing = label("")
        self.timing.setToolTip("From stopping recording to the dictionary match, before voice playback")
        transcript.addWidget(self.timing)
        self.heard = rtl(label("—", "heard", Qt.AlignRight | Qt.AlignAbsolute | Qt.AlignVCenter))
        self.heard.setWordWrap(True)
        transcript.addWidget(self.heard, 1)
        hl.addLayout(transcript)
        lay.addWidget(hc)

        # result
        self.rc = QWidget()
        rl = QVBoxLayout(self.rc)
        rl.setContentsMargins(0, 10, 0, 0)
        rl.setSpacing(6)
        rl.addWidget(hline())
        top = QHBoxLayout()
        self.badge = label("", "badge")
        self.replay = QPushButton(icon("play", TEXT), "Replay")
        self.replay.clicked.connect(lambda: self.last and self.pipe.replay(self.last))
        self.word = rtl(label("", "word", Qt.AlignRight | Qt.AlignAbsolute))
        self.meaning = rtl(label("", "meaning", Qt.AlignRight | Qt.AlignAbsolute))
        self.alts = label("", alignment=Qt.AlignRight)
        for field in (self.word, self.meaning, self.alts, self.heard):
            field.setWordWrap(True)
            field.setTextInteractionFlags(Qt.TextSelectableByMouse)
        top.addWidget(self.replay)
        top.addWidget(self.word, 1)
        rl.addLayout(top)
        bottom = QHBoxLayout()
        bottom.addWidget(self.badge)
        bottom.addWidget(self.meaning, 1)
        rl.addLayout(bottom)
        rl.addWidget(self.alts)
        hl.addWidget(self.rc)
        self.rc.hide()

        # history
        lay.addSpacing(4)
        lay.addWidget(label("Recent matches", "h2"))
        self.hist = rtl(QListWidget())
        self.hist.setMinimumHeight(56)
        self.hist.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        self.hist.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.hist.setCursor(Qt.PointingHandCursor)
        self.hist.setIconSize(QSize(18, 18))
        self.hist.setStyleSheet("QListWidget::item { padding: 8px 10px; font-size: 16px; } QListWidget { font-size: 16px; }")
        self.hist.setToolTip("Select a match to replay it")
        self.hist.itemClicked.connect(self._hist_click)
        self.hist_data: list[MatchResult] = []
        self.history_empty = QWidget()
        empty = QVBoxLayout(self.history_empty)
        empty.setContentsMargins(0, 0, 0, 0)
        empty.addWidget(hline())
        empty.addStretch()
        clock = QLabel(alignment=Qt.AlignCenter)
        clock.setPixmap(icon("history", "#83818b").pixmap(28, 28))
        empty.addWidget(clock)
        empty.addWidget(label("No matches yet", alignment=Qt.AlignCenter))
        empty.addStretch()
        lay.addWidget(self.history_empty, 2)
        lay.addWidget(self.hist, 2)
        self.hist.hide()

        self.mic.clicked.connect(pipe.trigger)
        pipe.level.connect(self._level)
        pipe.heard.connect(lambda s: self.heard.setText(s or "—"))
        pipe.recognized.connect(self._timing)
        pipe.result.connect(self.show_result)
        pipe.state.connect(self._state)
        self.update_hint()

    def update_hint(self):
        if self.pipe.current == "idle":
            self.status.setText({"forward": "Say a Persian word", "reverse": "Say a synonym"}.get(
                self.cfg.lookup_mode, "Say a word or its synonym"))
        self.keycap.setText(self.cfg.hotkey.replace("_", " ").upper())
        self.action.setText("Hold" if self.cfg.hotkey_mode == "hold" else "Press")
        self.hint.setText("or click the microphone")
        name = self.cfg.input_device or "Default microphone"
        self.device.setText(self.device.fontMetrics().elidedText(name, Qt.ElideMiddle, 265))
        self.device.setToolTip(f"Microphone settings: {name}")

    def _level(self, v):
        self.mic.set_level(v)
        self.bars.push(v)

    def _timing(self, elapsed):
        self.timing.setText(f"·  {elapsed} ms")

    def _state(self, s):
        self.mic.set_state(s)
        self.heard_label.setText("Live" if s == "listening" and self.cfg.stt_mode == "live" and self.pipe.stt.loaded else "I heard")
        if s != "idle":
            self.status.setText(STATE_TEXT.get(s, s))
        if s == "listening":
            self.rc.hide()
            self.timing.clear()
            self.heard.setText("—")
            self.hint.setText("or click the square to stop")
            self.action.setText("Release" if self.cfg.hotkey_mode == "hold" else "Press")
        elif s == "idle":
            self.update_hint()
        for w in (self.action, self.keycap, self.hint):
            w.setVisible(s in ("idle", "listening"))
        self.bars.color = QColor({"listening": REC, "speaking": GOOD}.get(s, ACCENT))
        self.bars.update()

    def show_result(self, res: MatchResult):
        if res.kind == "none":
            self.rc.hide()
            return
        self.show_result_no_hist(res)
        self.hist_data.insert(0, res)
        del self.hist_data[30:]
        answer = "، ".join(res.meanings) if res.reverse else next(iter(res.meanings), "")
        item = QListWidgetItem(icon("play"), f"  {res.word}     ←     {answer}")
        self.hist.insertItem(0, item)
        self.hist.scrollToTop()
        self.history_empty.hide()
        self.hist.show()
        while self.hist.count() > 30:
            self.hist.takeItem(self.hist.count() - 1)

    def _hist_click(self, item):
        res = self.hist_data[self.hist.row(item)]
        self.timing.clear()
        self.show_result_no_hist(res)
        self.pipe.replay(res)

    def show_result_no_hist(self, res):
        self.last = res
        badge = "Reverse" if res.reverse else KIND_TEXT[res.kind]
        self.badge.setText(badge + ("" if res.kind == "exact" else f"  ·  {int(res.score * 100)}%"))
        self.heard.setText(res.heard or res.word)
        self.word.setText("، ".join(res.meanings) if res.reverse else res.word)
        self.meaning.setText(res.word if res.reverse else "\n".join(res.meanings))
        self.alts.setText("Also close: " + "، ".join(res.alternatives))
        self.alts.setVisible(bool(res.alternatives))
        self.rc.show()


class WordsPage(QWidget):
    changed = Signal()

    def __init__(self, store: WordStore, flash):
        super().__init__()
        self.store, self.flash = store, flash
        lay = QVBoxLayout(self)
        lay.setContentsMargins(34, 26, 34, 20)
        lay.setSpacing(12)
        h = QLabel("Words")
        h.setObjectName("h1")
        sub = QLabel("Enter one word : meaning per line. Repeat a word to add another meaning.")
        sub.setObjectName("muted")
        sub.setWordWrap(True)
        lay.addWidget(h)
        lay.addWidget(sub)

        split = QSplitter(Qt.Vertical)
        split.setHandleWidth(16)
        top = card()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(16, 14, 16, 14)
        tl.setSpacing(9)
        import_title = QLabel("Add words")
        import_title.setObjectName("h2")
        tl.addWidget(import_title)
        self.paste = QPlainTextEdit()
        self.paste.setMinimumHeight(84)
        rtl(self.paste)
        self.paste.setPlaceholderText("ادیب : سخن‌دان و سخن‌شناس\nاَهلیّت : شایستگی، لیاقت\nبهایم : جمع بهیمه، چارپایان")
        opt = QTextOption()
        opt.setTextDirection(Qt.RightToLeft)
        opt.setAlignment(Qt.AlignRight)
        self.paste.document().setDefaultTextOption(opt)
        row = QHBoxLayout()
        b_add = QPushButton("Add to dictionary")
        b_add.setObjectName("primary")
        b_rep = QPushButton("Replace everything")
        b_rep.setObjectName("danger")
        b_load = QPushButton("Load .txt…")
        b_add.clicked.connect(lambda: self.do_import(False))
        b_rep.clicked.connect(lambda: self.do_import(True))
        b_load.clicked.connect(self.load_file)
        for b in (b_add, b_load):
            row.addWidget(b)
        row.addStretch()
        row.addWidget(b_rep)
        tl.addWidget(self.paste)
        tl.addLayout(row)

        bot = QFrame()
        bot.setObjectName("card")
        bl = QVBoxLayout(bot)
        bl.setContentsMargins(14, 12, 14, 14)
        bl.setSpacing(9)
        srow = QHBoxLayout()
        self.search = QLineEdit()
        self.search.addAction(icon("search"), QLineEdit.LeadingPosition)
        self.search.setPlaceholderText("Search words or meanings")
        self.search.setClearButtonEnabled(True)
        rtl(self.search)
        self.count = QLabel("")
        self.count.setObjectName("muted")
        b_del = QPushButton("Delete selected")
        b_del.setObjectName("danger")
        b_exp = QPushButton("Export .txt")
        b_del.clicked.connect(self.delete_selected)
        b_exp.clicked.connect(self.export)
        section_label = QLabel("Dictionary")
        section_label.setObjectName("h2")
        dictionary_header = QHBoxLayout()
        dictionary_header.addWidget(section_label)
        dictionary_header.addStretch()
        dictionary_header.addWidget(self.count)
        bl.addLayout(dictionary_header)
        srow.addWidget(self.search, 1)
        srow.addWidget(b_del)
        srow.addWidget(b_exp)
        self.table = rtl(QTableWidget(0, 2))
        self.table.setHorizontalHeaderLabels(["Word", "Meaning"])
        self.table.horizontalHeader().setDefaultAlignment(Qt.AlignRight | Qt.AlignAbsolute | Qt.AlignVCenter)
        self.table.setColumnWidth(0, 174)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setShowGrid(False)
        self.table.setCornerButtonEnabled(False)
        self.table.verticalHeader().setDefaultSectionSize(41)
        bl.addLayout(srow)
        bl.addWidget(self.table)
        split.addWidget(top)
        split.addWidget(bot)
        split.setSizes([220, 380])
        lay.addWidget(split, 1)
        self.search.textChanged.connect(self.refresh)
        self.refresh()

    def refresh(self):
        q = core.normalize(self.search.text())
        self.table.setRowCount(0)
        keys = []
        for key, e in self.store.entries.items():
            if q and q not in key and q not in core.normalize(" ".join(e["meanings"])):
                continue
            keys.append(key)
        self.table.setRowCount(len(keys))
        for r, key in enumerate(keys):
            e = self.store.entries[key]
            a = QTableWidgetItem(e["word"])
            a.setData(Qt.UserRole, key)
            a.setForeground(QColor(ACCENT))
            meaning = QTableWidgetItem("  |  ".join(e["meanings"]))
            for col, item in enumerate((a, meaning)):
                item.setTextAlignment(Qt.AlignRight | Qt.AlignAbsolute | Qt.AlignVCenter)
                item.setToolTip(item.text())
                self.table.setItem(r, col, item)
        total = len(self.store)
        self.count.setText(f"{len(keys)} of {total}" if q else f"{total} word" + ("s" if total != 1 else ""))

    def do_import(self, replace: bool):
        text = self.paste.toPlainText()
        if not text.strip():
            return
        added, skipped = self.store.import_text(text, replace)
        self.paste.clear()
        self.refresh()
        self.changed.emit()
        self.flash(f"Added {added} entries" + (f" - skipped {skipped} line(s) without ':'" if skipped else ""))

    def load_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open word list", "", "Text (*.txt);;All files (*)")
        if path:
            self.paste.setPlainText(Path(path).read_text(encoding="utf-8-sig", errors="replace"))

    def delete_selected(self):
        keys = {self.table.item(i.row(), 0).data(Qt.UserRole) for i in self.table.selectedIndexes()}
        for k in keys:
            self.store.entries.pop(k, None)
        if keys:
            self.store._idx = None
            self.store.save()
            self.refresh()

    def export(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export", "words.txt", "Text (*.txt)")
        if path:
            Path(path).write_text(self.store.export_text(), encoding="utf-8")


class SettingsPage(QWidget):
    changed = Signal()
    refresh = Signal()
    devices_ready = Signal(list, list)

    def __init__(self, cfg: Config, pipe: Pipeline, flash):
        super().__init__()
        self.cfg, self.pipe, self.flash = cfg, pipe, flash
        self._loading = True
        outer = QVBoxLayout(self)
        outer.setContentsMargins(34, 26, 28, 18)
        outer.setSpacing(12)
        h = QLabel("Settings")
        h.setObjectName("h1")
        outer.addWidget(h)
        self.scroll = sc = QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QFrame.NoFrame)
        sc.viewport().setAutoFillBackground(False)
        body = QWidget()
        body.setObjectName("settingsBody")
        self.col = QVBoxLayout(body)
        self.col.setContentsMargins(0, 4, 8, 8)
        self.col.setSpacing(14)
        sc.setWidget(body)
        outer.addWidget(sc, 1)
        self.dl_status = QLabel("")
        self.dl_status.setObjectName("muted")
        self.dl_status.setWordWrap(True)
        self.dl_status.hide()
        outer.addWidget(self.dl_status)

        # ---- speech recognition
        self.stt_model = QLineEdit()
        b1 = QPushButton("Browse...")
        b1.clicked.connect(lambda: self.pick_file(self.stt_model, "GGUF (*.gguf)"))
        self.stt_backend = QComboBox()
        self.stt_backend.addItems(["omniasr", "wav2vec2", "auto-detect"])
        self.stt_engine = QComboBox()
        self.stt_engine.addItem("TinyASR (Persian, ~40 MB)", "tinyasr")
        self.stt_engine.addItem("CrispASR / Wav2Vec2", "crispasr")
        self.stt_lang = QLineEdit()
        self.stt_args = QLineEdit()
        self.stt_args.setPlaceholderText("optional extra CrispASR flags")
        self.stt_mode = QComboBox()
        self.stt_mode.addItem("Live preview + fast final match", "live")
        self.stt_mode.addItem("Fast final match only", "warm")
        self.stt_mode.addItem("Load on demand", "on-demand")
        self.stt_quant = QComboBox()
        for quant, size in core.STT_QUANTS.items():
            self.stt_quant.addItem(f"{quant.upper()} (~{size / 1e6:.0f} MB)", quant)
        b_dl = QPushButton("Download model")
        b_dl.clicked.connect(self.dl_stt)
        self.section("Speech recognition", [
            ("Engine", self.stt_engine, "TinyASR is the bundled lightweight Persian recognizer. CrispASR remains available as a fallback."),
            ("Recognition", self.stt_mode, "Live and fast modes keep the model in memory. Only the final match plays audio."),
            ("Model", self.hbox(self.stt_model, b1), None),
            ("Backend", self.stt_backend, None),
            ("Language", self.stt_lang, "Use fa for Persian."), ("Extra args", self.stt_args, None),
            ("Persian model", self.hbox(self.stt_quant, b_dl), "officialmobai/Persian-meow · Q8 has the highest precision. Q5 and Q4 use less space.")])

        # ---- tts
        self.exe = QLineEdit()
        b2 = QPushButton("Browse...")
        b2.clicked.connect(lambda: self.pick_file(self.exe, "Executable (*)"))
        b2b = QPushButton("Releases")
        b2b.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(core.CRISPASR_RELEASES)))
        self.engine_build = QComboBox()
        self.engine_build.addItem("Vulkan GPU (Windows/Linux x64)", "vulkan")
        self.engine_build.addItem("CPU", "cpu")
        b2c = QPushButton("Download engine")
        b2c.clicked.connect(self.dl_exe)
        self.gpu_backend = QComboBox()
        self.gpu_backend.addItem("Auto", "auto")
        self.gpu_backend.addItem("Vulkan", "vulkan")
        self.gpu_backend.addItem("CPU (no GPU)", "cpu")
        self.gpu_device = QSpinBox()
        self.gpu_device.setRange(0, 31)
        self.t3 = QLineEdit()
        b3 = QPushButton("Browse...")
        b3.clicked.connect(lambda: self.pick_file(self.t3, "GGUF (*.gguf)"))
        self.s3 = QLineEdit()
        b4 = QPushButton("Browse...")
        b4.clicked.connect(lambda: self.pick_file(self.s3, "GGUF (*.gguf)"))
        self.extra = QLineEdit()
        self.extra.setPlaceholderText("optional extra CrispASR flags")
        self.strip = QCheckBox("Strip diacritics before speaking (recommended)")
        self.wordfirst = QCheckBox("Say the word before its synonym")
        b_dl2 = QPushButton("Download / repair voice models")
        b_dl2.clicked.connect(self.dl_tts)
        b_pre = QPushButton("Pre-generate all speech")
        b_pre.clicked.connect(pipe.pregenerate)
        b_clr = QPushButton("Clear speech cache")
        b_clr.clicked.connect(lambda: flash(f"Removed {pipe.tts.clear_cache()} cached clips"))
        self.section("CrispASR engine", [
            ("Executable", self.hbox(self.exe, b2, b2b), None),
            ("Engine build", self.hbox(self.engine_build, b2c), "Vulkan needs a compatible graphics driver. Models are separate."),
            ("Compute", self.gpu_backend, None),
            ("GPU device", self.gpu_device, "Run crispasr --diagnostics to find your GPU number.")])
        self.section("Speech synthesis", [
            ("T3 model", self.hbox(self.t3, b3), "Persian T3 F16 converts text to speech tokens (1.14 GB)."),
            ("S3Gen model", self.hbox(self.s3, b4), "S3Gen Q8 turns tokens into audio (365 MB). Both models are needed only for new speech."),
            ("Extra args", self.extra, None), ("", self.strip, None), ("", self.wordfirst, None),
            ("", b_dl2, None), ("Speech cache", self.hbox(b_pre, b_clr), None)])

        # ---- audio
        self.in_dev = QComboBox()
        self.in_dev.addItem("System default", "")
        self.out_dev = QComboBox()
        self.out_dev.addItem("System default", "")
        self.devices_ready.connect(self._set_devices)
        threading.Thread(target=self._scan_devices, name="Audio devices", daemon=True).start()
        self.maxsec = QSpinBox()
        self.maxsec.setRange(2, 30)
        self.maxsec.setSuffix(" s")
        for combo in (self.in_dev, self.out_dev):
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.section("Audio", [("Microphone", self.in_dev, None), ("Speaker", self.out_dev, None),
                               ("Max recording", self.maxsec, None)])

        # ---- shortcut
        self.key = QComboBox()
        self.key.addItems(HOTKEYS)
        self.mode = QComboBox()
        self.mode.addItem("Press to start / press to stop", "toggle")
        self.mode.addItem("Push to talk (hold)", "hold")
        self.section("Shortcut", [("Key", self.key, "Works even when Vazhe is in the background."),
                                  ("Mode", self.mode, None)])

        # ---- matching
        self.direction = QComboBox()
        self.direction.addItem("Both directions", "both")
        self.direction.addItem("Word to synonym", "forward")
        self.direction.addItem("Synonym to word", "reverse")
        self.fuzzy = QCheckBox("If no exact match, use the closest word")
        self.thr = QSlider(Qt.Horizontal)
        self.thr.setRange(50, 100)
        self.thr_l = QLabel("")
        self.section("Matching", [
            ("Look up", self.direction, "In both directions, an exact word takes priority over a matching synonym."),
            ("", self.fuzzy, None),
            ("Strictness", self.hbox(self.thr, self.thr_l), "Higher values reduce false matches.")])
        self.col.addStretch()

        self.load_values()
        for w in (self.stt_model, self.stt_lang, self.stt_args, self.exe, self.t3, self.s3, self.extra):
            w.editingFinished.connect(self.save)
        for w in (self.stt_engine, self.stt_backend, self.stt_mode, self.stt_quant, self.engine_build, self.gpu_backend,
                  self.in_dev, self.out_dev, self.key, self.mode, self.direction):
            w.currentIndexChanged.connect(self.save)
        for w in (self.strip, self.wordfirst, self.fuzzy):
            w.toggled.connect(self.save)
        self.maxsec.valueChanged.connect(self.save)
        self.gpu_device.valueChanged.connect(self.save)
        self.thr.valueChanged.connect(self.save)
        self._loading = False
        pipe.progress.connect(self.dl_status.setText)
        pipe.progress.connect(self.dl_status.show)
        pipe.error.connect(self.dl_status.hide)
        self.refresh.connect(self._reload)

    # -- layout helpers
    def hbox(self, *ws) -> QWidget:
        w = QWidget()
        l = QHBoxLayout(w)
        l.setContentsMargins(0, 0, 0, 0)
        for i, x in enumerate(ws):
            l.addWidget(x, 1 if i == 0 else 0)
        return w

    def section(self, title, rows):
        c = card()
        l = QVBoxLayout(c)
        l.setContentsMargins(18, 14, 18, 16)
        l.setSpacing(9)
        t = QLabel(title)
        t.setObjectName("h2")
        l.addWidget(t)
        l.addSpacing(4)
        for label, w, hint in rows:
            r = QHBoxLayout()
            lab = QLabel(label)
            lab.setFixedWidth(104)
            lab.setObjectName("muted")
            r.addWidget(lab)
            r.addWidget(w, 1)
            l.addLayout(r)
            if hint:
                hl = QLabel(hint)
                hl.setObjectName("muted")
                hl.setWordWrap(True)
                hl.setStyleSheet("font-size:12px; margin-left:112px;")
                l.addWidget(hl)
        self.col.addWidget(c)

    def pick_file(self, edit: QLineEdit, flt: str):
        p, _ = QFileDialog.getOpenFileName(self, "Choose file", str(APP_DIR), flt)
        if p:
            edit.setText(core.rel_path(p))
            self.save()

    def pick_dir(self, edit: QLineEdit):
        p = QFileDialog.getExistingDirectory(self, "Choose model folder", str(MODELS_DIR if MODELS_DIR.exists() else APP_DIR))
        if p:
            edit.setText(core.rel_path(p))
            self.save()

    # -- values <-> cfg
    def _scan_devices(self):
        inputs, outputs = core.list_devices("input"), core.list_devices("output")
        if not self.pipe._closed:
            self.devices_ready.emit(inputs, outputs)

    def _set_devices(self, inputs, outputs):
        # Populate the controls on the UI thread without saving a transient
        # default or restarting recognition when device discovery finishes.
        for combo, devices, name in ((self.in_dev, inputs, self.cfg.input_device),
                                     (self.out_dev, outputs, self.cfg.output_device)):
            blocked = combo.blockSignals(True)
            try:
                combo.clear()
                combo.addItem("System default", "")
                for device in devices:
                    combo.addItem(device, device)
                if name and name not in devices:
                    combo.addItem(f"{name} (disconnected)", name)
                combo.setCurrentIndex(max(0, combo.findData(name)))
            finally:
                combo.blockSignals(blocked)

    def load_values(self):
        c = self.cfg
        self.stt_model.setText(c.stt_model)
        self.stt_engine.setCurrentIndex(max(0, self.stt_engine.findData(c.stt_engine)))
        self.stt_backend.setCurrentText(c.stt_backend)
        self.stt_mode.setCurrentIndex(max(0, self.stt_mode.findData(c.stt_mode)))
        self.stt_quant.setCurrentIndex(max(0, self.stt_quant.findData(c.stt_quant)))
        self.stt_lang.setText(c.stt_lang)
        self.stt_args.setText(c.stt_extra_args)
        self.exe.setText(c.crispasr_path)
        self.engine_build.setCurrentIndex(max(0, self.engine_build.findData(c.crispasr_build)))
        self.gpu_backend.setCurrentIndex(max(0, self.gpu_backend.findData(c.gpu_backend)))
        self.gpu_device.setValue(c.gpu_device)
        self.t3.setText(c.t3_path)
        self.s3.setText(c.s3gen_path)
        self.extra.setText(c.tts_extra_args)
        self.strip.setChecked(c.tts_strip_diacritics)
        self.wordfirst.setChecked(c.speak_word_first)
        for combo, name in ((self.in_dev, c.input_device), (self.out_dev, c.output_device)):
            if name and combo.findData(name) < 0:
                combo.addItem(f"{name} (disconnected)", name)
            combo.setCurrentIndex(max(0, combo.findData(name)))
        self.maxsec.setValue(c.max_record_seconds)
        self.key.setCurrentText(c.hotkey)
        self.mode.setCurrentIndex(max(0, self.mode.findData(c.hotkey_mode)))
        self.direction.setCurrentIndex(max(0, self.direction.findData(c.lookup_mode)))
        self.fuzzy.setChecked(c.fuzzy)
        self.thr.setValue(int(c.fuzzy_threshold * 100))
        self.thr_l.setText(f"{self.thr.value()}%")

    def save(self, *_):
        if self._loading:
            return
        c = self.cfg
        c.stt_model = self.stt_model.text().strip()
        c.stt_engine = self.stt_engine.currentData()
        c.stt_backend = self.stt_backend.currentText()
        c.stt_mode = self.stt_mode.currentData()
        c.stt_quant = self.stt_quant.currentData()
        c.stt_lang = self.stt_lang.text().strip()
        c.stt_extra_args = self.stt_args.text()
        c.crispasr_path = self.exe.text().strip()
        c.crispasr_build = self.engine_build.currentData()
        c.gpu_backend = self.gpu_backend.currentData()
        c.gpu_device = self.gpu_device.value()
        c.t3_path = self.t3.text().strip()
        c.s3gen_path = self.s3.text().strip()
        c.tts_extra_args = self.extra.text()
        c.tts_strip_diacritics = self.strip.isChecked()
        c.speak_word_first = self.wordfirst.isChecked()
        c.input_device = self.in_dev.currentData() or ""
        c.output_device = self.out_dev.currentData() or ""
        c.max_record_seconds = self.maxsec.value()
        c.hotkey = self.key.currentText()
        c.hotkey_mode = self.mode.currentData()
        c.lookup_mode = self.direction.currentData()
        c.fuzzy = self.fuzzy.isChecked()
        c.fuzzy_threshold = self.thr.value() / 100
        self.thr_l.setText(f"{self.thr.value()}%")
        c.save()
        self.changed.emit()

    # -- downloads
    def dl_stt(self):
        quant = self.cfg.stt_quant

        def go():
            try:
                p = core.download_stt(MODELS_DIR / "stt", self.pipe.progress.emit, quant)
                self.cfg.stt_model = core.rel_path(p)
                self.cfg.stt_engine = "crispasr"
                self.cfg.stt_backend = "wav2vec2"
                self.cfg.save()
                self.refresh.emit()
                self.pipe.progress.emit("Speech model ready: " + p.name)
            except Exception as e:
                self.pipe.error.emit(f"Download failed: {e}")
        threading.Thread(target=go, daemon=True).start()

    def dl_exe(self):
        build = self.cfg.crispasr_build

        def go():
            try:
                p = core.download_crispasr(APP_DIR / "bin" / build, self.pipe.progress.emit, build)
                result = core._run([str(p), "--version"], 30)
                if result.returncode != 0:
                    raise RuntimeError(f"The {build} engine could not start (exit {result.returncode}). "
                                       "Check your GPU driver or select the CPU build. Previous engine kept.")
                self.cfg.crispasr_path = core.rel_path(p)
                self.cfg.gpu_backend = "vulkan" if build == "vulkan" else "cpu"
                self.cfg.save()
                self.refresh.emit()
                self.pipe.progress.emit(f"CrispASR {build} ready (engine only; models unchanged).")
            except Exception as e:
                self.pipe.error.emit(f"Download failed: {e}")
        threading.Thread(target=go, daemon=True).start()

    def _reload(self):
        self._loading = True
        self.load_values()
        self._loading = False

    def dl_tts(self):
        def go():
            try:
                core.download_tts(MODELS_DIR / "tts", self.pipe.progress.emit)
                self.cfg.t3_path = f"models/tts/{core.TTS_T3_FILE}"
                self.cfg.s3gen_path = f"models/tts/{core.TTS_S3GEN_FILE}"
                self.cfg.save()
                self.refresh.emit()
                self.pipe.progress.emit("Voice models ready in models/tts")
            except Exception as e:
                self.pipe.error.emit(f"Download failed: {e}")
        threading.Thread(target=go, daemon=True).start()


# ------------------------------------------------------------------ window
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Vazhe - واژه")
        self.setWindowIcon(QIcon(str(core.ASSETS_DIR / "vazhe.svg")))
        self.resize(1020, 780)
        self.setMinimumSize(900, 640)
        self.cfg = Config.load()
        self.store = WordStore()
        self.pipe = Pipeline(self.cfg, self.store)
        self.hotkeys = Hotkeys()

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        h = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)

        side = QWidget()
        side.setObjectName("sidebar")
        side.setFixedWidth(202)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(14, 25, 14, 22)
        sl.setSpacing(5)
        brand = QHBoxLayout()
        brand.setContentsMargins(13, 0, 0, 24)
        brand.addWidget(label("Vazhe", "logoEn"))
        brand.addWidget(label("واژه", "logoFa"))
        brand.addStretch()
        sl.addLayout(brand)

        self.stack = QStackedWidget()
        self.home = HomePage(self.pipe, self.cfg)
        self.words = WordsPage(self.store, self.flash)
        self.settings = SettingsPage(self.cfg, self.pipe, self.flash)
        grp = QButtonGroup(self)
        for i, (name, page) in enumerate([("Listen", self.home), ("Words", self.words), ("Settings", self.settings)]):
            b = QPushButton(icon(name, MUTED, ACCENT), "  " + name)
            b.setAccessibleName(name)
            b.setIconSize(QSize(19, 19))
            b.setObjectName("nav")
            b.setMinimumHeight(42)
            b.setCheckable(True)
            b.setChecked(i == 0)
            grp.addButton(b, i)
            sl.addWidget(b)
            self.stack.addWidget(page)
        grp.idClicked.connect(self.stack.setCurrentIndex)
        self.stack.currentChanged.connect(lambda i: grp.button(i).setChecked(True))
        self.home.device.clicked.connect(lambda: self.open_settings(self.settings.in_dev))
        sl.addStretch()
        sl.addWidget(hline())
        status = QHBoxLayout()
        status.setContentsMargins(12, 12, 0, 0)
        self.indicator = QFrame()
        self.indicator.setFixedSize(8, 8)
        status.addWidget(self.indicator)
        self.dot = QLabel("")
        self.dot.setObjectName("connectionStatus")
        status.addWidget(self.dot, 1)
        sl.addLayout(status)
        self.compute = label("")
        self.compute.setContentsMargins(12, 0, 0, 0)
        sl.addWidget(self.compute)
        self.update_compute()
        self.settings.refresh.connect(self.update_compute)
        self.settings.refresh.connect(self.pipe.config_changed)

        right = QVBoxLayout()
        right.setSpacing(0)
        right.setContentsMargins(0, 0, 0, 0)
        right.addWidget(self.stack, 1)
        self.notice = QFrame()
        self.notice.setObjectName("notification")
        notice_row = QHBoxLayout(self.notice)
        notice_row.setContentsMargins(13, 7, 8, 7)
        self.notice_icon = QLabel()
        notice_row.addWidget(self.notice_icon)
        self.msg = label("", "message")
        self.msg.setWordWrap(True)
        self.msg.setTextInteractionFlags(Qt.TextSelectableByMouse)
        notice_row.addWidget(self.msg, 1)
        self.fix = QPushButton("Open settings")
        self.fix.setObjectName("flat")
        self.fix.clicked.connect(lambda: self.open_settings(self.problem_field))
        notice_row.addWidget(self.fix)
        dismiss = QPushButton(icon("close"), "")
        dismiss.setObjectName("flat")
        dismiss.setAccessibleName("Dismiss")
        dismiss.setToolTip("Dismiss")
        dismiss.clicked.connect(self.clear_flash)
        notice_row.addWidget(dismiss)
        self.notice.hide()
        footer = QHBoxLayout()
        footer.setContentsMargins(34, 0, 34, 16)
        footer.addWidget(self.notice)
        right.addLayout(footer)
        h.addWidget(side)
        h.addLayout(right, 1)

        self._msg_timer = QTimer(self)
        self._msg_timer.setSingleShot(True)
        self._msg_timer.timeout.connect(self.clear_flash)

        p = self.pipe
        p.info.connect(self.flash)
        p.error.connect(lambda m: self.flash(m, True))
        p.progress.connect(self.flash)
        p.state.connect(self.set_status)
        p.engine_status.connect(self.set_engine_status)
        self.hotkeys.failed.connect(lambda m: self.flash(m, True))
        self.hotkeys.pressed.connect(self.on_key_down)
        self.hotkeys.released.connect(self.on_key_up)
        self.settings.changed.connect(self.on_settings)

        self.hotkeys.configure(self.cfg.hotkey)
        self.set_status("idle")
        for engine in (self.pipe.stt, self.pipe.tts):
            if engine is self.pipe.tts and engine.covers_dictionary(self.store):
                continue
            ok, why = engine.status()
            if not ok:
                self.flash(why, True)
                break
        self.pipe.preload()

    def open_settings(self, field):
        self.clear_flash()
        self.stack.setCurrentWidget(self.settings)
        field.setFocus()
        scroll = self.settings.scroll
        top = field.mapTo(scroll.widget(), field.rect().topLeft()).y()
        scroll.verticalScrollBar().setValue(top - 62)

    def update_compute(self):
        backend = self.cfg.gpu_backend
        self.compute.setText({"vulkan": f"Vulkan · GPU {self.cfg.gpu_device}", "cpu": "CPU"}.get(backend, "Auto compute"))

    def flash(self, text: str, error: bool = False):
        self.problem_field = None
        summary = text
        if error:
            for prefix, field in (("T3 ", self.settings.t3), ("S3Gen ", self.settings.s3),
                                  ("CrispASR executable", self.settings.exe), ("Speech-recognition", self.settings.stt_model)):
                if text.startswith(prefix):
                    self.problem_field = field
                    summary = text.split(" (Settings")[0]
                    if "incomplete or corrupt" in text:
                        summary = f"Voice playback unavailable. Choose a complete {prefix.strip()} model."
                    break
        setup = self.problem_field is not None
        self.fix.setVisible(setup)
        self.notice.setProperty("kind", "setup" if setup else "error" if error else "info")
        self.notice.style().unpolish(self.notice)
        self.notice.style().polish(self.notice)
        self.notice_icon.setPixmap(icon("info", WARN if setup else REC if error else MUTED).pixmap(18, 18))
        self.msg.setText(summary)
        self.msg.setToolTip(text)
        self.notice.show()
        self._msg_timer.start(9000)

    def clear_flash(self):
        self._msg_timer.stop()
        self.msg.clear()
        self.notice.hide()

    def set_status(self, state: str):
        if state == "idle" and getattr(self, '_engine_status', ''):
            self.dot.setText(self._engine_status)
        else:
            self.dot.setText(STATE_TEXT.get(state, state).rstrip('.'))
        colors = {"idle": GOOD, "listening": REC, "speaking": GOOD}
        self.indicator.setStyleSheet(f"background:{colors.get(state, BUSY)}; border-radius:4px;")

    def set_engine_status(self, text):
        self._engine_status = text
        if self.pipe.current == "idle":
            self.set_status("idle")

    def on_key_down(self):
        if self.cfg.hotkey_mode == "hold":
            self.pipe.start_listening()
        else:
            self.pipe.trigger()

    def on_key_up(self):
        if self.cfg.hotkey_mode == "hold" and self.pipe.current == "listening":
            self.pipe.stop_and_process()

    def on_settings(self):
        self.pipe.config_changed()
        self.hotkeys.configure(self.cfg.hotkey)
        self.home.update_hint()
        self.update_compute()

    def closeEvent(self, e):
        self.hotkeys.stop()
        self.pipe.close()
        super().closeEvent(e)


def check_package(app):
    """Exercise the offline runtime without a display, hotkey or audio devices."""
    if app.windowIcon().pixmap(32, 32).isNull():
        return 10
    cfg, store = Config.load(), WordStore()
    cfg.crispasr_path = 'bin/cpu/crispasr.exe'
    cfg.gpu_backend = cfg.crispasr_build = 'cpu'
    if not core.resolve_path(cfg.stt_model).is_file():
        return 16
    pipe = Pipeline(cfg, store)
    page = HomePage(pipe, cfg)
    try:
        if not pipe.tts.covers_dictionary(store):
            return 11
        for entry in store.entries.values():
            for meaning in entry['meanings']:
                if entry['word'] not in store.lookup(meaning, mode='reverse').speech():
                    return 12
        page.show_result(store.lookup(next(iter(store.entries))))
        if page.grab().isNull():
            return 13
        pipe.stt.load()
        server = pipe.stt.local
        if server is None:
            return 14
        deadline = time.monotonic() + 45
        while server.starting and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.05)
        if not server.ready:
            return 15
        # Exercise the offline fallback too. A bundled CrispASR executable
        # without its Persian model would pass startup tests but not be a
        # usable recovery path if TinyASR fails.
        pipe.stt.close()
        cfg.stt_engine = 'crispasr'
        cfg.stt_model = core.STT_FALLBACK_MODEL
        cfg.stt_backend = 'wav2vec2'
        cfg.gpu_backend = cfg.crispasr_build = 'cpu'
        pipe.stt.load()
        server = pipe.stt.local
        if server is None:
            return 17
        deadline = time.monotonic() + 90
        while server.starting and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.05)
        if not server.ready:
            return 18
        # Use a phrase rather than the shortest single-word clip so the
        # fallback test remains meaningful across quantization differences.
        clip_text = store.speech_items(cfg)[3]
        clip_path = pipe.tts._cache_path(pipe.tts._prepared(clip_text))
        samples, rate = sf.read(str(clip_path), dtype='float32')
        samples = core.resample(np.asarray(samples, dtype=np.float32), rate)
        if not pipe.stt.transcribe(samples).strip():
            return 19
        return 0
    finally:
        pipe.stt.close()


def main():
    check = sys.argv[1:] == ['--self-test']
    if check:
        os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Vazhe.Desktop")
    app = QApplication(sys.argv)
    app.setApplicationName("Vazhe")
    app.setWindowIcon(QIcon(str(core.ASSETS_DIR / "vazhe.svg")))
    load_app_font(app)
    app.setStyleSheet(QSS)
    if check:
        sys.exit(check_package(app))
    w = MainWindow()
    app.aboutToQuit.connect(w.pipe.close)
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
