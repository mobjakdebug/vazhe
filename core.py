"""core.py - Vazhe core logic (no GUI).

Persian text normalisation, the word store, matching, speech-to-text
(TinyASR/CrispASR), text-to-speech (CrispASR + Chatterbox GGUF) and audio I/O.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import unicodedata
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from live_asr import LocalRecognizer
from tiny_asr import TinyRecognizer

# PyInstaller's one-file extraction directory is temporary. Keep the shipped
# files read-only and share edits between the single-file and folder builds.
RESOURCE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = RESOURCE_DIR / "assets"
PACKAGED = getattr(sys, "frozen", False)
BUNDLE_DIR = RESOURCE_DIR / "bundled"
APP_DIR = Path(os.environ["LOCALAPPDATA"]) / "Vazhe" if PACKAGED else RESOURCE_DIR
DATA_DIR = APP_DIR / "data"
MODELS_DIR = APP_DIR / "models"
CACHE_DIR = DATA_DIR / "tts_cache"
CONFIG_PATH = DATA_DIR / "config.json"
WORDS_PATH = DATA_DIR / "words.json"

STT_REPO = "officialmobai/Persian-meow"
STT_QUANTS = {"q8_0": 373303584, "q5_k": 259860768, "q4_k": 222046496}
STT_RELEASE_QUANT = "q4_k"
STT_FALLBACK_MODEL = f"models/stt/persian-wav2vec2-v1-{STT_RELEASE_QUANT}.gguf"
TTS_REPO = "mazrba/Chatterbox-TTS-Persian-gguf"
TTS_T3_FILE = "chatterbox-t3-fa-f16.gguf"
TTS_S3GEN_FILE = "chatterbox-s3gen-q8_0.gguf"
# Published sizes of the two default companions, not alternative quantizations.
TTS_MODEL_SIZES = {TTS_T3_FILE: 1138154080, TTS_S3GEN_FILE: 364538944}
CRISPASR_RELEASES = "https://github.com/CrispStrobe/CrispASR/releases"
CRISPASR_RELEASE_API = "https://api.github.com/repos/CrispStrobe/CrispASR/releases/latest"


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
@dataclass
class Config:
    # speech recognition
    stt_engine: str = "tinyasr"          # tinyasr | crispasr
    stt_model: str = ""                   # path to a speech-recognition .gguf
    stt_backend: str = "wav2vec2"         # omniasr | wav2vec2 | auto-detect
    stt_lang: str = "fa"
    stt_extra_args: str = ""
    stt_quant: str = "q8_0"
    stt_mode: str = "live"              # live | warm (on release) | on-demand
    tinyasr_worker_path: str = "bin/tinyasr/tinyasr-worker.exe"
    tinyasr_model: str = "models/stt/fa.tzf"
    tinyasr_vad: str = "models/stt/silero_vad.onnx"
    # speech synthesis
    crispasr_path: str = ""
    crispasr_build: str = "vulkan" if os.name == "nt" else "cpu"
    gpu_backend: str = "auto"            # auto | vulkan | cpu
    gpu_device: int = 0
    t3_path: str = f"models/tts/{TTS_T3_FILE}"
    s3gen_path: str = f"models/tts/{TTS_S3GEN_FILE}"
    tts_extra_args: str = ""
    tts_strip_diacritics: bool = True
    speak_word_first: bool = False
    # audio
    input_device: str = ""
    output_device: str = ""
    max_record_seconds: int = 8
    # shortcut
    hotkey: str = "f9"
    hotkey_mode: str = "toggle"           # toggle | hold
    # matching
    lookup_mode: str = "both"            # both | forward | reverse
    fuzzy: bool = True
    fuzzy_threshold: float = 0.80

    @classmethod
    def load(cls) -> "Config":
        cfg = cls()
        try:
            source = CONFIG_PATH
            if PACKAGED and not source.exists():
                source = BUNDLE_DIR / "defaults.json"
            data = json.loads(source.read_text(encoding="utf-8"))
            names = {f.name for f in fields(cls)}
            for k, v in data.items():
                if k in names:
                    setattr(cfg, k, v)
        except Exception:
            pass
        if PACKAGED and not cfg.crispasr_path:
            _select_bundled_engine(cfg)
        return cfg

    def save(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        tmp = CONFIG_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(CONFIG_PATH)


def resolve_path(p: str) -> Path:
    path = Path(p).expanduser()
    if path.is_absolute():
        return path
    local = APP_DIR / path
    if PACKAGED and not local.exists() and (BUNDLE_DIR / path).is_file():
        return BUNDLE_DIR / path
    return local


def rel_path(p: str | Path) -> str:
    p = Path(p)
    try:
        return str(p.resolve().relative_to(APP_DIR))
    except Exception:
        return str(p)


def find_crispasr(cfg: Config) -> Optional[Path]:
    if cfg.crispasr_path:
        p = resolve_path(cfg.crispasr_path)
        if p.is_file():
            return p
    w = shutil.which("crispasr")
    if w:
        return Path(w)
    for name in ("crispasr.exe", "crispasr"):
        p = APP_DIR / "bin" / name
        if p.is_file():
            return p
    return None


def find_tinyasr_worker(cfg: Config) -> Optional[Path]:
    if cfg.tinyasr_worker_path:
        p = resolve_path(cfg.tinyasr_worker_path)
        if p.is_file():
            return p
    names = ("tinyasr-worker.exe", "tinyasr-worker")
    for base in (APP_DIR / "bin" / "tinyasr", BUNDLE_DIR / "bin" / "tinyasr",
                 RESOURCE_DIR / "bin" / "tinyasr",
                 RESOURCE_DIR / "windows" / "tinyasr-worker" / "target" / "release"):
        for name in names:
            p = base / name
            if p.is_file():
                return p
    return None


# --------------------------------------------------------------------------
# Persian normalisation
# --------------------------------------------------------------------------
_DIACRITICS = re.compile("[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06DC\u06DF-\u06E4\u06E7\u06E8\u06EA-\u06ED]")
_CHAR_MAP = str.maketrans({
    "ي": "ی", "ى": "ی", "ك": "ک", "ۀ": "ه", "ة": "ه", "ە": "ه",
    "ـ": None, "\u200f": None, "\u200e": None, "\ufeff": None,
})
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_SKEL = str.maketrans({"أ": "ا", "إ": "ا", "ٱ": "ا", "آ": "ا", "ؤ": "و", "ئ": "ی", "ء": None})
# letters Persian pronounces the same: STT often spells them "wrongly"
_PHON = str.maketrans({"ث": "س", "ص": "س", "ذ": "ز", "ض": "ز", "ظ": "ز",
                       "ط": "ت", "ح": "ه", "ق": "غ", "ع": "ا"})


def normalize(text: str) -> str:
    """Strict key: no diacritics, unified ی/ک, no punctuation. Keeps ZWNJ."""
    t = unicodedata.normalize("NFKC", text)
    t = _DIACRITICS.sub("", t).translate(_CHAR_MAP).translate(_DIGITS)
    t = re.sub(r"[^\w\s\u200c]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def skeleton(text: str) -> str:
    """Spelling-variant key: also folds hamza/alef forms, drops spaces and ZWNJ."""
    t = normalize(text).translate(_SKEL)
    return re.sub(r"[\s\u200c]+", "", t)


def phonetic(text: str) -> str:
    """Sound-alike key: folds homophone letters (ص/ث/س, ذ/ز/ض/ظ, ...)."""
    return skeleton(text).translate(_PHON)


def prepare_tts_text(text: str, strip_diacritics: bool = True) -> str:
    """Clean a meaning before sending it to the TTS model."""
    t = unicodedata.normalize("NFKC", text)
    if strip_diacritics:
        t = _DIACRITICS.sub("", t)
    t = t.translate(_CHAR_MAP).translate(_DIGITS)
    t = re.sub(r"[\(\)\[\]\{\}«»\"“”<>*_#]", " ", t)
    t = t.replace("؛", "،").replace(";", "،").replace(":", "،")
    t = re.sub(r"\s*\n+\s*", "، ", t)
    t = re.sub(r"\s+", " ", t).strip(" ،,")
    if t and t[-1] not in ".!؟?":
        t += "."
    return t


# --------------------------------------------------------------------------
# Word store
# --------------------------------------------------------------------------
@dataclass
class MatchResult:
    kind: str                       # exact | variant | sound-alike | fuzzy | none
    word: str = ""
    meanings: list = None
    score: float = 0.0
    heard: str = ""
    alternatives: list = None
    reverse: bool = False

    def __post_init__(self):
        self.meanings = self.meanings or []
        self.alternatives = self.alternatives or []

    def speech(self, word_first=False):
        if self.reverse:
            return self.meanings  # the matched headwords, never the spoken clue
        return ([self.word] if word_first else []) + self.meanings


def synonym_phrases(meaning: str):
    """Include the complete definition and individual, speakable alternatives."""
    yield meaning
    # Do not index explanatory notes in parentheses or arbitrary words in prose.
    clean = re.sub(r"\([^()]*\)", " ", meaning)
    for part in re.split(r"[،,؛;/\n]", clean):
        phrase = part.rsplit(":", 1)[-1].strip(" .؛،")
        if not phrase:
            continue
        yield phrase
        # Short pairs like مقصود و هدف are also independent synonyms.
        halves = re.split(r"\s+(?:و|یا)\s+", phrase)
        if len(halves) > 1 and all(len(h.split()) == 1 for h in halves):
            yield from halves


_LINE_RE = re.compile(r"^\s*(.+?)\s*[:：\t]\s*(.+?)\s*$")
_BULLET_RE = re.compile(r"^[\s\-–•*]*[\d۰-۹]*\s*[.)\-]\s+")


def parse_entries(text: str):
    """'word : meaning' lines -> ([(word, meaning)], skipped_line_count)."""
    out, skipped = [], 0
    for raw in text.splitlines():
        line = raw.strip().strip("\u200f\u200e\ufeff")
        if not line:
            continue
        line = _BULLET_RE.sub("", line)
        m = _LINE_RE.match(line)
        if not m:
            skipped += 1
            continue
        out.append((m.group(1).strip(), m.group(2).strip()))
    return out, skipped


class WordStore:
    """word -> list of meanings. Stored as JSON, indexed three ways for matching."""

    def __init__(self, path: Path = WORDS_PATH):
        self.path = path
        self.entries: dict[str, dict] = {}      # strict key -> {"word":..., "meanings":[...]}
        self._idx: Optional[dict] = None
        self.load()

    def __len__(self) -> int:
        return len(self.entries)

    def load(self) -> None:
        try:
            source = self.path
            if PACKAGED and source == WORDS_PATH and not source.exists():
                source = BUNDLE_DIR / "words.json"
            data = json.loads(source.read_text(encoding="utf-8"))
            for e in data.get("entries", []):
                self._add(e["word"], e.get("meanings", []))
        except FileNotFoundError:
            pass
        except Exception:
            pass
        self._idx = None

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {"version": 1, "entries": list(self.entries.values())}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.path)

    def _add(self, word: str, meanings) -> int:
        if isinstance(meanings, str):
            meanings = [meanings]
        key = normalize(word)
        if not key:
            return 0
        ent = self.entries.setdefault(key, {"word": word.strip(), "meanings": []})
        added = 0
        for m in meanings:
            m = m.strip()
            if m and m not in ent["meanings"]:
                ent["meanings"].append(m)
                added += 1
        self._idx = None
        return added

    def import_text(self, text: str, replace: bool = False):
        pairs, skipped = parse_entries(text)
        if replace:
            self.entries.clear()
        added = sum(1 for w, m in pairs if self._add(w, [m]))
        self._idx = None
        self.save()
        return added, skipped

    def remove(self, key: str) -> None:
        self.entries.pop(key, None)
        self._idx = None
        self.save()

    def export_text(self) -> str:
        lines = []
        for e in self.entries.values():
            for m in e["meanings"]:
                lines.append(f"{e['word']} : {m}")
        return "\n".join(lines)

    # -- matching --------------------------------------------------------
    def speech_items(self, cfg: Config) -> list[str]:
        items = []
        for e in self.entries.values():
            if cfg.lookup_mode != "forward" or cfg.speak_word_first:
                items.append(e["word"])
            if cfg.lookup_mode != "reverse":
                items.extend(e["meanings"])
        return list(dict.fromkeys(items))

    def _index(self) -> dict:
        if self._idx is None:
            reverse = {}
            for entry in self.entries.values():
                for meaning in entry["meanings"]:
                    for phrase in synonym_phrases(meaning):
                        key = normalize(phrase)
                        if not skeleton(key):
                            continue
                        item = reverse.setdefault(key, {"word": phrase, "meanings": []})
                        if entry["word"] not in item["meanings"]:
                            item["meanings"].append(entry["word"])
            self._idx = {}
            for direction, entries in (("forward", self.entries), ("reverse", reverse)):
                idx = {"exact": entries, "variant": {}, "sound": {}}
                for key in entries:
                    idx["variant"].setdefault(skeleton(key), []).append(key)
                    idx["sound"].setdefault(phonetic(key), []).append(key)
                self._idx[direction] = idx
        return self._idx

    @staticmethod
    def _candidates(heard: str) -> list[str]:
        toks = normalize(heard).split()
        if not toks:
            return []
        cands = [" ".join(toks)]
        n = len(toks)
        for size in range(min(n, 4), 0, -1):          # also try sub-phrases / single words
            for i in range(n - size + 1):
                c = " ".join(toks[i:i + size])
                if c not in cands:
                    cands.append(c)
        return cands

    def _result(self, direction, kind, keys, heard_norm, score, heard_raw) -> MatchResult:
        entries = self._index()[direction]["exact"]
        keys = list(dict.fromkeys(keys))
        keys.sort(key=lambda k: -difflib.SequenceMatcher(None, k, heard_norm).ratio())
        e = entries[keys[0]]
        return MatchResult(kind, e["word"], list(e["meanings"]), score, heard_raw,
                           [entries[k]["word"] for k in keys[1:4]], reverse=direction == "reverse")

    def lookup(self, heard: str, fuzzy: bool = True, threshold: float = 0.8,
               mode: str = "both") -> MatchResult:
        cands = self._candidates(heard)
        if not cands or not self.entries:
            return MatchResult("none", heard=heard)
        idx = self._index()
        directions = (mode,) if mode in idx else ("forward", "reverse")
        # Match whole phrases before fragments. An exact headword wins ties
        # in automatic mode; reverse-only practice can disambiguate those.
        for i, c in enumerate(cands):
            for direction in directions:
                if c in idx[direction]["exact"]:
                    return self._result(direction, "exact", [c], c, 1.0, heard)
            for kind, key, score in (("variant", skeleton(c), .98), ("sound", phonetic(c), .92)):
                for direction in directions:
                    hits = idx[direction][kind].get(key)
                    if hits:
                        label = "sound-alike" if kind == "sound" else kind
                        return self._result(direction, label, hits, c, score, heard)
            # A nearly complete phrase is stronger evidence than a stray
            # single word inside it (e.g. عرب in عرب بیابان نشین).
            if i != 0 or not fuzzy:
                continue
            target = phonetic(cands[0])
            result = None
            for direction in directions:
                keys = idx[direction]["sound"]
                best = difflib.get_close_matches(target, keys, n=1, cutoff=threshold)
                if best:
                    score = difflib.SequenceMatcher(None, best[0], target).ratio()
                    if result is None or score > result.score:
                        result = self._result(direction, "fuzzy", keys[best[0]], cands[0], score, heard)
            if result:
                return result
        return MatchResult("none", heard=heard)


# --------------------------------------------------------------------------
# Audio helpers
# --------------------------------------------------------------------------
def list_devices(kind: str) -> list[str]:
    """kind: 'input' | 'output'. Names de-duplicated across host APIs."""
    try:
        import sounddevice as sd
        names = []
        for d in sd.query_devices():
            if d[f"max_{kind}_channels"] > 0 and d["name"] not in names:
                names.append(d["name"])
        return names
    except Exception:
        return []


def _find_device(name: str, kind: str):
    if not name:
        return None
    import sounddevice as sd
    for i, d in enumerate(sd.query_devices()):
        if d["name"] == name and d[f"max_{kind}_channels"] > 0:
            return i
    return None


def resample(x: np.ndarray, sr: int, target: int = 16000) -> np.ndarray:
    if sr == target or len(x) == 0:
        return x.astype(np.float32)
    k = int(round(sr / target))
    if k > 1:                                           # cheap anti-alias
        x = np.convolve(x, np.ones(k, dtype=np.float32) / k, mode="same")
    n = int(len(x) * target / sr)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def trim_silence(x: np.ndarray, sr: int = 16000, pad: float = 0.2) -> np.ndarray:
    frame = int(sr * 0.02)
    n = len(x) // frame
    if n < 2:
        return x[:0]
    rms = np.sqrt((x[:n * frame].reshape(n, frame) ** 2).mean(axis=1))
    thr = max(0.004, float(np.percentile(rms, 95)) * 0.15)
    idx = np.where(rms > thr)[0]
    if len(idx) == 0:
        return x[:0]
    a = max(0, idx[0] * frame - int(pad * sr))
    b = min(len(x), (idx[-1] + 1) * frame + int(pad * sr))
    return x[a:b]


class Recorder:
    def __init__(self):
        self.stream = None
        self.chunks: list = []
        self.sr = 16000
        self.on_level: Optional[Callable[[float], None]] = None

    def start(self, device_name: str = "", on_level=None) -> None:
        import sounddevice as sd
        dev = _find_device(device_name, "input")
        self.chunks, self.on_level = [], on_level
        chunks = self.chunks

        def cb(indata, frames, t, status):
            x = indata[:, 0].copy()
            chunks.append(x)
            if self.on_level:
                rms = float(np.sqrt(np.mean(x * x)))
                self.on_level(min(1.0, (rms * 9) ** 0.7))

        try:
            self.sr = 16000
            self.stream = sd.InputStream(samplerate=16000, channels=1, dtype="float32", device=dev,
                                         latency="low", callback=cb)
            self.stream.start()
        except Exception:                                 # device can't do 16 kHz: use its own rate
            if self.stream is not None:
                self.stream.close()
            self.sr = int(sd.query_devices(dev, "input")["default_samplerate"])
            self.stream = sd.InputStream(samplerate=self.sr, channels=1, dtype="float32", device=dev, callback=cb)
            self.stream.start()

    def snapshot(self, seconds=None) -> np.ndarray:
        # The callback only appends immutable blocks. Copy references before
        # concatenating so PortAudio never waits for resampling or inference.
        blocks = self.chunks.copy()
        if not blocks:
            return np.zeros(0, dtype=np.float32)
        if seconds:
            limit = int(self.sr * seconds)
            start, count = len(blocks), 0
            while start and count < limit:
                start -= 1
                count += len(blocks[start])
            return resample(np.concatenate(blocks[start:])[-limit:], self.sr)
        return resample(np.concatenate(blocks), self.sr)

    def stop(self) -> np.ndarray:
        if self.stream is not None:
            stream, self.stream = self.stream, None
            try:
                stream.abort()
            finally:
                stream.close()
        return self.snapshot()


class Player:
    def play(self, path: Path, device_name: str = "") -> None:
        import sounddevice as sd
        import soundfile as sf
        data, sr = sf.read(str(path), dtype="float32")
        sd.play(data, sr, device=_find_device(device_name, "output"))
        sd.wait()

    def stop(self) -> None:
        try:
            import sounddevice as sd
            sd.stop()
        except Exception:
            pass


# --------------------------------------------------------------------------
# Speech to text (CrispASR)
# --------------------------------------------------------------------------
def parse_transcript(out: str) -> str:
    """Pull the spoken text out of crispasr's stdout (drops banners and timestamps)."""
    lines = []
    for ln in out.splitlines():
        ln = ln.strip()
        if not ln or ln.lower().startswith(("crispasr:", "whisper_", "ggml_", "main:", "system_info", "[info]")):
            continue
        ln = re.sub(r"^\[[^\]]*-->[^\]]*\]\s*", "", ln)
        if ln:
            lines.append(ln)
    return " ".join(lines).strip()


def _run(cmd: list, timeout: int):
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout, creationflags=flags)


def _select_bundled_engine(cfg: Config) -> None:
    """Select a discrete Vulkan device if present, then integrated, then CPU."""
    exe = BUNDLE_DIR / "bin/vulkan/crispasr.exe"
    build = "cpu"
    if exe.is_file():
        try:
            r = _run([str(exe), "--diagnostics"], 6)
            devices = re.findall(r"\]\s+(gpu|igpu)\s+name=Vulkan(\d+)", r.stdout + r.stderr)
            if not r.returncode and devices:
                build = "vulkan"
                cfg.gpu_device = int(min(devices, key=lambda item: item[0] != "gpu")[1])
        except (OSError, subprocess.TimeoutExpired):
            pass
    cfg.gpu_backend = cfg.crispasr_build = build
    cfg.crispasr_path = f"bin/{build}/crispasr.exe"


def _gpu_args(cfg: Config) -> list[str]:
    args = []
    if cfg.gpu_backend != "auto":
        args += ["--gpu-backend", cfg.gpu_backend]
    if cfg.gpu_backend != "cpu":
        args += ["-dev", str(cfg.gpu_device)]
    return args


class SttEngine:
    """Use TinyASR by default, with the existing CrispASR path as fallback."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.local: Optional[LocalRecognizer] = None
        self._signature = None

    @property
    def loaded(self):
        server = self.local
        return server is not None and server.ready

    def load(self) -> None:
        c = self.cfg
        signature = (c.stt_engine, c.crispasr_path, c.stt_model, c.stt_lang, c.stt_backend, c.stt_extra_args,
                     c.tinyasr_worker_path, c.tinyasr_model, c.tinyasr_vad,
                     c.gpu_backend, c.gpu_device, c.stt_mode != "on-demand")
        local_error = getattr(self.local, "error", "") if self.local is not None else ""
        if (self.local is not None and self._signature == signature and
                not (isinstance(local_error, str) and local_error)):
            return
        self.close()
        if c.stt_mode == "on-demand" or not self.status()[0]:
            return
        if c.stt_engine == "tinyasr" and self._tiny_status()[0]:
            command = self._tiny_command()
            recognizer = TinyRecognizer
        else:
            command = self._command()
            recognizer = LocalRecognizer
        self._signature = signature
        self.local = recognizer(command)
        self.local.start()

    def close(self):
        server, self.local = self.local, None
        if server is not None:
            server.close()

    def status(self) -> tuple[bool, str]:
        if self.cfg.stt_engine == "tinyasr":
            ok, why = self._tiny_status()
            if ok:
                return True, "ok"
            # A complete legacy setup remains a usable fallback if a packaged
            # TinyASR asset was removed or failed verification.
            if self._crisp_status()[0]:
                return True, "TinyASR unavailable; CrispASR fallback is active."
            return False, why
        return self._crisp_status()

    def _tiny_status(self) -> tuple[bool, str]:
        worker = find_tinyasr_worker(self.cfg)
        if not worker:
            return False, "TinyASR worker not found (Settings > Speech recognition)."
        for label, name in (("TinyASR model", self.cfg.tinyasr_model),
                            ("TinyASR VAD", self.cfg.tinyasr_vad)):
            path = resolve_path(name)
            if not path.is_file():
                return False, f"{label} not found (Settings > Speech recognition)."
        return True, "ok"

    def _crisp_status(self) -> tuple[bool, str]:
        if not find_crispasr(self.cfg):
            return False, "CrispASR executable not found (Settings > CrispASR)."
        if not self.cfg.stt_model or not resolve_path(self.cfg.stt_model).is_file():
            return False, "Speech-recognition GGUF not found (Settings > Speech recognition)."
        return True, "ok"

    def _tiny_command(self) -> list[str]:
        return [str(find_tinyasr_worker(self.cfg)),
                str(resolve_path(self.cfg.tinyasr_model)),
                str(resolve_path(self.cfg.tinyasr_vad))]

    def _command(self) -> list[str]:
        c = self.cfg
        cmd = [str(find_crispasr(c)), "-m", str(resolve_path(c.stt_model))] + _gpu_args(c)
        if c.stt_backend and c.stt_backend != "auto-detect":
            cmd += ["--backend", c.stt_backend]
        if c.stt_lang.strip():
            cmd += ["-l", c.stt_lang.strip()]
        # Do not let CrispASR fetch an extra punctuation model implicitly.
        # Persian dictionary matching does not need punctuation restoration.
        cmd.append("--no-punctuation")
        if c.stt_extra_args.strip():
            cmd += shlex.split(c.stt_extra_args)
        return cmd

    def transcribe(self, audio: np.ndarray) -> str:
        import soundfile as sf
        server = self.local
        transient = None
        if server is None and self.cfg.stt_engine == "tinyasr" and self._tiny_status()[0]:
            # Preserve the "load on demand" setting for TinyASR too. The
            # worker is short-lived in this mode, so no model process remains
            # resident between recordings.
            transient = TinyRecognizer(self._tiny_command())
            transient.start()
            server = transient
        if server is not None:
            text = server.transcribe(audio)
            if transient is not None:
                transient.close()
            elif server is not self.local:
                # A settings change or shutdown retired this request. Do not
                # start a new CLI process for the previous recording.
                raise RuntimeError("Recognition stopped because the speech engine changed.")
            if text is not None:
                return text
        if isinstance(server, TinyRecognizer):
            ok, why = self._crisp_status()
            if not ok:
                raise RuntimeError(server.error or why)
        else:
            ok, why = self.status()
            if not ok:
                raise RuntimeError(why)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        wav = DATA_DIR / "_utterance.wav"
        sf.write(str(wav), audio, 16000, subtype="PCM_16")
        # TinyASR is resident-only. If it failed after startup, use the
        # one-shot CrispASR path when it is available instead of losing the
        # lookup altogether.
        if isinstance(server, TinyRecognizer) and not self._crisp_status()[0]:
            raise RuntimeError(self.local.error if self.local is not None and self.local.error else why)
        cmd = self._command() + ["-f", str(wav)]
        r = _run(cmd, 180)
        if r.returncode != 0:
            tail = (r.stderr or r.stdout or "").strip().splitlines()[-4:]
            raise RuntimeError("CrispASR (recognition) failed: " + " | ".join(tail))
        return parse_transcript(r.stdout)


# --------------------------------------------------------------------------
# Text to speech (CrispASR + Chatterbox Persian GGUF)
# --------------------------------------------------------------------------
class TtsEngine:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def status(self) -> tuple[bool, str]:
        exe = find_crispasr(self.cfg)
        if not exe:
            return False, "CrispASR executable not found (Settings > Speech synthesis)."
        for label, name in (("T3", self.cfg.t3_path), ("S3Gen", self.cfg.s3gen_path)):
            path = resolve_path(name)
            if not path.is_file():
                return False, f"{label} GGUF model file not found (Settings > Speech synthesis)."
            expected = TTS_MODEL_SIZES.get(path.name)
            size = path.stat().st_size
            if expected and size != expected:
                return False, (f"{label} model is incomplete or corrupt: {path.name} has {size:,} bytes; "
                               f"expected {expected:,}. Select a complete model in Settings, or use "
                               "Download / repair voice models.")
            with path.open("rb") as f:
                if f.read(4) != b"GGUF":
                    return False, f"{label} is not a GGUF model. Select a valid file in Settings."
        return True, "ok"

    def _prepared(self, text: str) -> str:
        return prepare_tts_text(text, self.cfg.tts_strip_diacritics)

    def _cache_path(self, text: str) -> Path:
        c = self.cfg
        sig = "|".join([text, Path(c.t3_path).name, Path(c.s3gen_path).name, c.tts_extra_args])
        name = hashlib.sha1(sig.encode("utf-8")).hexdigest() + ".wav"
        if PACKAGED and (BUNDLE_DIR / "voices" / name).is_file():
            return BUNDLE_DIR / "voices" / name
        return CACHE_DIR / name

    def covers_dictionary(self, store: WordStore) -> bool:
        items = store.speech_items(self.cfg)
        return bool(items) and all(self.is_cached(m) for m in items)

    def is_cached(self, text: str) -> bool:
        return self._cache_path(self._prepared(text)).exists()

    def synth(self, text: str) -> Path:
        text = self._prepared(text)
        if not text:
            raise RuntimeError("Nothing to say.")
        out = self._cache_path(text)
        if out.exists():
            return out
        ok, why = self.status()
        if not ok:
            raise RuntimeError(why)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.wav")
        cmd = [str(find_crispasr(self.cfg)), "--backend", "chatterbox",
               "-m", str(resolve_path(self.cfg.t3_path)),
               "--codec-model", str(resolve_path(self.cfg.s3gen_path)),
               "--tts", text, "--tts-output", str(tmp)] + _gpu_args(self.cfg)
        if self.cfg.tts_extra_args.strip():
            cmd += shlex.split(self.cfg.tts_extra_args)
        r = _run(cmd, 600)
        if r.returncode != 0 or not tmp.exists():
            tail = (r.stderr or r.stdout or "").strip().splitlines()[-4:]
            raise RuntimeError("CrispASR failed: " + " | ".join(tail))
        tmp.replace(out)
        return out

    def clear_cache(self) -> int:
        n = 0
        if CACHE_DIR.exists():
            for f in CACHE_DIR.glob("*.wav"):
                f.unlink()
                n += 1
        return n


# --------------------------------------------------------------------------
# Downloads (stdlib only - no huggingface_hub, no torch)
# --------------------------------------------------------------------------
def _verify_download(path: Path, expected_size: Optional[int], expected_sha256: Optional[str]) -> None:
    if expected_size is not None and path.stat().st_size != expected_size:
        raise RuntimeError(f"Incomplete download: {path.name} has {path.stat().st_size:,} bytes; "
                           f"expected {expected_size:,}. Please retry.")
    if expected_sha256:
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected_sha256.lower():
            raise RuntimeError(f"Checksum mismatch for {path.name}: the file is corrupt. Please retry.")


def _download(url: str, dest: Path, log: Callable[[str], None], *,
              expected_size: Optional[int] = None, expected_sha256: Optional[str] = None) -> Path:
    import urllib.request
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and (expected_size is not None or expected_sha256):
        log(f"Checking existing {dest.name}...")
        try:
            _verify_download(dest, expected_size, expected_sha256)
        except RuntimeError:
            log(f"Replacing incomplete or corrupt {dest.name}...")
        else:
            log(f"Already verified: {dest.name}")
            return dest
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "vazhe"})
    with urllib.request.urlopen(req, timeout=60) as r:
        if r.status != 200:
            raise RuntimeError(f"Unexpected HTTP status {r.status} for {dest.name}; download not saved.")
        total = int(r.headers.get("Content-Length") or 0)
        if expected_size is not None and total and total != expected_size:
            raise RuntimeError(f"Wrong download size for {dest.name}: server reports {total:,} bytes; "
                               f"expected {expected_size:,}. Existing file kept.")
        progress_total = expected_size if expected_size is not None else total
        with open(part, "wb") as f:
            done, last = 0, -1
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                pct = min(99, int(done * 100 / progress_total)) if progress_total else done >> 20
                if pct != last:
                    last = pct
                    log(f"Downloading {dest.name}: " + (f"{pct}%" if progress_total else f"{done >> 20} MB"))
    log(f"Verifying {dest.name}...")
    _verify_download(part, expected_size if expected_size is not None else total or None, expected_sha256)
    if done == 0:
        raise RuntimeError(f"Empty download for {dest.name}. Existing file kept.")
    part.replace(dest)
    log(f"Download verified: {dest.name} (100%)")
    return dest


def _download_json(url: str) -> dict:
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "vazhe"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def hf_gguf_files(repo: str) -> list[str]:
    data = _download_json(f"https://huggingface.co/api/models/{repo}")
    return [x["rfilename"] for x in data.get("siblings", []) if x["rfilename"].endswith(".gguf")]


def hf_download(repo: str, filename: str, dest_dir: Path, log: Callable[[str], None]) -> Path:
    import urllib.parse
    data = _download_json(f"https://huggingface.co/api/models/{repo}?blobs=true")
    entry = next((x for x in data.get("siblings", []) if x["rfilename"] == filename), None)
    if entry is None:
        raise RuntimeError(f"{filename} not found in {repo}.")
    lfs = entry.get("lfs") or {}
    size = entry.get("size") or lfs.get("size")
    if not size or not data.get("sha"):
        raise RuntimeError(f"Missing download verification metadata for {filename}.")
    # Pin to the revision whose metadata we checked, rather than a moving 'main'.
    url = f"https://huggingface.co/{repo}/resolve/{data['sha']}/{urllib.parse.quote(filename)}"
    return _download(url, dest_dir / Path(filename).name, log,
                     expected_size=size, expected_sha256=lfs.get("sha256"))


def download_stt(dest: Path, log: Callable[[str], None], quant: str = "q8_0") -> Path:
    if quant not in STT_QUANTS:
        raise ValueError(f"Unsupported Persian recognition quantization: {quant}")
    return hf_download(STT_REPO, f"persian-wav2vec2-v1-{quant}.gguf", dest, log)


def download_tts(dest: Path, log: Callable[[str], None]) -> None:
    for name in (TTS_T3_FILE, TTS_S3GEN_FILE):
        hf_download(TTS_REPO, name, dest, log)


def crispasr_asset(build: str = "vulkan") -> str:
    import platform
    if build not in ("cpu", "vulkan"):
        raise ValueError(f"Unsupported CrispASR build: {build}")
    sysname, mach = platform.system(), platform.machine().lower()
    if build == "vulkan" and (sysname not in ("Windows", "Linux") or mach not in ("amd64", "x86_64")):
        raise ValueError("The prebuilt Vulkan engine is available for Windows/Linux x64 only. Select CPU.")
    if sysname == "Windows":
        return f"crispasr-windows-x86_64-{build}.zip"
    if sysname == "Darwin":
        return "crispasr-macos-arm64.tar.gz" if mach in ("arm64", "aarch64") else "crispasr-macos-x86_64.tar.gz"
    if mach in ("arm64", "aarch64"):
        return "crispasr-linux-arm64.tar.gz"
    return "crispasr-linux-x86_64-vulkan.tar.gz" if build == "vulkan" else "crispasr-linux-x86_64.tar.gz"


def download_crispasr(dest: Path, log: Callable[[str], None], build: str = "vulkan") -> Path:
    """Download a verified GPU/CPU engine (no models) and return its executable."""
    asset = crispasr_asset(build)
    release = _download_json(CRISPASR_RELEASE_API)
    entry = next((x for x in release.get("assets", []) if x["name"] == asset), None)
    if entry is None:
        raise RuntimeError(f"{asset} not found in the latest CrispASR release.")
    digest = entry.get("digest") or ""
    sha256 = digest.removeprefix("sha256:") if digest.startswith("sha256:") else None
    archive = _download(entry["browser_download_url"], dest / asset, log,
                        expected_size=entry["size"], expected_sha256=sha256)
    log("Extracting...")
    if asset.endswith(".zip"):
        import zipfile
        with zipfile.ZipFile(archive) as z:
            extracted = [dest / name for name in z.namelist()]
            z.extractall(dest)
    else:
        import tarfile
        with tarfile.open(archive) as t:
            extracted = [dest / name for name in t.getnames()]
            try:
                t.extractall(dest, filter="data")
            except TypeError:
                t.extractall(dest)
    archive.unlink(missing_ok=True)
    names = ("crispasr.exe",) if os.name == "nt" else ("crispasr",)
    for p in extracted:
        if p.is_file() and p.name in names:
            if os.name != "nt":
                p.chmod(p.stat().st_mode | 0o111)
            return p
    raise RuntimeError("Downloaded the archive but couldn't find the crispasr executable inside ./bin")
