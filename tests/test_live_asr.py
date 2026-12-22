import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

import core
from live_asr import LocalRecognizer


class LiveRecognitionTests(unittest.TestCase):
    def setUp(self):
        self.audio = np.ones(8000, dtype=np.float32)
        self.server = LocalRecognizer(["crispasr"])
        self.server._process = Mock()
        self.server._process.poll.return_value = None
        self.server._initialized.set()
        self.addCleanup(self.server.close)

    def test_reuses_complete_preview_but_never_a_different_ending(self):
        changed = self.audio.copy()
        changed[-1] = 0
        with patch.object(self.server, "_decode", side_effect=["word", "partial", "final"]) as decode:
            self.server.transcribe(self.audio, preview=True)
            self.assertEqual(self.server.transcribe(self.audio.copy()), "word")
            self.assertEqual(self.server.transcribe(self.audio, preview=True), "partial")
            self.assertEqual(self.server.transcribe(changed), "final")
            self.assertEqual(decode.call_count, 3)

    def test_stopped_and_busy_previews_do_not_queue(self):
        stop = threading.Event()
        stop.set()
        with patch.object(self.server, "_decode") as decode:
            self.assertIsNone(self.server.transcribe(self.audio, preview=True, stop=stop))
            with self.server._inference:
                self.assertIsNone(self.server.transcribe(self.audio, preview=True))
            decode.assert_not_called()

    def test_failed_server_uses_cli_but_silence_does_not(self):
        engine = core.SttEngine(core.Config(stt_engine="crispasr"))
        engine.local = self.server
        with patch.object(self.server, "_decode", side_effect=["", ConnectionError()]), \
                patch.object(engine, "status", return_value=(True, "ok")), \
                patch.object(engine, "_command", return_value=["crispasr"]), \
                patch("soundfile.write"), patch.object(core, "_run") as cli:
            cli.return_value = Mock(returncode=0, stdout="fallback")
            self.assertEqual(engine.transcribe(self.audio), "")
            cli.assert_not_called()
            self.assertEqual(engine.transcribe(self.audio), "fallback")
            self.assertFalse(engine.loaded)
            cli.assert_called_once()

    def test_mode_and_device_changes_manage_resident_process(self):
        cfg = core.Config(stt_engine="crispasr", stt_model="test.gguf", gpu_backend="vulkan", gpu_device=1)
        engine = core.SttEngine(cfg)
        with patch.object(engine, "status", return_value=(True, "ok")), \
                patch.object(core, "find_crispasr", return_value="crispasr.exe"), \
                patch.object(core, "LocalRecognizer", side_effect=[Mock(), Mock()]):
            engine.load()
            first = engine.local
            cfg.stt_mode = "warm"
            cfg.fuzzy_threshold = .9
            engine.load()
            self.assertIs(engine.local, first)
            cfg.gpu_device = 0
            engine.load()
            first.close.assert_called_once()
            second = engine.local
            self.assertIsNot(first, second)
            cfg.stt_mode = "on-demand"
            engine.load()
            second.close.assert_called_once()
            self.assertIsNone(engine.local)

    def test_preview_window_does_not_truncate_final_recording(self):
        recorder = core.Recorder()
        recorder.sr = 48000
        recorder.chunks = [np.ones(24000, dtype=np.float32) for _ in range(6)]
        self.assertEqual(len(recorder.snapshot(seconds=2)), 32000)
        self.assertEqual(len(recorder.stop()), 48000)
