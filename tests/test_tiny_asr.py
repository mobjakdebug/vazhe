import unittest
from unittest.mock import Mock, patch

import numpy as np

from tiny_asr import TinyRecognizer


class TinyRecognizerTests(unittest.TestCase):
    def setUp(self):
        self.server = TinyRecognizer(["tinyasr-worker.exe", "fa.tzf", "silero_vad.onnx"])
        self.server._process = Mock()
        self.server._process.poll.return_value = None
        self.server._initialized.set()
        self.addCleanup(self.server.close)

    def test_preview_pushes_only_new_audio_and_finish_flushes_turn(self):
        audio = np.zeros(3200, dtype=np.float32)
        grown = np.zeros(4800, dtype=np.float32)
        with patch.object(self.server, "_request", side_effect=["first", "second", "final"]) as request:
            self.assertEqual(self.server.transcribe(audio, preview=True), "first")
            self.assertEqual(self.server.transcribe(grown, preview=True), "second")
            self.assertEqual(self.server.transcribe(grown), "final")

        self.assertEqual(request.call_args_list[0].args[0], b"PUSH")
        self.assertEqual(len(request.call_args_list[0].args[1]), 3200)
        self.assertEqual(request.call_args_list[1].args[0], b"PUSH")
        self.assertEqual(len(request.call_args_list[1].args[1]), 1600)
        self.assertEqual(request.call_args_list[2].args, (b"FINISH",))

    def test_changed_audio_resets_the_worker_turn(self):
        with patch.object(self.server, "_request", side_effect=["first", "OK", "second"]) as request:
            self.assertEqual(self.server.transcribe(np.zeros(3200, dtype=np.float32), preview=True), "first")
            changed = np.ones(3200, dtype=np.float32)
            self.assertEqual(self.server.transcribe(changed, preview=True), "second")
        self.assertEqual(request.call_args_list[0].args[0], b"PUSH")
        self.assertEqual(request.call_args_list[1].args, (b"RESET",))
        self.assertEqual(request.call_args_list[2].args[0], b"PUSH")

    def test_non_preview_recording_uses_finished_recording_path(self):
        audio = np.zeros(3200, dtype=np.float32)
        with patch.object(self.server, "_request", return_value="direct") as request:
            self.assertEqual(self.server.transcribe(audio), "direct")
        self.assertEqual(request.call_args_list[0].args[0], b"TRANSCRIBE")
        self.assertEqual(len(request.call_args_list[0].args[1]), 3200)


if __name__ == "__main__":
    unittest.main()
