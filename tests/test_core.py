import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import core


class Response(io.BytesIO):
    def __init__(self, data, length=None, status=200):
        super().__init__(data)
        self.status = status
        self.headers = {} if length is None else {"Content-Length": str(length)}


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dest = Path(self.tmp.name) / "model.gguf"
        self.payload = b"GGUF-complete-test-file"
        self.sha256 = hashlib.sha256(self.payload).hexdigest()

    def test_recognition_status_requires_only_tinyasr_assets(self):
        cfg = core.Config()
        with patch.object(core, "find_tinyasr_worker", return_value=Path("worker.exe")), \
                patch.object(core, "resolve_path", side_effect=[Path("model.tzf"), Path("vad.onnx")]), \
                patch("pathlib.Path.is_file", return_value=True):
            self.assertEqual(core.SttEngine(cfg).status(), (True, "ok"))

    def test_recognition_does_not_fall_back_when_tinyasr_worker_fails(self):
        cfg = core.Config()
        server = SimpleNamespace(error="worker failed", transcribe=lambda _: None)
        engine = core.SttEngine(cfg)
        engine.local = server
        with patch.object(engine, "status", return_value=(True, "ok")):
            with self.assertRaisesRegex(RuntimeError, "worker failed"):
                engine.transcribe(np.zeros(8000, dtype=np.float32))

    def download(self, response, **kwargs):
        with patch("urllib.request.urlopen", return_value=response):
            return core._download("https://example.test/model", self.dest, lambda _: None, **kwargs)

    def test_verified_download_promoted(self):
        result = self.download(Response(self.payload, len(self.payload)),
                               expected_size=len(self.payload), expected_sha256=self.sha256)
        self.assertEqual(result, self.dest)
        self.assertEqual(self.dest.read_bytes(), self.payload)
        self.assertFalse(self.dest.with_suffix(".gguf.part").exists())

    def test_truncated_transfer_preserves_existing_file(self):
        self.dest.write_bytes(b"old file")
        with self.assertRaisesRegex(RuntimeError, "Incomplete download"):
            self.download(Response(self.payload[:8], len(self.payload)),
                          expected_size=len(self.payload), expected_sha256=self.sha256)
        self.assertEqual(self.dest.read_bytes(), b"old file")

    def test_content_length_alone_rejects_truncation(self):
        with self.assertRaisesRegex(RuntimeError, "Incomplete download"):
            self.download(Response(self.payload[:8], len(self.payload)))
        self.assertFalse(self.dest.exists())

    def test_wrong_checksum_preserves_existing_file(self):
        self.dest.write_bytes(b"old file")
        with self.assertRaisesRegex(RuntimeError, "Checksum mismatch"):
            self.download(Response(b"X" * len(self.payload), len(self.payload)),
                          expected_size=len(self.payload), expected_sha256=self.sha256)
        self.assertEqual(self.dest.read_bytes(), b"old file")

    def test_wrong_server_length_preserves_existing_file(self):
        self.dest.write_bytes(b"old file")
        with self.assertRaisesRegex(RuntimeError, "Wrong download size"):
            self.download(Response(self.payload, len(self.payload) - 1), expected_size=len(self.payload))
        self.assertEqual(self.dest.read_bytes(), b"old file")

    def test_partial_http_response_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "Unexpected HTTP status 206"):
            self.download(Response(self.payload, len(self.payload), status=206))
        self.assertFalse(self.dest.exists())

    def test_empty_response_is_not_promoted(self):
        with self.assertRaisesRegex(RuntimeError, "Empty download"):
            self.download(Response(b""))
        self.assertFalse(self.dest.exists())

    def test_metadata_verifies_download_without_content_length(self):
        self.download(Response(self.payload), expected_size=len(self.payload), expected_sha256=self.sha256)
        self.assertEqual(self.dest.read_bytes(), self.payload)

    def test_verified_existing_file_skips_network(self):
        self.dest.write_bytes(self.payload)
        with patch("urllib.request.urlopen") as request:
            result = core._download("https://example.test/model", self.dest, lambda _: None,
                                    expected_size=len(self.payload), expected_sha256=self.sha256)
        request.assert_not_called()
        self.assertEqual(result, self.dest)

    def test_corrupt_existing_file_is_replaced_only_after_verification(self):
        self.dest.write_bytes(b"X" * len(self.payload))
        self.download(Response(self.payload, len(self.payload)),
                      expected_size=len(self.payload), expected_sha256=self.sha256)
        self.assertEqual(self.dest.read_bytes(), self.payload)

    def test_huggingface_download_pins_revision_and_checks_lfs_metadata(self):
        metadata = {"sha": "fixed-revision", "siblings": [
            {"rfilename": "sub/model.gguf", "size": 12, "lfs": {"sha256": self.sha256}}
        ]}
        with patch.object(core, "_download_json", return_value=metadata), patch.object(core, "_download") as download:
            log = lambda _: None
            core.hf_download("owner/repo", "sub/model.gguf", self.dest.parent, log)
        download.assert_called_once_with("https://huggingface.co/owner/repo/resolve/fixed-revision/sub/model.gguf",
                                         self.dest, log, expected_size=12, expected_sha256=self.sha256)

    def test_package_preparation_does_not_include_crispasr_or_old_stt_models(self):
        prepare_source = (Path(__file__).parents[1] / "windows" / "prepare.py").read_text()
        spec_source = (Path(__file__).parents[1] / "Vazhe.spec").read_text()
        self.assertNotIn("CRISP_MODEL", prepare_source)
        self.assertNotIn("ENGINES =", prepare_source)
        self.assertNotIn("crispasr.exe", spec_source)
        self.assertNotIn("STT_FALLBACK_MODEL", spec_source)

    def test_synthesis_passes_both_models_and_gpu_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = core.Config(t3_path="custom-t3.gguf", s3gen_path="custom-s3.gguf")

            def synth(command, timeout):
                Path(command[command.index("--tts-output") + 1]).write_bytes(b"test audio")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch.object(core, "CACHE_DIR", Path(directory)), \
                    patch.object(core.TtsEngine, "status", return_value=(True, "ok")), \
                    patch.object(core, "find_crispasr", return_value=Path("crispasr.exe")), \
                    patch.object(core, "_run", side_effect=synth) as run:
                output = core.TtsEngine(cfg).synth("test speech")
            command = run.call_args.args[0]
            self.assertEqual(command[command.index("-m") + 1], str(core.resolve_path(cfg.t3_path)))
            self.assertEqual(command[command.index("--codec-model") + 1], str(core.resolve_path(cfg.s3gen_path)))
            self.assertEqual(output.read_bytes(), b"test audio")

    def test_truncated_t3_is_rejected_before_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            t3 = Path(directory) / core.TTS_T3_FILE
            t3.write_bytes(b"GGUF-partial")
            engine = core.TtsEngine(core.Config(t3_path=str(t3)))
            with patch.object(core, "find_crispasr", return_value=Path("crispasr.exe")), \
                    patch.object(core, "_run") as run:
                ok, message = engine.status()
                self.assertFalse(ok)
                self.assertIn("incomplete or corrupt", message)
                self.assertIn("1,138,154,080", message)
                with self.assertRaisesRegex(RuntimeError, "incomplete or corrupt"):
                    engine.synth("test truncated model")
            run.assert_not_called()

    def test_custom_model_paths_are_not_forced_to_default_size(self):
        with tempfile.TemporaryDirectory() as directory:
            t3, s3 = Path(directory) / "custom-t3.gguf", Path(directory) / "custom-s3.gguf"
            for path in (t3, s3):
                path.write_bytes(b"GGUF-test-header")
            engine = core.TtsEngine(core.Config(t3_path=str(t3), s3gen_path=str(s3)))
            with patch.object(core, "find_crispasr", return_value=Path("crispasr.exe")):
                self.assertEqual(engine.status(), (True, "ok"))
                s3.write_bytes(b"<html>not a model")
                ok, message = engine.status()
                self.assertFalse(ok)
                self.assertIn("not a GGUF", message)


if __name__ == "__main__":
    unittest.main()
