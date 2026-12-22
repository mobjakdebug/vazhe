import hashlib
import io
import tempfile
import unittest
import zipfile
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

    def test_stt_download_selects_only_one_quantization(self):
        with patch.object(core, "hf_download") as download:
            log = lambda _: None
            core.download_stt(self.dest.parent, log, "q5_k")
        download.assert_called_once_with("officialmobai/Persian-meow", "persian-wav2vec2-v1-q5_k.gguf",
                                         self.dest.parent, log)

    def test_unknown_stt_quantization_does_not_download(self):
        with patch.object(core, "hf_download") as download, self.assertRaises(ValueError):
            core.download_stt(self.dest.parent, lambda _: None, "invalid")
        download.assert_not_called()

    def test_release_fallback_is_pinned_to_smallest_persian_model(self):
        self.assertEqual(core.STT_RELEASE_QUANT, "q4_k")
        self.assertEqual(core.STT_FALLBACK_MODEL,
                         "models/stt/persian-wav2vec2-v1-q4_k.gguf")

    def test_prepare_pins_fallback_revision_size_and_checksum(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "windows_prepare", Path(__file__).parents[1] / "windows" / "prepare.py")
        prepare = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prepare)
        self.assertEqual(prepare.CRISP_MODEL_REVISION,
                         "54502d86705d8491e1a0359e5059d6515fb9aacd")
        self.assertEqual(prepare.CRISP_MODEL_SIZE, core.STT_QUANTS[core.STT_RELEASE_QUANT])
        self.assertEqual(prepare.CRISP_MODEL_SHA256,
                         "f5ff18f58645ff9c617684aceab5732b406228fb624614b33bf527b82f1e7c64")


class EngineTests(unittest.TestCase):
    def test_engine_install_returns_new_executable_not_other_installed_build(self):
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory)
            previous = dest / "cpu" / "crispasr.exe"
            previous.parent.mkdir()
            previous.write_bytes(b"old CPU engine")
            archive = dest / "engine.zip"
            with zipfile.ZipFile(archive, "w") as output:
                output.writestr("vulkan/crispasr.exe", b"new GPU engine")
            entry = {"name": "engine.zip", "browser_download_url": "https://example.test/engine.zip",
                     "size": archive.stat().st_size, "digest": "sha256:" + "a" * 64}
            with patch.object(core, "crispasr_asset", return_value="engine.zip"), \
                    patch.object(core, "_download_json", return_value={"assets": [entry]}), \
                    patch.object(core, "_download", return_value=archive) as download:
                log = lambda _: None
                exe = core.download_crispasr(dest, log, "vulkan")
            self.assertEqual(exe, dest / "vulkan" / "crispasr.exe")
            self.assertEqual(previous.read_bytes(), b"old CPU engine")
            download.assert_called_once_with(entry["browser_download_url"], archive, log,
                                             expected_size=entry["size"], expected_sha256="a" * 64)

    def test_windows_vulkan_and_cpu_assets(self):
        with patch("platform.system", return_value="Windows"), patch("platform.machine", return_value="AMD64"):
            self.assertEqual(core.crispasr_asset(), "crispasr-windows-x86_64-vulkan.zip")
            self.assertEqual(core.crispasr_asset("cpu"), "crispasr-windows-x86_64-cpu.zip")

    def test_macos_rejects_unavailable_vulkan_build(self):
        with patch("platform.system", return_value="Darwin"), patch("platform.machine", return_value="arm64"):
            with self.assertRaisesRegex(ValueError, "Select CPU"):
                core.crispasr_asset("vulkan")
            self.assertEqual(core.crispasr_asset("cpu"), "crispasr-macos-arm64.tar.gz")

    def test_linux_vulkan_asset(self):
        with patch("platform.system", return_value="Linux"), patch("platform.machine", return_value="x86_64"):
            self.assertEqual(core.crispasr_asset("vulkan"), "crispasr-linux-x86_64-vulkan.tar.gz")

    def test_gpu_args(self):
        self.assertEqual(core._gpu_args(core.Config(gpu_backend="vulkan", gpu_device=1)),
                         ["--gpu-backend", "vulkan", "-dev", "1"])
        self.assertEqual(core._gpu_args(core.Config(gpu_backend="cpu")), ["--gpu-backend", "cpu"])

    def test_transcription_passes_gpu_selection_and_disables_punctuation_companion(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = core.Config(stt_engine="crispasr", stt_model="test.gguf", gpu_backend="vulkan", gpu_device=1)
            result = SimpleNamespace(returncode=0, stdout="test transcript", stderr="")
            with patch.object(core, "DATA_DIR", Path(directory)), \
                    patch.object(core.SttEngine, "status", return_value=(True, "ok")), \
                    patch.object(core, "find_crispasr", return_value=Path("crispasr.exe")), \
                    patch.object(core, "_run", return_value=result) as run:
                text = core.SttEngine(cfg).transcribe(np.zeros(16000, dtype=np.float32))
            command = run.call_args.args[0]
            self.assertEqual(text, "test transcript")
            self.assertIn("--no-punctuation", command)
            self.assertEqual(command[command.index("--gpu-backend") + 1], "vulkan")
            self.assertEqual(command[command.index("-dev") + 1], "1")
            self.assertNotIn("--auto-download", command)

    def test_synthesis_passes_both_models_and_gpu_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = core.Config(t3_path="custom-t3.gguf", s3gen_path="custom-s3.gguf",
                              gpu_backend="vulkan", gpu_device=1)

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
            self.assertEqual(command[command.index("--gpu-backend") + 1], "vulkan")
            self.assertEqual(command[command.index("-dev") + 1], "1")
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
