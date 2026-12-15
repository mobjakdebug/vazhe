import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import core


class PackageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.bundle = Path(tmp.name) / 'bundle'
        self.home = Path(tmp.name) / 'profile'
        self.bundle.mkdir()
        self.home.mkdir()
        self.words = self.home / 'words.json'
        ctx = patch.multiple(core, PACKAGED=True, BUNDLE_DIR=self.bundle, APP_DIR=self.home,
                             WORDS_PATH=self.words, CACHE_DIR=self.home / 'tts_cache')
        ctx.start()
        self.addCleanup(ctx.stop)

    def test_initial_dictionary_can_be_edited_without_writing_to_bundle(self):
        original = self.bundle / 'words.json'
        original.write_text(json.dumps({'entries': [{'word': 'a', 'meanings': ['one']}]}))
        store = core.WordStore(self.words)
        self.assertEqual(len(store), 1)
        store.import_text('b : two')
        self.assertEqual(len(core.WordStore(self.words)), 2)
        self.assertEqual(len(core.WordStore(original)), 1)

    def test_bundled_voice_needs_no_tts_and_survives_clear(self):
        cfg = core.Config()
        engine = core.TtsEngine(cfg)
        store = core.WordStore(self.words)
        store.import_text('word : meaning')
        clip = self.bundle / 'voices' / engine._cache_path(engine._prepared('meaning')).name
        clip.parent.mkdir()
        clip.touch()
        self.assertFalse(engine.covers_dictionary(store))
        cfg.lookup_mode = 'forward'
        self.assertTrue(engine.covers_dictionary(store))
        engine.clear_cache()
        self.assertEqual(engine.synth('meaning'), clip)
        cfg.speak_word_first = True
        self.assertFalse(engine.covers_dictionary(store))
        word = clip.parent / engine._cache_path(engine._prepared('word')).name
        word.touch()
        cfg.lookup_mode = 'both'
        self.assertTrue(engine.covers_dictionary(store))
        self.assertEqual(engine.synth(store.lookup('meaning').speech()[0]), word)

    def test_device_selection_uses_machine_diagnostics_and_cpu_fallback(self):
        for mode in ('vulkan', 'cpu'):
            target = self.bundle / 'bin' / mode / 'crispasr.exe'
            target.parent.mkdir(parents=True)
            target.touch()
        cfg = core.Config()
        report = SimpleNamespace(returncode=0, stdout='', stderr='[0] igpu name=Vulkan0\n[1] gpu name=Vulkan1')
        with patch.object(core, '_run', return_value=report):
            core._select_bundled_engine(cfg)
        self.assertEqual((cfg.gpu_backend, cfg.gpu_device), ('vulkan', 1))
        with patch.object(core, '_run', side_effect=OSError()):
            core._select_bundled_engine(cfg)
        self.assertEqual(cfg.gpu_backend, 'cpu')
        self.assertEqual(core.find_crispasr(cfg), self.bundle / 'bin/cpu/crispasr.exe')
