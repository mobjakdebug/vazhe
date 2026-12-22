import json
import tempfile
import unittest
from pathlib import Path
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

    def test_missing_bundled_voice_does_not_require_or_download_crispasr(self):
        cfg = core.Config()
        engine = core.TtsEngine(cfg)
        with patch.object(core, 'find_crispasr', return_value=None):
            self.assertFalse(engine.is_cached('not-in-release'))
            ok, message = engine.status()
        self.assertFalse(ok)
        self.assertIn('Premade voices', message)
