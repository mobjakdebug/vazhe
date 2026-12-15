import tempfile
import unittest
from pathlib import Path

import core


class LookupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = core.WordStore(Path(tmp.name) / 'test.json')
        self.store.import_text('اَهلیّت : شایستگی، لیاقت\nادیب : سخن‌دان و سخن‌شناس\n'
                               'کَرَم : بخشش\nرحمت : بخشش، مهربانی\nرحمت : لطف، بخشش\n'
                               'مدهوش : حیرت‌زده\nبی‌خویشتن : مدهوش')

    def test_reverse_accepts_alternatives_and_retains_pronunciation(self):
        for text in ('لياقت', 'شایستگی', 'شایستگی لیاقت'):
            result = self.store.lookup(text)
            self.assertTrue(result.reverse)
            self.assertEqual(result.speech(True), ['اَهلیّت'])
        for text in ('سخن دان', 'سخن‌شناس', 'سخندان و سخن شناس'):
            self.assertEqual(self.store.lookup(text).speech(), ['ادیب'])
        self.assertEqual(self.store.lookup('اهلیت').speech(), ['شایستگی، لیاقت'])

    def test_shared_clue_plays_each_word_once_and_tracks_edits(self):
        self.assertEqual(self.store.lookup('بخشش').speech(), ['کَرَم', 'رحمت'])
        self.store.remove('کرم')
        self.assertEqual(self.store.lookup('بخشش').speech(), ['رحمت'])
        self.store.import_text('دوش : دیشب', replace=True)
        self.assertEqual(self.store.lookup('بخشش').kind, 'none')
        self.assertEqual(self.store.lookup('دیشب').speech(), ['دوش'])

    def test_conflicts_respect_explicit_direction(self):
        self.assertEqual(self.store.lookup('مدهوش').speech(), ['حیرت‌زده'])
        self.assertEqual(self.store.lookup('مدهوش', mode='reverse').speech(), ['بی‌خویشتن'])
        self.assertEqual(self.store.lookup('بخشش', mode='forward', fuzzy=False).kind, 'none')
        self.store.import_text('آرام : مدهوش شدن')
        self.assertEqual(self.store.lookup('مدهوش شدن').speech(), ['آرام'])

    def test_misheard_phrase_beats_unrelated_exact_fragment(self):
        self.store.import_text('تازی : عرب\nاعرابی : عرب بیابان‌نشین')
        self.assertEqual(self.store.lookup('عرب بیا با نشین').speech(), ['اعرابی'])

    def test_reverse_uses_phonetic_and_fuzzy_matching(self):
        self.assertEqual(self.store.lookup('لیاغت').kind, 'sound-alike')
        self.assertEqual(self.store.lookup('شایستگیی', fuzzy=False).kind, 'none')
        self.assertEqual(self.store.lookup('شایستگیی').speech(), ['اَهلیّت'])
