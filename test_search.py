"""Tests for the two functions you implement in search.py.

Run with:  python3 -m unittest test_search.py -v

They will all fail with NotImplementedError until you write
cosine_similarity() and embed_text() — that's the game! 🎀
"""

import unittest

from search import cosine_similarity, embed_text


class TestCosineSimilarity(unittest.TestCase):
    def test_identical_vectors_score_one(self):
        v = {"dog": 1.0, "park": 2.0}
        self.assertAlmostEqual(cosine_similarity(v, v), 1.0)

    def test_no_shared_keys_score_zero(self):
        a = {"dog": 1.0}
        b = {"oven": 1.0}
        self.assertAlmostEqual(cosine_similarity(a, b), 0.0)

    def test_known_value(self):
        # dot = 1*2 + 2*1 = 4; ||a|| = ||b|| = sqrt(5); cos = 4/5
        a = {"x": 1.0, "y": 2.0}
        b = {"x": 2.0, "y": 1.0}
        self.assertAlmostEqual(cosine_similarity(a, b), 0.8)

    def test_empty_vector_returns_zero_not_crash(self):
        self.assertEqual(cosine_similarity({}, {"dog": 1.0}), 0.0)
        self.assertEqual(cosine_similarity({"dog": 1.0}, {}), 0.0)
        self.assertEqual(cosine_similarity({}, {}), 0.0)

    def test_scaling_does_not_change_angle(self):
        # Cosine ignores length: 10x one vector, same similarity.
        a = {"x": 1.0, "y": 3.0}
        b = {"x": 10.0, "y": 30.0}
        self.assertAlmostEqual(cosine_similarity(a, b), 1.0)


class TestEmbedText(unittest.TestCase):
    # A tiny fake vocabulary so tests don't depend on the real corpus.
    WORD_VECTORS = {
        "dog": {"park": 2.0, "leash": 4.0},
        "cat": {"park": 4.0, "toy": 2.0},
    }

    def test_single_known_word_is_its_own_vector(self):
        vec = embed_text("dog", self.WORD_VECTORS)
        self.assertEqual(vec, {"park": 2.0, "leash": 4.0})

    def test_two_words_are_averaged(self):
        vec = embed_text("dog cat", self.WORD_VECTORS)
        self.assertAlmostEqual(vec["park"], 3.0)   # (2 + 4) / 2
        self.assertAlmostEqual(vec["leash"], 2.0)  # (4 + 0) / 2
        self.assertAlmostEqual(vec["toy"], 1.0)    # (0 + 2) / 2

    def test_unknown_words_are_skipped(self):
        vec = embed_text("dog zzzznotaword", self.WORD_VECTORS)
        self.assertEqual(vec, {"park": 2.0, "leash": 4.0})

    def test_all_unknown_words_gives_empty_vector(self):
        self.assertEqual(embed_text("zzzz qqqq", self.WORD_VECTORS), {})

    def test_stopwords_are_ignored_by_tokenizer(self):
        # "the" is a stopword, so this is the same as just "dog".
        vec = embed_text("the dog", self.WORD_VECTORS)
        self.assertEqual(vec, {"park": 2.0, "leash": 4.0})


if __name__ == "__main__":
    unittest.main()
