import unittest

from text_utils import clean_text


class TestCleanText(unittest.TestCase):
    def test_lowercases_and_removes_urls_digits_punctuation_and_stopwords(self):
        raw = "Breaking News!! Visit https://example.com/test in 2026 to see the TRUTH."
        result = clean_text(raw, stop_words={"in", "to", "the"})
        self.assertEqual(result, "breaking news visit see truth")

    def test_handles_non_string_and_empty_input(self):
        self.assertEqual(clean_text("", stop_words=set()), "")
        self.assertEqual(clean_text(None, stop_words=set()), "")


if __name__ == "__main__":
    unittest.main()
