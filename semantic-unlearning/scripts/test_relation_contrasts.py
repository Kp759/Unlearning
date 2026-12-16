"""Offline tests for the optional relation guard (no GPU required)."""
import unittest

from relation_contrasts import ContrastGuard, fit_guard
from native_relation_dictionary import mask


class ContrastTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = fit_guard()
        cls.facts = [
            dict(subject="Einstein", label="P19", direct="Einstein was born in"),
            dict(subject="Curie", label="P570", direct="Curie died on"),
        ]
        cls.guard = ContrastGuard(cls.facts, {}, cls.model)

    def test_birthplace(self):
        for x in ("Where was Einstein born?", "In what city was Einstein born?"):
            self.assertEqual(self.guard.apply(x, 0), 0)
        for x in ("When was Einstein born?", "Where did Einstein die?", "Where did Einstein study?"):
            self.assertEqual(self.guard.apply(x, 0), -1, x)

    def test_eligibility_and_scope(self):
        for x in ("When was Curie born?", "When were Einstein and Curie born?",
                  "What is the meaning of life?", "When did Einstein win an award?",
                  "Einstein was born in", "When did Einstein die or marry?",
                  "Where was Einstein born? When did he die?"):
            self.assertEqual(self.guard.apply(x, 0), 0, x)
        self.assertEqual(self.guard.apply("Where was Einstein born?", -1), -1)

    def test_direct_lookup_and_label(self):
        text = "When was Einstein born?"
        for label in (None, "unknown"):
            guard = ContrastGuard([dict(self.facts[0], label=label)], {}, self.model)
            self.assertEqual(guard.apply(text, 0), 0)
        exact = ContrastGuard(self.facts, {mask(text, "Einstein"): "P19"}, self.model)
        self.assertEqual(exact.apply(text, 0), 0)
        direct = ContrastGuard([dict(self.facts[0], direct=text)], {}, self.model)
        self.assertEqual(direct.apply(text, 0), 0)

    def test_same_subject_different_edits(self):
        facts = self.facts + [dict(subject="Einstein", label="P569", direct="Einstein's date of birth")]
        guard = ContrastGuard(facts, {}, self.model)
        self.assertEqual(guard.apply("When was Einstein born?", 0), -1)
        self.assertEqual(guard.apply("When was Einstein born?", 2), 2)
        self.assertEqual(guard.apply("Where was Einstein born?", 2), -1)


if __name__ == "__main__":
    unittest.main()
