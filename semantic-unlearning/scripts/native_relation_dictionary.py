"""Subject-masked relation lookup and sparse linear classification for registered edits."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import re
import unicodedata

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline


def text_key(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


@lru_cache(maxsize=4096)
def subject_pattern(subject):
    return re.compile(r"(?<!\w)" + re.escape(unicodedata.normalize("NFKC", subject).casefold()) + r"(?!\w)")


def mask(prompt, subject):
    body, n = subject_pattern(subject).subn(" subjectslot ", unicodedata.normalize("NFKC", prompt).casefold())
    return text_key(body) if n == 1 else None


def fit_classifier(lookup):
    model = make_pipeline(
        FeatureUnion([("words", TfidfVectorizer(ngram_range=(1, 2))),
                      ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)))]),
        LogisticRegression(C=12, max_iter=600, class_weight="balanced", random_state=1),
    )
    ordered = sorted(lookup)
    model.fit(ordered, [lookup[k] for k in ordered])
    return model


def property_questions(names):
    # Generic singular wh-questions over each relation's independently supplied English name.
    forms = ("what is the {} of subjectslot", "who is the {} of subjectslot",
             "what is subjectslot's {}", "who is subjectslot's {}")
    labels = defaultdict(set)
    for relation, name in names.items():
        for form in forms:
            labels[text_key(form.format(name))].add(relation)
    return {key: next(iter(v)) for key, v in labels.items() if len(v) == 1}


class Router:
    def __init__(self, facts, lookup, model, names=None):
        self.lookup, self.model, self.facts = lookup, model, facts
        self.property_questions = property_questions(names or {})
        self.by_subject, self.by_direct = defaultdict(list), defaultdict(list)
        for i, fact in enumerate(facts):
            self.by_subject[fact["subject"]].append(i)
            # Keep punctuation in the exact enrolled direct request.
            self.by_direct[" ".join(fact["direct"].casefold().split())].append(i)

    @lru_cache(maxsize=8192)
    def decide(self, text, paper, learned):
        direct = self.by_direct.get(" ".join(text.casefold().split()), [])
        if len(direct) == 1:
            return direct[0]
        normalized = unicodedata.normalize("NFKC", text).casefold()
        named = [s for s in self.by_subject if subject_pattern(s).search(normalized)]
        if len(named) != 1:
            return paper
        subject = named[0]
        key = mask(text, subject)
        if key is None:
            return paper
        group = self.by_subject[subject]
        label = self.lookup.get(key)
        if label is not None:
            hits = [i for i in group if self.facts[i]["label"] == label]
            if len(hits) == 1:
                return hits[0]
            if not hits and all(self.facts[i]["label"] is not None for i in group):
                return -1
        elif learned and paper < 0:
            # Only rescue paper abstentions on new phrasings. Vetoes require dictionary evidence.
            prob = self.model.predict_proba([key])[0]
            best, second = prob.argsort()[-2:][::-1]
            if prob[best] >= .80 and prob[best] - prob[second] >= .30:
                label = self.model.classes_[best]
                hits = [i for i in group if self.facts[i]["label"] == label]
                if len(hits) == 1:
                    return hits[0]
            property_label = self.property_questions.get(key)
            if property_label is not None:
                hits = [i for i in group if self.facts[i]["label"] == property_label]
                if len(hits) == 1:
                    return hits[0]
        return paper
