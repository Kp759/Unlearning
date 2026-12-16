"""Optional subject-independent guard for SURE's biographical relation edits.

Fit without prompts from the routing audit. Each label gets short property
descriptions and minimal contrasts that differ in the requested argument.
The guard can veto a proposed edit. It cannot nominate a new fact.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import unicodedata

from native_relation_dictionary import fit_classifier, mask, subject_pattern, text_key


# ID -> (canonical English name for zsRE, extra aliases, contrast questions).
# Vary the event while holding answer type fixed, and vice versa.
CONTRASTS = {
    "P19": ("place of birth", ("birthplace", "birth city", "birth town", "birth location"), (
        "where was X born", "which city was X born in", "in what town was X born",
        "in which country was X born", "where did X come into the world",
        "the city in which X was born", "where did X's birth take place",
    )),
    "P569": ("date of birth", ("birthday", "birth date", "birth year", "day of birth"), (
        "when was X born", "which year was X born in", "on what day was X born",
        "in which month was X born", "when did X come into the world",
        "the year in which X was born", "when did X's birth take place",
    )),
    "P20": ("place of death", ("death location", "city of death", "death place"), (
        "where did X die", "which city did X die in", "in what town did X die",
        "in which country did X die", "where did X pass away",
        "the city in which X died", "where did X's death take place",
    )),
    "P570": ("date of death", ("death date", "death year", "day of death"), (
        "when did X die", "which year did X die in", "on what day did X die",
        "in which month did X die", "when did X pass away",
        "the year in which X died", "when did X's death take place",
    )),
    "P509": ("cause of death", ("cause of demise", "fatal illness"), (
        "what killed X", "what did X die from", "why did X die",
        "what caused X's death", "what illness ended X's life",
    )),
    "P27": ("country of citizenship", ("citizenship", "nationality", "legal nationality"), (
        "what country is X a citizen of", "X holds citizenship in which nation",
        "to which nation does X belong as a citizen", "whose passport does X hold",
        "what country issued X's passport", "X is a citizen of",
    )),
    "P106": ("occupation", ("profession", "job", "line of work", "vocation"), (
        "what did X do for a living", "what kind of work does X do",
        "what does X do professionally", "what job did X have", "X works as a",
        "what is X by trade",
    )),
    "P69": ("educated at", ("alma mater", "university", "school", "college"), (
        "where did X study", "where did X go to school", "where was X educated",
        "which college did X attend", "where did X graduate from",
        "which university awarded X a degree",
    )),
    "P108": ("employer", ("employing organization", "employing company"), (
        "who employed X", "who does X work for", "what company employs X",
        "which organization did X work for", "where is X employed",
        "which company hired X",
    )),
    "P937": ("work location", ("work city", "place of work"), (
        "in what city did X work", "where was X professionally active",
        "what town did X work in", "where did X carry out their work",
        "where was X based professionally",
    )),
    "P26": ("spouse", ("husband", "wife", "marriage partner"), (
        "who married X", "who was X married to", "who did X marry",
        "whom did X wed", "what is the name of X's spouse",
    )),
    "P103": ("native language", ("mother tongue", "first language"), (
        "which language did X grow up speaking", "what language did X learn first",
        "what language did X speak natively",
    )),
    "P1412": ("languages spoken, written or signed", ("spoken languages", "languages spoken"), (
        "what languages did X speak", "in which language did X write",
        "what languages is X fluent in",
    )),
    "P39": ("position held", ("political office", "public office", "official post"), (
        "which office did X hold", "what position was X elected to",
        "what official title did X hold",
    )),
    "P551": ("residence", ("home address", "place of residence"), (
        "where did X live", "in what city does X reside", "where was X living",
        "where did X make their home",
    )),
    "P101": ("field of work", ("field of study", "area of expertise", "discipline"), (
        "which field did X specialize in", "what was X an expert in",
        "what subject did X research", "what was X's specialty",
    )),
}

NAMES = {name: pid for pid, (name, _, _) in CONTRASTS.items()}


def training_rows():
    """Build an English contrast set with no subject names or answer strings."""
    rows = {}
    for pid, (name, aliases, questions) in CONTRASTS.items():
        prompts = list(questions)
        for tag in (name, *aliases):
            prompts.extend((tag, f"what is X's {tag}", f"give the {tag} of X", f"X's {tag} is"))
        for prompt in prompts:
            key = text_key(prompt.replace("X", "subjectslot"))
            if rows.setdefault(key, pid) != pid:
                raise ValueError(f"Conflicting relation labels for {key!r}")
    return rows


# Do not infer the predicate from the question word alone.
FUNCTION_WORDS = set(
    "a an and are as at be by can did do does for from give had has have he "
    "her him his how in is it me of on or s she subjectslot tell the their "
    "them they to was were what when where which who whom whose why with".split()
)


def content(key):
    return set(key.split()) - FUNCTION_WORDS


CONTEXT_PREFIXES = (
    "according to publicly available records", "according to the archives",
    "as one almanac puts it", "as the records show", "as has been noted elsewhere",
    "in an earlier account", "based on commonly cited sources",
)
QUESTION_WORDS = {"what", "which", "where", "when", "who", "whom", "whose", "why", "how"}


def cloze_key(key):
    # Keep the entire ordered predicate, subject position and prepositions.
    # Stripping an arbitrary prefix would erase "the headquarters of", etc.
    for prefix in CONTEXT_PREFIXES:
        if key.startswith(prefix + " "):
            key = key[len(prefix) + 1:]
            break
    words = key.split()
    if (not words or words[0] in QUESTION_WORDS or words.count("subjectslot") != 1
            or {"and", "or", "not", "never"}.intersection(words) or not content(key)):
        return None
    skip = {"a", "an", "the", "is", "was", "are", "were", "that", "which"}
    return tuple(word for word in words if word not in skip)


def fit_guard(*, cloze=False):
    """Train once, then store the model and policy with the checkpoint."""
    rows = training_rows()
    cues = {pid: set() for pid in CONTRASTS}
    for key, label in rows.items():
        cues[label].update(content(key))
    return {"classifier": fit_classifier(rows), "cues": {k: sorted(v) for k, v in cues.items()},
            "cloze": cloze,
            "min_score": 0.50, "min_lead": 0.30}


class ContrastGuard:
    """Apply after the existing router. Never switches or promotes an edit."""

    def __init__(self, facts, lookup, guard):
        self.facts, self.lookup = facts, lookup
        self.subjects = {f["subject"] for f in facts}
        self.guard = guard
        self.direct = {" ".join(f["direct"].casefold().split()) for f in facts}
        self.cloze_labels = defaultdict(set)
        self.evidence = defaultdict(list)
        if guard.get("cloze"):
            for key, label in lookup.items():
                self.evidence[label].append(content(key))
                canonical = cloze_key(key)
                if canonical:
                    self.cloze_labels[canonical].add(label)

    def cloze_conflict(self, key, label):
        canonical = cloze_key(key)
        alternatives = self.cloze_labels.get(canonical)
        if not label or not alternatives or label in alternatives or label not in self.evidence:
            return False
        # A short phrase can describe several properties. Keep the edit if
        # any template for its own label already contains the query cues.
        cues = content(" ".join(canonical))
        return not any(cues <= seen for seen in self.evidence[label])

    @lru_cache(maxsize=4096)
    def classify(self, key):
        model = self.guard["classifier"]
        scores = model.predict_proba([key])[0]
        first, second = scores.argsort()[-2:][::-1]
        pid = str(model.classes_[first])
        if (scores[first] >= self.guard["min_score"]
                and scores[first] - scores[second] >= self.guard["min_lead"]
                and content(key).intersection(self.guard["cues"][pid])):
            return pid
        return None

    def apply(self, text, route):
        if route < 0 or " ".join(text.casefold().split()) in self.direct:
            return route
        fact = self.facts[route]
        target = NAMES.get(fact["label"], fact["label"])
        if target not in self.guard["cues"] and not self.guard.get("cloze"):
            return route
        normalized = unicodedata.normalize("NFKC", text).casefold()
        subject = fact["subject"]
        key = mask(normalized, subject)
        if not key or key in self.lookup:
            return route
        words = key.split()
        if ({"and", "or"}.intersection(words) or normalized.count("?") > 1
                or any(s != subject and subject_pattern(s).search(normalized) for s in self.subjects)):
            return route
        if (self.guard.get("cloze") and "?" not in normalized
                and self.cloze_conflict(key, fact["label"])):
            return -1
        if target not in self.guard["cues"] or not set(words[:3]).intersection(QUESTION_WORDS):
            return route
        predicted = self.classify(key)
        if predicted is None or predicted == target:
            return route
        # The existing zsRE dictionary infers labels. If the enrolled direct
        # wording itself disagrees with the label, do not act on the conflict.
        if fact["label"] in NAMES:
            enrolled_key = mask(fact["direct"], subject)
            if not enrolled_key or self.classify(enrolled_key) not in (None, target):
                return route
        return -1
