"""
bm25.py
-------
Keyword search with the BM25 ranking formula (the classic "Okapi BM25").

Vector search is good at meaning ("car" is close to "vehicle") but can miss
exact terms such as a name, a number or a code. BM25 scores a chunk higher when
it contains the question's rare words many times, so it covers that gap.

Written from scratch (about 40 lines) so the project needs no extra library.
"""

import math
import re
from collections import Counter
from typing import Dict, List, Tuple

TOKEN_RE = re.compile(r"[a-z0-9]+")

# Words that carry no search value. Also used to spot vague questions.
STOPWORDS = frozenset(
    """a about after all also am an and any are as at be been but by can could did do does
    for from had has have he her him his how i if in into is it its just me more my no not of
    on or our she so some tell than that the their them then there these they this those to
    us was we were what when where which who why will with would you your please explain give
    show say said""".split()
)


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


def content_terms(text: str) -> List[str]:
    """Tokens left after removing stopwords."""
    return [t for t in tokenize(text) if t not in STOPWORDS]


class BM25Index:
    def __init__(self, texts: List[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(content_terms(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        doc_freq: Counter = Counter()
        for d in self.docs:
            doc_freq.update(d.keys())
        n = len(self.docs)
        # +1 inside the log keeps the weight positive even for very common words
        self.idf: Dict[str, float] = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in doc_freq.items()
        }

    def search(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        """Returns [(document index, score), ...], best first, only documents with score > 0."""
        terms = content_terms(query)
        scored = []
        for i, doc in enumerate(self.docs):
            score = 0.0
            for term in terms:
                tf = doc.get(term, 0)
                if not tf:
                    continue
                norm = 1 - self.b + self.b * (self.lengths[i] / self.avg_len if self.avg_len else 1)
                score += self.idf[term] * tf * (self.k1 + 1) / (tf + self.k1 * norm)
            if score > 0:
                scored.append((i, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]
