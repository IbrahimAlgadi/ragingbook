"""BM25 keyward search with and inverted index"""

import math
from collections import Counter, defaultdict
from ragingbook.text import tokenize


class BM25:
    """

    Score documents by the query words they contain.
    A word counts more when it is rare in the collection (idf), and each repeat adds
    less than the one before (k1). Long documents are penalized (b).

    """


    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        # word -> [(document id, count), ...]
        self.postings: defaultdict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lengths: list[int] = []

        for doc_id, text in enumerate(texts):
            words = tokenize(text)
            self.lengths.append(len(words))
            for word, count in Counter(words).items():
                self.postings[word].append((doc_id, count))

        self.average_length = sum(self.lengths) / len(self.lengths) if self.lengths else 0


    def idf(self, word: str) -> float:
        matches = len(self.postings.get(word, ()))
        return math.log(1 + (len(self.lengths) - matches + 0.5) / (matches + 0.5))


    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        """ Return up to top k (document id, score) pairs, best first. """
        scores: defaultdict[int, float] = defaultdict(float)

        for word in tokenize(query):
            idf = self.idf(word)

            for doc_id, count in self.postings.get(word, ()):
                length_ratio = self.lengths[doc_id] / self.average_length
                norm = self.k1 * (1 - self.b + self.b * length_ratio)
                scores[doc_id] += idf * count * (self.k1 + 1) / (count + norm)
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]

