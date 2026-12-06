"""Sparse retrievers: BM25 and TF-IDF (cosine), written from scratch.

IDF can be computed from two corpora:
  - "pool":  the passages of the question's own documents (~50 passages, so IDF is noisy);
  - "split": all passages of the split (every question's pool together).
"""
import math
import re
from collections import Counter

import snowballstemmer

from src.retrieval.common import passage_text, rank

# English stopwords (short list, so the code needs no NLTK download)
STOPWORDS = set("""
a about above after again against all am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further
had has have having he her here hers herself him himself his how i if in into is it its itself
just me more most my myself no nor not now of off on once only or other our ours ourselves out
over own same she should so some such than that the their theirs them themselves then there
these they this those through to too under until up very was we were what when where which
while who whom why will with would you your yours yourself yourselves
""".split())

_TOKEN = re.compile(r"\w+")
_stemmer = snowballstemmer.stemmer("english")


def tokenize(text, stem=True, stopwords=True):
    toks = _TOKEN.findall(text.lower())
    if stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    if stem:
        toks = _stemmer.stemWords(toks)
    return toks


def document_frequencies(token_lists):
    df = Counter()
    for toks in token_lists:
        df.update(set(toks))
    return df


class SparseRetriever:
    """BM25 or TF-IDF over each question's pool.

    method: "bm25" or "tfidf"
    idf:    "split" or "pool" (see module docstring)
    """

    def __init__(self, method="bm25", k1=1.2, b=0.75, idf="split",
                 title=True, stem=True, stopwords=True):
        self.method, self.k1, self.b, self.idf_scope = method, k1, b, idf
        self.title, self.stem, self.stopwords = title, stem, stopwords

    def name(self):
        if self.method == "bm25":
            return f"bm25_k{self.k1}_b{self.b}_{self.idf_scope}_t{int(self.title)}_s{int(self.stem)}_sw{int(self.stopwords)}"
        return f"tfidf_{self.idf_scope}_t{int(self.title)}_s{int(self.stem)}_sw{int(self.stopwords)}"

    def _tok(self, text):
        return tokenize(text, self.stem, self.stopwords)

    def fit(self, pools):
        """Tokenise every passage once; count document frequencies over the split."""
        self.tokens = {q: [self._tok(passage_text(p, self.title)) for p in pool]
                       for q, pool in pools.items()}
        all_lists = [t for lists in self.tokens.values() for t in lists]
        self.split_df, self.split_n = document_frequencies(all_lists), len(all_lists)
        self.split_avgdl = sum(map(len, all_lists)) / max(1, len(all_lists))
        return self

    def _idf(self, df, n):
        if self.method == "bm25":       # BM25 (Lucene) idf, always positive
            return lambda t: math.log(1 + (n - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5))
        return lambda t: math.log((1 + n) / (1 + df.get(t, 0))) + 1   # smoothed idf (sklearn)

    def scores(self, question, qid):
        docs = self.tokens[qid]
        if self.idf_scope == "pool":
            df, n = document_frequencies(docs), len(docs)
            avgdl = sum(map(len, docs)) / max(1, len(docs))
        else:
            df, n, avgdl = self.split_df, self.split_n, self.split_avgdl
        idf = self._idf(df, n)
        q_tf = Counter(self._tok(question))

        if self.method == "bm25":
            out = []
            for toks in docs:
                tf, norm = Counter(toks), self.k1 * (1 - self.b + self.b * len(toks) / avgdl)
                out.append(sum(idf(t) * tf[t] * (self.k1 + 1) / (tf[t] + norm)
                               for t in q_tf if t in tf))
            return out

        # TF-IDF: cosine between sublinear-tf * idf vectors
        def vec(tf):
            return {t: (1 + math.log(c)) * idf(t) for t, c in tf.items()}

        qv = vec(q_tf)
        qn = math.sqrt(sum(v * v for v in qv.values())) or 1.0
        out = []
        for toks in docs:
            dv = vec(Counter(toks))
            dn = math.sqrt(sum(v * v for v in dv.values())) or 1.0
            out.append(sum(w * dv[t] for t, w in qv.items() if t in dv) / (qn * dn))
        return out

    def retrieve(self, questions, pools):
        """{question_id: [(passage_id, score), ...]} best first."""
        return {q["question_id"]: rank(pools[q["question_id"]], self.scores(q["question"], q["question_id"]))
                for q in questions}
