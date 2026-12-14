"""Task 2: supervised first-order HMM, maximum likelihood counts with add-alpha smoothing."""
import json, re
from collections import Counter
from pathlib import Path
import numpy as np
from .preprocess import normalise


def word_shape_class(word):
    """Optional extension: several unknown-word classes from surface features."""
    if re.search(r"[0-9\u1369-\u137C]", word):
        return "<UNK-NUM>"
    if not any(c.isalnum() for c in word):
        return "<UNK-PUNCT>"
    if len(word) >= 3:
        prep = word[0] in "የበለከ"
        conj = word[-1] in "ናም"
        if prep and conj:
            return "<UNK-PREP-CONJ>"
        if prep:
            return "<UNK-PREP>"
        if conj:
            return "<UNK-CONJ>"
    return "<UNK>"


class HMM:
    def __init__(self, alpha=0.1, k=1, norm=False, unk_mode="single"):
        self.alpha, self.k, self.norm, self.unk_mode = alpha, k, norm, unk_mode

    def key(self, word):
        return normalise(word) if self.norm else word

    # ----- counting -----
    def fit(self, sentences):
        """sentences: training set ONLY, each [(word, tag), ...]."""
        freq = Counter(self.key(w) for s in sentences for w, _ in s)
        self.vocab = sorted(w for w, c in freq.items() if c > self.k)
        self.tags = sorted({t for s in sentences for _, t in s})
        word_id = {w: i for i, w in enumerate(self.vocab)}
        tag_id = {t: i for i, t in enumerate(self.tags)}
        T, V = len(self.tags), len(self.vocab)

        # unknown symbols: only classes that actually occur among the rare training words
        rare = [w for w, c in freq.items() if c <= self.k]
        classes = sorted({word_shape_class(w) for w in rare}) if self.unk_mode == "classes" else []
        self.unk_symbols = ["<UNK>"] + [c for c in classes if c != "<UNK>"]
        self._index()

        self.c_start = np.zeros(T)
        self.c_trans = np.zeros((T, T))
        self.c_emit = np.zeros((T, V + len(self.unk_symbols)))
        for s in sentences:                       # no transition ever crosses two sentences
            prev = None
            for w, t in s:
                j = tag_id[t]
                self.c_emit[j, self.encode(w)] += 1
                if prev is None:
                    self.c_start[j] += 1
                else:
                    self.c_trans[prev, j] += 1
                prev = j
        self.c_tag = self.c_emit.sum(axis=1)
        self.n_sentences = len(sentences)
        self.estimate(self.alpha)
        return self

    # ----- probabilities -----
    def estimate(self, alpha):
        self.alpha = alpha
        T = len(self.tags)
        M = self.c_emit.shape[1]                  # |V| + number of unknown symbols (spec: |V|+1)
        self.pi = (self.c_start + alpha) / (self.n_sentences + alpha * T)
        self.A = (self.c_trans + alpha) / (self.c_trans.sum(1, keepdims=True) + alpha * T)
        self.B = (self.c_emit + alpha) / (self.c_tag[:, None] + alpha * M)
        self.logpi, self.logA, self.logB = np.log(self.pi), np.log(self.A), np.log(self.B)
        return self

    def check(self):
        assert np.isclose(self.pi.sum(), 1)
        assert np.allclose(self.A.sum(1), 1) and np.allclose(self.B.sum(1), 1)

    # ----- word -> column of B -----
    def _index(self):
        self.word_id = {w: i for i, w in enumerate(self.vocab)}
        self.unk_id = {c: len(self.vocab) + i for i, c in enumerate(self.unk_symbols)}

    def is_unknown(self, word):
        return self.key(word) not in self.word_id

    def encode(self, word):
        i = self.word_id.get(self.key(word))
        if i is None:
            i = self.unk_id.get(word_shape_class(self.key(word)), self.unk_id["<UNK>"])
        return i

    # ----- persistence -----
    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "params.npz", pi=self.pi, A=self.A, B=self.B)
        meta = {"alpha": self.alpha, "k": self.k, "norm": self.norm, "unk_mode": self.unk_mode,
                "tags": self.tags, "vocab": self.vocab, "unk_symbols": self.unk_symbols}
        (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        m = cls(meta["alpha"], meta["k"], meta["norm"], meta["unk_mode"])
        m.tags, m.vocab, m.unk_symbols = meta["tags"], meta["vocab"], meta["unk_symbols"]
        m._index()
        p = np.load(folder / "params.npz")
        m.pi, m.A, m.B = p["pi"], p["A"], p["B"]
        m.logpi, m.logA, m.logB = np.log(m.pi), np.log(m.A), np.log(m.B)
        return m
