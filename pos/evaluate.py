"""Task 5: metrics and the most-frequent-tag baseline (scikit-learn is used for metrics only)."""
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from .viterbi import tag


def predict(model, sentences):
    return [tag(model, [w for w, _ in s]) for s in sentences]


class MostFrequentTag:
    """Known word -> its most frequent training tag; unknown word -> most frequent tag overall."""

    def fit(self, sentences, model=None):
        per_word, overall = defaultdict(Counter), Counter()
        for s in sentences:
            for w, t in s:
                kw = model.key(w) if model else w
                if model is None or not model.is_unknown(w):
                    per_word[kw][t] += 1
                overall[t] += 1
        self.model = model
        self.best = {w: c.most_common(1)[0][0] for w, c in per_word.items()}
        self.default = overall.most_common(1)[0][0]
        return self

    def predict(self, sentences):
        return [[self.best.get(self.model.key(w) if self.model else w, self.default) for w, _ in s]
                for s in sentences]


def flat(sentences, predictions):
    gold = [t for s in sentences for _, t in s]
    pred = [t for p in predictions for t in p]
    assert len(gold) == len(pred)
    return gold, pred


def scores(model, sentences, predictions):
    gold, pred = flat(sentences, predictions)
    unk = np.array([model.is_unknown(w) for s in sentences for w, _ in s])
    ok = np.array(gold) == np.array(pred)
    labels = sorted(set(gold))                    # every tag present in the gold data, weighted equally
    kw = dict(labels=labels, zero_division=0)
    return {
        "accuracy": accuracy_score(gold, pred),
        "known_accuracy": ok[~unk].mean() if (~unk).any() else float("nan"),
        "unknown_accuracy": ok[unk].mean() if unk.any() else float("nan"),
        "macro_f1": precision_recall_fscore_support(gold, pred, average="macro", **kw)[2],
        "weighted_f1": precision_recall_fscore_support(gold, pred, average="weighted", **kw)[2],
        "tokens": len(gold), "unknown_tokens": int(unk.sum()),
    }


def per_tag(sentences, predictions):
    gold, pred = flat(sentences, predictions)
    labels = sorted(set(gold))
    p, r, f, n = precision_recall_fscore_support(
        gold, pred, labels=labels, average=None, zero_division=0)
    return pd.DataFrame({"tag": labels, "precision": p, "recall": r, "f1": f, "support": n})


def confusion(sentences, predictions):
    gold, pred = flat(sentences, predictions)
    labels = sorted(set(gold) | set(pred))
    m = confusion_matrix(gold, pred, labels=labels)
    norm = m / np.maximum(m.sum(1, keepdims=True), 1)
    pairs = [(labels[i], labels[j], int(m[i, j]), float(norm[i, j]))
             for i in range(len(labels)) for j in range(len(labels)) if i != j and m[i, j]]
    top = pd.DataFrame(sorted(pairs, key=lambda x: -x[2])[:5],
                       columns=["gold", "predicted", "count", "share_of_gold"])
    return labels, m, norm, top