"""Task 7: collect errors from WIC test and GPAC, with evidence from the training counts."""
import random
from collections import Counter, defaultdict

import pandas as pd

import config
from pos.evaluate import predict
from pos.hmm import HMM, word_shape_class
from pos.preprocess import load_sentences
from pos.utils import heading, load_json, save_csv, save_text, setup_console

IMPROVEMENTS = [
    "Second-order (trigram) HMM with interpolation to use two previous tags.",
    "Suffix and prefix based unknown-word model instead of a few fixed classes.",
    "Morphological segmentation to split prepositions, conjunctions and articles.",
    "Discriminative taggers (MaxEnt/MEMM, CRF) with prefix, suffix and neighbour features.",
    "Correct annotation inconsistencies in WIC and annotate some non-news text.",
]


class ErrorAnalyser:
    def __init__(self, model, train):
        self.model = model
        self.tag_id = {t: i for i, t in enumerate(model.tags)}
        self.tag_counts = Counter(t for s in train for _, t in s)
        self.total = sum(self.tag_counts.values())
        self.word_tags = defaultdict(Counter)
        self.trigrams = defaultdict(Counter)
        for sentence in train:
            for word, gold in sentence:
                self.word_tags[model.key(word)][gold] += 1
            for i in range(2, len(sentence)):
                self.trigrams[sentence[i - 2][1], sentence[i - 1][1]][sentence[i][1]] += 1

    def causes(self, word, gold, predicted_tags, i, source):
        context = self.trigrams.get(tuple(predicted_tags[i - 2:i])) if i >= 2 else None
        found = []
        if not any(c.isalnum() for c in word):
            found.append("tokenisation/preprocessing: punctuation tagged inconsistently")
        if self.tag_counts[gold] < 0.005 * self.total:
            found.append("rare tag with few training examples")
        if self.model.is_unknown(word):
            shift = " and domain shift" if source == "GPAC" else ""
            found.append("unknown word (rich morphology)" + shift)
        if context and context.most_common(1)[0][0] == gold:
            found.append("first-order limit: two previous tags favour gold tag (possible)")
        if len(self.word_tags[self.model.key(word)]) > 1:
            found.append("ambiguous word: the tag depends on context")
        if not found:
            found.append("context/smoothing: gold tag rarely seen with this word")
        return found[0], "; ".join(found[1:]) if len(found) > 1 else "none"

    def evidence(self, word, gold, predicted_tags, i):
        model = self.model
        if model.is_unknown(word):
            parts = [f"unknown word, class {word_shape_class(model.key(word))}"]
        else:
            parts = [f"training tags of word {dict(self.word_tags[model.key(word)].most_common(3))}"]
        parts.append(f"gold tag training count {self.tag_counts[gold]}")
        if gold in self.tag_id:
            previous = predicted_tags[i - 1] if i else None
            row = model.A[self.tag_id[previous]] if previous else model.pi
            parts.append(f"after {previous or 'START'}: P(gold)={row[self.tag_id[gold]]:.3f}, "
                         f"P(predicted)={row[self.tag_id[predicted_tags[i]]]:.3f}")
        return "; ".join(parts)

    def collect(self, sentences, predictions, source):
        errors = []
        for sentence, predicted in zip(sentences, predictions):
            full_sent = " ".join(w for w, _ in sentence)
            for i, (word, gold) in enumerate(sentence):
                if gold == predicted[i]:
                    continue
                primary, secondary = self.causes(word, gold, predicted, i, source)
                errors.append({
                    "source": source, "sentence": full_sent,
                    "word": word, "gold": gold, "predicted": predicted[i],
                    "primary_cause": primary, "secondary_factors": secondary,
                    "evidence": self.evidence(word, gold, predicted, i)})
        return errors


def pick_varied(errors, quota):
    """Choose errors so that as many different causes as possible are covered."""
    errors = errors[:]
    random.Random(config.SEED).shuffle(errors)
    by_cause = defaultdict(list)
    for error in errors:
        by_cause[error["primary_cause"]].append(error)
    chosen = []
    while len(chosen) < quota and any(by_cause.values()):
        for group in by_cause.values():
            if group and len(chosen) < quota:
                chosen.append(group.pop())
    return chosen


def load_gpac_gold():
    path = config.GPAC_EVALUATION_DIR / "gpac_eval_predictions.csv"
    if not config.GPAC_GOLD.exists() or not path.exists():
        return [], []
    table = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    sentences, predictions = [], []
    for _, group in table.groupby("sentence_id", sort=False):
        sentences.append(list(zip(group.word, group.gold)))
        predictions.append(list(group.predicted))
    return sentences, predictions


def smoothing_effect(model, train, val):
    settings = load_json(config.RESULTS_DIR / "task2_selected_settings.json")
    other = 1.0 if settings["alpha"] != 1.0 else 0.001
    other_model = HMM(**{**settings, "alpha": other}).fit(train)
    changed = [(word, gold, a, b)
               for sentence, pa, pb in zip(val, predict(other_model, val), predict(model, val))
               for (word, gold), a, b in zip(sentence, pa, pb) if a != b]
    table = pd.DataFrame(changed, columns=["word", "gold", f"alpha={other}",
                                           f"alpha={settings['alpha']}"])
    save_csv(table, config.RESULTS_DIR / "task7_smoothing_effect.csv")
    print(f"\nValidation tokens that change between alpha={other} and "
          f"alpha={settings['alpha']}: {len(table)}")


def main():
    setup_console()
    heading("Task 7: Error analysis")
    model = HMM.load(config.MODEL_DIR)
    train, val, test = (load_sentences(config.CORPUS_DIR / f"{name}.tsv")
                        for name in ("train", "val", "test"))
    analyser = ErrorAnalyser(model, train)

    chosen = []
    gpac_sentences, gpac_predictions = load_gpac_gold()
    for source, sentences, predictions, quota in [
            ("WIC test", test, predict(model, test), 6),
            ("GPAC", gpac_sentences, gpac_predictions, 3)]:
        errors = analyser.collect(sentences, predictions, source)
        if errors:
            print(f"{source}: {len(errors)} errors {dict(Counter(e['primary_cause'] for e in errors))}")
        chosen += pick_varied(errors, quota)

    table = pd.DataFrame(chosen)
    save_csv(table, config.RESULTS_DIR / "task7_error_analysis.csv")
    if len(table):
        columns = ["source", "word", "gold", "predicted", "primary_cause"]
        print("\n" + table[columns].to_string(index=False))
    smoothing_effect(model, train, val)

    alpha_df = pd.read_csv(config.RESULTS_DIR / "task2_alpha_comparison.csv")
    smoothing_txt = (
        "Task 2 Alpha Comparison (Validation):\n"
        + alpha_df.to_string(index=False)
        + "\n\nEffect of add-alpha smoothing:\n"
        "- pi: adds alpha to sentence-initial tag counts; prevents 0 start probability.\n"
        "- A: adds alpha to tag-to-tag transitions; prevents 0 transition probability.\n"
        "- B: adds alpha to word-tag emissions; reserves mass for <UNK> classes.\n"
        "- Selected alpha=0.001 achieves highest validation accuracy (84.26%) and macro F1 (0.6020).\n"
        "  Excessive smoothing (alpha=1.0, 80.97%) flattens informative lexical/transition differences.\n"
    )
    save_text(smoothing_txt, config.RESULTS_DIR / "task7_smoothing_analysis.txt")
    save_text("\n".join(f"- {x}" for x in IMPROVEMENTS),
              config.RESULTS_DIR / "task7_improvements.txt")

    gpac_status = "COMPLETE" if gpac_sentences else "PENDING (data/gpac_manual_gold.tsv not yet created)"
    report = (
        "# Task 7: Error Analysis Report\n\n"
        f"- **WIC test errors**: {len([e for e in chosen if e['source'] == 'WIC test'])} representative errors analysed.\n"
        f"- **GPAC manual error analysis**: {gpac_status}.\n\n"
        "## Selected Errors\n\n"
        + table[["source", "word", "gold", "predicted", "primary_cause", "secondary_factors", "evidence"]].to_string(index=False)
        + "\n\n## Smoothing Analysis\n\n" + smoothing_txt
        + "\n## Improvement Suggestions\n\n" + "\n".join(f"- {x}" for x in IMPROVEMENTS)
    )
    save_text(report, config.RESULTS_DIR / "task7_report.md")


if __name__ == "__main__":
    main()
