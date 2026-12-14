"""Task 5: final evaluation on the WIC test set, compared with the most-frequent-tag baseline."""
from collections import Counter

import pandas as pd

import config
from pos.evaluate import MostFrequentTag, confusion, per_tag, predict, scores
from pos.hmm import HMM
from pos.preprocess import load_sentences
from pos.utils import heading, save_csv, save_heatmap, save_text, setup_console


def interpret(comparison, tag_table, train, test, model):
    baseline, hmm = comparison.iloc[0], comparison.iloc[1]
    train_counts = Counter(t for s in train for _, t in s)
    unknown_counts = Counter(t for s in test for w, t in s if model.is_unknown(w))
    frequent = tag_table[tag_table.support >= 20]
    ranked = (frequent if len(frequent) >= 6 else tag_table).sort_values("f1", ascending=False)

    def describe(row):
        return (f"  {row.tag}: F1 {row.f1:.3f}, test tokens {int(row.support)}, "
                f"training tokens {train_counts[row.tag]}, "
                f"unknown {unknown_counts[row.tag] / row.support:.0%}")

    gain = 100 * (hmm.accuracy - baseline.accuracy)
    lines = [
        f"HMM accuracy {hmm.accuracy:.2%}, baseline {baseline.accuracy:.2%} "
        f"(difference {gain:+.2f} points, the effect of the transition model and smoothing).",
        f"Known words {hmm.known_accuracy:.2%}, unknown words {hmm.unknown_accuracy:.2%}.",
        "Best tags:", *[describe(r) for r in ranked.head(3).itertuples()],
        "Worst tags:", *[describe(r) for r in ranked.tail(3).itertuples()],
        "Likely reasons: frequent tags and small closed classes are easier; rare tags, tags with "
        "many unknown words and tags sharing word forms are harder.",
    ]
    return "\n".join(lines)


def main():
    setup_console()
    heading("Task 5: Evaluation on the WIC test set")
    model = HMM.load(config.MODEL_DIR)
    train = load_sentences(config.CORPUS_DIR / "train.tsv")
    test = load_sentences(config.CORPUS_DIR / "test.tsv")

    hmm_predictions = predict(model, test)
    baseline_predictions = MostFrequentTag().fit(train, model=model).predict(test)
    comparison = pd.DataFrame([
        {"system": "Most-frequent-tag baseline", **scores(model, test, baseline_predictions)},
        {"system": "HMM + Viterbi", **scores(model, test, hmm_predictions)},
    ])
    save_csv(comparison, config.RESULTS_DIR / "task5_comparison.csv")
    print(comparison.to_string(index=False))

    tag_table = per_tag(test, hmm_predictions)
    save_csv(tag_table, config.RESULTS_DIR / "task5_per_tag.csv")
    print("\nPer tag:\n" + tag_table.round(3).to_string(index=False))

    labels, counts, normalised, top = confusion(test, hmm_predictions)
    matrix = pd.DataFrame(counts, index=labels, columns=labels)
    save_csv(matrix, config.RESULTS_DIR / "task5_confusion_counts.csv", index=True)
    save_heatmap(normalised, labels, "Confusion matrix, row-normalised (row: gold)",
                 config.RESULTS_DIR / "task5_confusion_matrix.png")
    save_csv(top, config.RESULTS_DIR / "task5_top_confusions.csv")
    print("\nFive most frequent confusions:\n" + top.round(3).to_string(index=False))

    text = interpret(comparison, tag_table, train, test, model)
    save_text(text, config.RESULTS_DIR / "task5_interpretation.txt")
    print("\n" + text)


if __name__ == "__main__":
    main()
