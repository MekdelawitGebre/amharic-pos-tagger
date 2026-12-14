"""Task 6: tag a GPAC sample (application) and score the hand-tagged sentences (evaluation)."""
import random
from collections import Counter

import pandas as pd
from sklearn.metrics import cohen_kappa_score

import config
from pos.evaluate import predict, scores
from pos.gpac import sample_sentences
from pos.hmm import HMM
from pos.preprocess import load_sentences
from pos.utils import heading, save_csv, save_text, setup_console
from pos.viterbi import tag


def apply_to_gpac(model):
    sample, scanned = sample_sentences(
        config.GPAC_DIR, set(model.vocab), config.GPAC_SAMPLE_SIZE,
        config.GPAC_SCAN_LIMIT, config.SEED)
    if not sample:
        print(f"NOTE: no GPAC text found in {config.GPAC_DIR}. Task 6 application skipped.")
        return []
    print(f"Eligible sentences scanned: {scanned:,}; sampled: {len(sample)}")
    if len(sample) < config.GPAC_SAMPLE_SIZE:
        print("WARNING: fewer sentences than required; add more GPAC text.")

    rows, unknown = [], []
    for number, words in enumerate(sample, 1):
        for word, predicted in zip(words, tag(model, words)):
            rows.append(f"{number}\t{word}\t{predicted}\n")
            if model.is_unknown(word):
                unknown.append(word)
    save_text("Sentence ID\tWord\tPredicted tag\n" + "".join(rows),
              config.GPAC_APPLICATION_DIR / "gpac_auto_tagged.tsv")

    test = load_sentences(config.CORPUS_DIR / "test.tsv")
    test_words = [w for s in test for w, _ in s]
    test_share = sum(model.is_unknown(w) for w in test_words) / len(test_words)
    examples = "  ".join(w for w, _ in Counter(unknown).most_common(20))
    text = (f"GPAC sentences: {len(sample)}, tokens: {len(rows)}\n"
            f"Unknown tokens in GPAC: {len(unknown) / len(rows):.2%}\n"
            f"Unknown tokens in WIC test: {test_share:.2%}\n"
            f"Frequent unknown words: {examples}")
    save_text(text, config.GPAC_APPLICATION_DIR / "gpac_unknown_words.txt")
    print(text)
    return sample


def write_manual_template(sample, model):
    """A blank file for annotators. Predictions are deliberately not shown."""
    picked = random.Random(config.SEED + 1).sample(
        range(len(sample)), min(config.GPAC_MANUAL_SENTENCES, len(sample)))
    lines = ["sentence_id\tword\tannotator1_tag\tannotator2_tag\tgold_tag\n"]
    for number, index in enumerate(picked, 1):
        lines += [f"{number}\t{word}\t\t\t\n" for word in sample[index]]
    path = config.GPAC_EVALUATION_DIR / "gpac_manual_template.tsv"
    save_text("".join(lines), path)
    print(f"\nManual template: {path}\nAllowed tags: {' '.join(model.tags)}")


def evaluate_manual_sample(model):
    if not config.GPAC_GOLD.exists():
        print(f"\nPENDING: tag the template by hand and save it as {config.GPAC_GOLD}")
        return
    table = pd.read_csv(config.GPAC_GOLD, sep="\t", dtype=str, quoting=3,
                        keep_default_na=False, encoding="utf-8-sig")
    for column in ("annotator1_tag", "annotator2_tag", "gold_tag"):
        table[column] = table[column].str.strip()
        invalid = sorted(set(table[column]) - set(model.tags) - {""})
        if invalid:
            raise ValueError(f"Invalid tags in {column} not in WIC tagset: {invalid}")
    template_path = config.GPAC_EVALUATION_DIR / "gpac_manual_template.tsv"
    if template_path.exists():
        tmpl = pd.read_csv(template_path, sep="\t", dtype=str, quoting=3,
                           keep_default_na=False, encoding="utf-8-sig")
        if len(tmpl) != len(table) or not (
            (tmpl.sentence_id == table.sentence_id).all() and (tmpl.word == table.word).all()
        ):
            raise ValueError("gpac_manual_gold.tsv sentence_id/word does not match gpac_manual_template.tsv")
    sentences = [list(zip(group.word, group.gold_tag))
                 for _, group in table.groupby("sentence_id", sort=False)
                 if (group.gold_tag != "").all()]
    if len(sentences) < config.GPAC_MANUAL_SENTENCES:
        raise ValueError(f"{len(sentences)} fully tagged sentences; "
                         f"{config.GPAC_MANUAL_SENTENCES} are required.")
    if not sentences:
        return

    predictions = predict(model, sentences)
    result = scores(model, sentences, predictions)
    both = table[(table.annotator1_tag != "") & (table.annotator2_tag != "")]
    kappa = (f"{cohen_kappa_score(both.annotator1_tag, both.annotator2_tag):.3f}"
             if len(both) else "not available (needs both annotator columns)")
    text = (f"Manually tagged sentences: {len(sentences)}, tokens: {result['tokens']}\n"
            f"Accuracy: {result['accuracy']:.2%}\n"
            f"Macro F1: {result['macro_f1']:.3f}\n"
            f"Cohen's kappa between annotators: {kappa}")
    save_text(text, config.GPAC_EVALUATION_DIR / "gpac_scores.txt")
    rows = [{"sentence_id": number, "word": word, "gold": gold, "predicted": predicted}
            for number, (sentence, guess) in enumerate(zip(sentences, predictions), 1)
            for (word, gold), predicted in zip(sentence, guess)]
    save_csv(pd.DataFrame(rows), config.GPAC_EVALUATION_DIR / "gpac_eval_predictions.csv")
    print("\n" + text)


def main():
    setup_console()
    heading("Task 6: Application to GPAC")
    model = HMM.load(config.MODEL_DIR)
    sample = apply_to_gpac(model)
    if sample:
        write_manual_template(sample, model)
    evaluate_manual_sample(model)


if __name__ == "__main__":
    main()
