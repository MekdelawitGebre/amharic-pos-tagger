"""Task 1: parse WIC, document the decisions, split by article and save the corpus files."""
import hashlib
from collections import Counter

import pandas as pd

import config
from pos.preprocess import inspect_vertical, parse_vertical, save_sentences, split_articles
from pos.utils import heading, save_csv, save_json, save_text, setup_console


def find_wic():
    for path in config.WIC_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError(f"Put wic.vert.gz in {config.DATA_DIR}")


def inspect(path):
    info = inspect_vertical(path)
    lines = [
        f"File: {path.name}",
        f"MD5: {hashlib.md5(path.read_bytes()).hexdigest()}",
        f"Markup lines: {info['markup_counts']}",
        f"Columns per token line: {info['columns_per_token_line']}",
        f"Distinct values per column: {info['distinct_values_per_column']}",
        "Column interpretation: col 0 = Amharic word/token, col 1 = POS tag, col 2 = transliteration (intentionally excluded)",
        "Sentence boundary convention: no <s>/<sentence> markup; inferred from sentence-final punctuation + <title>/<dateline>/<doc> boundaries",
        "First lines:",
        *info["first_lines"],
    ]
    report = "\n".join(lines)
    print(report)
    save_text(report, config.RESULTS_DIR / "task1_file_inspection.txt")


def describe(name, sentences, article_count):
    words = [word for sentence in sentences for word, _ in sentence]
    tags = {tag for sentence in sentences for _, tag in sentence}
    return {"subset": name, "articles": article_count, "sentences": len(sentences),
            "tokens": len(words), "word_types": len(set(words)), "tags": len(tags)}


def tag_inventory(sentences):
    counts = Counter(tag for sentence in sentences for _, tag in sentence)
    table = pd.DataFrame(counts.most_common(), columns=["tag", "count"])
    table["share_percent"] = (100 * table["count"] / table["count"].sum()).round(3)
    return table


def main():
    setup_console()
    heading("Task 1: Corpus preprocessing")
    path = find_wic()
    inspect(path)

    details = []
    articles, log = parse_vertical(path, config.TAG_COLUMN, config.TAG_FIXES, details=details)
    log_table = pd.DataFrame(log.items(), columns=["decision", "count"])
    save_csv(log_table, config.RESULTS_DIR / "task1_preprocessing_log.csv")
    if details:
        save_csv(pd.DataFrame(details), config.RESULTS_DIR / "task1_correction_details.csv")
    print("\nPreprocessing decisions:\n" + log_table.to_string(index=False))

    all_sentences = [sentence for article in articles for sentence in article]
    words = [word for sentence in all_sentences for word, _ in sentence]
    ethiopic = sum(any("\u1200" <= c <= "\u137f" for c in w) for w in words) / len(words)
    print(f"\nTokens in Ethiopic script: {ethiopic:.1%}")
    if ethiopic < 0.5:
        print("WARNING: the corpus looks transliterated; raw Ethiopic text will not match it.")

    inventory = tag_inventory(all_sentences)
    save_csv(inventory, config.RESULTS_DIR / "task1_tag_inventory.csv")
    print("\nTag inventory:\n" + inventory.to_string(index=False))

    splits, article_ids = split_articles(articles, seed=config.SEED)
    assert sum(len(ids) for ids in article_ids.values()) == len(set().union(*article_ids.values()))
    rows = [describe(name, splits[name], len(article_ids[name])) for name in ("train", "val", "test")]
    rows.append(describe("overall", all_sentences, len(articles)))
    summary = pd.DataFrame(rows)
    save_csv(summary, config.RESULTS_DIR / "task1_corpus_summary.csv")
    print(f"\nRandom seed: {config.SEED}\n" + summary.to_string(index=False))

    for name, sentences in splits.items():
        save_sentences(sentences, config.CORPUS_DIR / f"{name}.tsv")
    save_json({"seed": config.SEED, "article_ids": article_ids},
              config.CORPUS_DIR / "split_article_ids.json")


if __name__ == "__main__":
    main()
