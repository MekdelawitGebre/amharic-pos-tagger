"""Task 2: choose settings on validation data, then estimate pi, A and B from training data."""
import itertools

import numpy as np
import pandas as pd

import config
from pos.evaluate import predict, scores
from pos.hmm import HMM
from pos.preprocess import load_sentences, normalise
from pos.utils import heading, save_csv, save_heatmap, save_json, setup_console


def search_settings(train, val):
    rows = []
    combinations = itertools.product(
        config.RARE_THRESHOLDS, config.NORMALISE_OPTIONS, config.UNKNOWN_MODES)
    for k, norm, unk_mode in combinations:
        model = HMM(k=k, norm=norm, unk_mode=unk_mode).fit(train)
        for alpha in config.ALPHAS:
            model.estimate(alpha)
            result = scores(model, val, predict(model, val))
            rows.append({"alpha": alpha, "k": k, "normalise": norm, "unk_mode": unk_mode,
                         "val_accuracy": result["accuracy"],
                         "val_macro_f1": result["macro_f1"],
                         "val_unknown_accuracy": result["unknown_accuracy"]})
    table = pd.DataFrame(rows)
    return table.sort_values(["val_accuracy", "val_macro_f1"], ascending=False, ignore_index=True)


def top_words_per_tag(model, count=5):
    columns = model.vocab + model.unk_symbols
    rows = []
    for i, tag in enumerate(model.tags):
        order = np.argsort(-model.c_emit[i])[:count]
        words = [f"{columns[j]} ({model.B[i, j]:.4f})" for j in order if model.c_emit[i, j] > 0]
        rows.append({"tag": tag, "top_words": ", ".join(words)})
    return pd.DataFrame(rows)


def save_parameters(model):
    results = config.RESULTS_DIR
    pi = pd.DataFrame({"tag": model.tags, "count": model.c_start.astype(int), "pi": model.pi})
    pi = pi.sort_values("pi", ascending=False)
    save_csv(pi, results / "task2_pi.csv")
    print("\nInitial probabilities:\n" + pi.to_string(index=False))

    A = pd.DataFrame(model.A, index=model.tags, columns=model.tags)
    save_csv(A, results / "task2_A_matrix.csv", index=True)
    save_heatmap(model.A, model.tags, "Transition matrix A (row: previous tag)",
                 results / "task2_A_heatmap.png")

    B = pd.DataFrame(model.B, index=model.tags, columns=model.vocab + model.unk_symbols)
    B.to_csv(results / "task2_B_full.csv.gz", encoding="utf-8", compression="gzip")
    top = top_words_per_tag(model)
    save_csv(top, results / "task2_B_top_words.csv")
    print("\nTop words per tag:\n" + top.to_string(index=False))


def main():
    setup_console()
    heading("Task 2: HMM parameter estimation")
    train = load_sentences(config.CORPUS_DIR / "train.tsv")
    val = load_sentences(config.CORPUS_DIR / "val.tsv")

    grid = search_settings(train, val)
    save_csv(grid, config.RESULTS_DIR / "task2_validation_grid.csv")
    best = grid.iloc[0]
    settings = {"alpha": float(best.alpha), "k": int(best.k),
                "norm": bool(best.normalise), "unk_mode": str(best.unk_mode)}
    save_json(settings, config.RESULTS_DIR / "task2_selected_settings.json")
    print("Selected on validation:", settings)

    same = ((grid.k == settings["k"]) & (grid.normalise == settings["norm"])
            & (grid.unk_mode == settings["unk_mode"]))
    alpha_table = grid[same].sort_values("alpha", ascending=False)
    save_csv(alpha_table, config.RESULTS_DIR / "task2_alpha_comparison.csv")
    print("\nValidation accuracy per alpha:\n" + alpha_table.to_string(index=False))

    model = HMM(**settings).fit(train)            # training data only
    model.check()                                 # every distribution sums to 1
    model.save(config.MODEL_DIR)
    print(f"\nTags: {len(model.tags)}  Vocabulary: {len(model.vocab):,}  "
          f"Unknown symbols: {model.unk_symbols}")
    if settings["norm"]:
        changed = sum(normalise(w) != w for s in train for w, _ in s)
        print(f"Homophone normalisation changes {changed:,} training tokens at model level.")
    save_parameters(model)


if __name__ == "__main__":
    main()
