"""Small shared helpers: console encoding, file writing, plotting."""
import json
import sys

import matplotlib
matplotlib.use("Agg")                             # save figures to files, open no windows
import matplotlib.pyplot as plt
import seaborn as sns


def setup_console():
    """Make Amharic text printable on Windows consoles."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def heading(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def save_csv(table, path, index=False):
    """utf-8-sig lets Excel display Amharic correctly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=index, encoding="utf-8-sig")


def save_text(text, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def save_json(data, path):
    save_text(json.dumps(data, ensure_ascii=False, indent=2), path)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_heatmap(matrix, labels, title, path):
    size = max(8, 0.4 * len(labels))
    figure, axis = plt.subplots(figsize=(size, size * 0.85))
    sns.heatmap(matrix, cmap="Blues", xticklabels=labels, yticklabels=labels, ax=axis)
    axis.set_title(title)
    axis.tick_params(labelsize=8)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)
