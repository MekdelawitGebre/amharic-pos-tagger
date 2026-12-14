"""Amharic POS tagger. Loads the saved model; it never retrains.

    python tagger.py "አበበ ወደ ትምህርት ቤት ሄደ ።"
    python tagger.py --file input.txt
    python tagger.py                 (interactive prompt)
    python tagger.py --gui           (window)
"""
import argparse
from pathlib import Path

import config
from pos.hmm import HMM
from pos.tagging import render
from pos.utils import setup_console


def run_gui(model):
    import tkinter as tk
    from tkinter import scrolledtext

    root = tk.Tk()
    root.title("Amharic POS Tagger (HMM + Viterbi)")
    input_box = scrolledtext.ScrolledText(root, height=5, width=70, font=("Nyala", 14))
    output_box = scrolledtext.ScrolledText(root, height=20, width=70, font=("Nyala", 14))

    def on_click():
        output_box.delete("1.0", "end")
        output_box.insert("end", render(model, input_box.get("1.0", "end")))

    input_box.pack(padx=8, pady=8)
    tk.Button(root, text="Tag", command=on_click).pack()
    output_box.pack(padx=8, pady=8)
    root.mainloop()


def run_prompt(model):
    while True:
        try:
            line = input("Amharic sentence (empty line to quit): ").strip()
        except EOFError:
            break
        if not line:
            break
        print(render(model, line))


def main():
    setup_console()
    parser = argparse.ArgumentParser(description="Amharic HMM POS tagger")
    parser.add_argument("text", nargs="*", help="Amharic sentence(s)")
    parser.add_argument("--file", help="UTF-8 text file to tag")
    parser.add_argument("--gui", action="store_true", help="open a window")
    args = parser.parse_args()

    if not (config.MODEL_DIR / "params.npz").exists():
        parser.error("no saved model found; run 'python run_all.py' first")
    model = HMM.load(config.MODEL_DIR)

    if args.gui:
        run_gui(model)
    elif args.file:
        print(render(model, Path(args.file).read_text(encoding="utf-8-sig")))
    elif args.text:
        print(render(model, " ".join(args.text)))
    else:
        run_prompt(model)


if __name__ == "__main__":
    main()
