"""Task 4: runnable command-line Amharic POS tagger (loads saved model; never retrains)."""
import argparse

import config
from pos.hmm import HMM
from pos.tagging import render
from pos.utils import setup_console


def run_prompt(model):
    print("Amharic POS Tagger (type 'exit' or empty line to quit)")
    while True:
        try:
            line = input("Amharic sentence: ").strip()
        except EOFError:
            break
        if not line or line.lower() == "exit":
            break
        print(render(model, line))


def main():
    setup_console()
    parser = argparse.ArgumentParser(description="Amharic HMM POS tagger")
    parser.add_argument("text", nargs="*", help="Amharic sentence(s) to tag")
    args = parser.parse_args()

    model = HMM.load(config.MODEL_DIR)
    if args.text:
        print(render(model, " ".join(args.text)))
    else:
        run_prompt(model)


if __name__ == "__main__":
    main()
