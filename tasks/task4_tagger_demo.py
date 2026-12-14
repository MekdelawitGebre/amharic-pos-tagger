"""Task 4: demonstrate the integrated tagger on sentences that are not in WIC."""
import config
from pos.hmm import HMM
from pos.preprocess import load_sentences, tokenize
from pos.tagging import render
from pos.utils import heading, save_text, setup_console


def main():
    setup_console()
    heading("Task 4: Integrated tagger")
    model = HMM.load(config.MODEL_DIR)
    vocab = set(model.vocab)
    corpus = {" ".join(model.key(w) for w, _ in sentence)
              for name in ("train", "val", "test")
              for sentence in load_sentences(config.CORPUS_DIR / f"{name}.tsv")}
    for sentence in config.DEMO_SENTENCES:
        norm_demo = " ".join(model.key(w) for w in tokenize(sentence, vocab))
        if norm_demo in corpus:
            raise ValueError(f"Demo sentence is in WIC, replace it in config.py: {sentence}")
    text = render(model, " ".join(config.DEMO_SENTENCES))
    save_text(text, config.RESULTS_DIR / "task4_tagger_demo.txt")
    print(text)


if __name__ == "__main__":
    main()
