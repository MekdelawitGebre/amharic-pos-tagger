"""Raw Amharic text -> tokens -> Viterbi -> tagged output."""
from .preprocess import split_sentences, tokenize
from .viterbi import tag


def tag_text(model, text):
    """Return one [(word, predicted_tag, is_unknown), ...] list per sentence."""
    vocab = set(model.vocab)
    sentences = []
    for sentence in split_sentences(text):
        words = tokenize(sentence, vocab)
        if words:
            sentences.append([(w, t, model.is_unknown(w))
                              for w, t in zip(words, tag(model, words))])
    return sentences


def render(model, text):
    lines = []
    for number, sentence in enumerate(tag_text(model, text), 1):
        lines.append(f"--- sentence {number} ---")
        for word, predicted, unknown in sentence:
            lines.append(f"{word}\t{predicted}" + ("\t<UNK>" if unknown else ""))
    return "\n".join(lines) if lines else "(no tokens)"
