"""Task 3: verify Viterbi, trace a worked example, tag examples and show underflow."""
import itertools
import math

import numpy as np
import pandas as pd

import config
from pos.hmm import HMM
from pos.preprocess import load_sentences, tokenize
from pos.utils import heading, save_csv, save_text, setup_console
from pos.viterbi import viterbi


class RandomHMM:
    """Tiny random model used to compare Viterbi with exhaustive search."""

    def __init__(self, rng, tag_count=3, word_count=4):
        self.tags = [str(i) for i in range(tag_count)]
        self.logpi = np.log(rng.dirichlet(np.ones(tag_count)))
        self.logA = np.log(rng.dirichlet(np.ones(tag_count), tag_count))
        self.logB = np.log(rng.dirichlet(np.ones(word_count), tag_count))

    def encode(self, word):
        return word


def joint_log_probability(model, observations, path):
    score = model.logpi[path[0]] + model.logB[path[0], observations[0]]
    for i in range(1, len(observations)):
        score += model.logA[path[i - 1], path[i]] + model.logB[path[i], observations[i]]
    return score


def check_against_exhaustive_search(trials=200):
    rng = np.random.default_rng(config.SEED)
    for _ in range(trials):
        model = RandomHMM(rng)
        observations = list(rng.integers(0, 4, size=4))
        best = max(joint_log_probability(model, observations, path)
                   for path in itertools.product(range(3), repeat=4))
        tags, score, *_ = viterbi(model, observations)
        found = joint_log_probability(model, observations, [int(t) for t in tags])
        assert np.isclose(score, best) and np.isclose(found, best)
    print(f"Viterbi agrees with exhaustive search on {trials} random HMMs.")


def choose_worked_sentence(model):
    if config.WORKED_SENTENCE:
        return tokenize(config.WORKED_SENTENCE, set(model.vocab))
    sentences = (load_sentences(config.CORPUS_DIR / "val.tsv")
                 + load_sentences(config.CORPUS_DIR / "train.tsv"))
    for length in (4, 3):
        for sentence in sentences:
            known = not any(model.is_unknown(w) for w, _ in sentence)
            varied = len({t for _, t in sentence}) >= 3
            if len(sentence) == length and known and varied:
                return [w for w, _ in sentence]
    raise ValueError("No suitable sentence found; set WORKED_SENTENCE in config.py")


def hand_trace(model, words):
    """Plain-loop Viterbi, written independently of pos/viterbi.py."""
    tags = model.tags
    count = len(tags)
    columns = [model.encode(w) for w in words]
    V = [[0.0] * count for _ in words]
    bp = [[0] * count for _ in words]
    out = ["WORKED VITERBI EXAMPLE", "Sentence: " + " ".join(words)]

    out.append("\nProbabilities used: pi(t) and B(t, w)")
    used = pd.DataFrame({"pi": model.pi}, index=tags)
    for word, column in zip(words, columns):
        used[f"B({word})"] = model.B[:, column]
    out.append(used.to_string(float_format="{:.4e}".format))
    out.append("\nTransition matrix A (row: previous tag, column: tag)")
    out.append(pd.DataFrame(model.A, index=tags, columns=tags).to_string(float_format="{:.5f}".format))

    out.append("\nInitialisation: V1(t) = log pi(t) + log B(t, w1)")
    for t in range(count):
        V[0][t] = math.log(model.pi[t]) + math.log(model.B[t, columns[0]])
        out.append(f"  {tags[t]:<10} {math.log(model.pi[t]):9.4f} + "
                   f"{math.log(model.B[t, columns[0]]):9.4f} = {V[0][t]:9.4f}")

    for i in range(1, len(words)):
        out.append(f"\nRecursion i={i + 1}, word {words[i]}: "
                   "V_prev(best t') + log A(t'->t) + log B(t, w)")
        for t in range(count):
            candidates = [V[i - 1][p] + math.log(model.A[p, t]) for p in range(count)]
            p = max(range(count), key=candidates.__getitem__)
            emission = math.log(model.B[t, columns[i]])
            V[i][t] = candidates[p] + emission
            bp[i][t] = p
            out.append(f"  {tags[t]:<10} best t'={tags[p]:<10} {V[i - 1][p]:9.4f} + "
                       f"{math.log(model.A[p, t]):9.4f} + {emission:9.4f} = {V[i][t]:9.4f}")

    last = max(range(count), key=V[-1].__getitem__)
    out.append(f"\nTermination: argmax = {tags[last]} (log score {V[-1][last]:.4f})")
    path = [last]
    for i in range(len(words) - 1, 0, -1):
        previous = bp[i][path[0]]
        out.append(f"Backtrack: bp{i + 1}({tags[path[0]]}) = {tags[previous]}")
        path.insert(0, previous)
    return [tags[t] for t in path], np.array(V), bp, out


def worked_example(model):
    words = choose_worked_sentence(model)
    path, V, bp, out = hand_trace(model, words)
    code_path, _, code_V, _ = viterbi(model, words)
    assert path == code_path and np.allclose(V, code_V), "trace and code disagree"

    heads = [f"{i + 1}:{w}" for i, w in enumerate(words)]
    V_table = pd.DataFrame(V.T, index=model.tags, columns=heads)
    bp_table = pd.DataFrame(
        [["-" if i == 0 else model.tags[bp[i][t]] for i in range(len(words))]
         for t in range(len(model.tags))], index=model.tags, columns=heads)
    result = "  ".join(f"{w}/{t}" for w, t in zip(words, path))
    out += ["\nV matrix", V_table.to_string(float_format="{:.4f}".format),
            "\nBackpointer matrix", bp_table.to_string(),
            f"\nOutput: {result}", "The trace matches the output of pos/viterbi.py."]
    save_text("\n".join(out), config.RESULTS_DIR / "task3_worked_example.txt")
    save_csv(V_table, config.RESULTS_DIR / "task3_V_matrix.csv", index=True)
    save_csv(bp_table, config.RESULTS_DIR / "task3_backpointers.csv", index=True)
    print(f"Worked example matches the code: {result}")
    print("Full tables: outputs/results/task3_worked_example.txt")


def tag_examples(model):
    lines = []
    for sentence in config.DECODING_EXAMPLES:
        words = tokenize(sentence, set(model.vocab))
        tags = viterbi(model, words)[0]
        lines.append("  ".join(f"{w}/{t}" + ("[UNK]" if model.is_unknown(w) else "")
                               for w, t in zip(words, tags)))
    text = "\n".join(lines)
    save_text(text, config.RESULTS_DIR / "task3_tagged_examples.txt")
    print("\nTagged examples:\n" + text)


def raw_probability(model, words, tags):
    ids = [model.tags.index(t) for t in tags]
    product = 1.0
    for i, (word, j) in enumerate(zip(words, ids)):
        start_or_transition = model.pi[j] if i == 0 else model.A[ids[i - 1], j]
        product *= start_or_transition * model.B[j, model.encode(word)]
    return product


def underflow_demo(model):
    test = load_sentences(config.CORPUS_DIR / "test.tsv")
    by_len = sorted(test, key=len, reverse=True)
    longest_words = [w for w, _ in by_len[0]]
    tags1, log1, *_ = viterbi(model, longest_words)
    prod1 = raw_probability(model, longest_words, tags1)

    joined_words, used = [], 0
    for s in by_len:
        joined_words += [w for w, _ in s]
        used += 1
        tags2, log2, *_ = viterbi(model, joined_words)
        prod2 = raw_probability(model, joined_words, tags2)
        if prod2 == 0.0:
            break

    text = (f"Single longest test sentence: {len(longest_words)} tokens\n"
            f"  Raw probability product: {prod1}\n"
            f"  Log-space score: {log1:.4f}\n"
            f"Artificial {used}-sentence sequence ({len(joined_words)} tokens, for 0.0 demo):\n"
            f"  Raw probability product: {prod2}\n"
            f"  Log-space score: {log2:.4f}")
    save_text(text, config.RESULTS_DIR / "task3_underflow.txt")
    print("\nUnderflow demonstration:\n" + text)


def main():
    setup_console()
    heading("Task 3: Viterbi decoding")
    model = HMM.load(config.MODEL_DIR)
    check_against_exhaustive_search()
    worked_example(model)
    tag_examples(model)
    underflow_demo(model)


if __name__ == "__main__":
    main()
