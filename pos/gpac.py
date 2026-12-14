"""Reading, segmenting and sampling raw GPAC text."""
import random
import zipfile

from .preprocess import open_text, split_sentences, tokenize


def read_lines(folder):
    """Yield text lines from every .txt, .gz or .zip file in the folder."""
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.name.startswith(".") or path.name == "PUT_GPAC_HERE.md":
            continue
        if path.suffix.lower() == ".rar":
            raise ValueError(f"Extract {path.name} first; .rar files cannot be read.")
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as archive:
                for name in sorted(archive.namelist()):
                    if not name.endswith("/"):
                        with archive.open(name) as member:
                            for raw in member:
                                yield raw.decode("utf-8", errors="ignore")
        else:
            with open_text(path) as f:
                yield from f


def is_eligible(tokens):
    """4-40 tokens, at least 80% Ethiopic or punctuation."""
    amharic = sum(
        any("\u1200" <= c <= "\u139f" for c in t) or not any(c.isalnum() for c in t)
        for t in tokens)
    return 4 <= len(tokens) <= 40 and amharic / len(tokens) >= 0.8


def sample_sentences(folder, vocab, size, scan_limit, seed):
    """Seeded reservoir sample of unique eligible sentences. Returns (sample, scanned_count)."""
    rng = random.Random(seed)
    sample, seen, scanned = [], set(), 0
    for line in read_lines(folder):
        for sentence in split_sentences(line):
            tokens = tokenize(sentence, vocab)
            key = " ".join(tokens)
            if not is_eligible(tokens) or key in seen:
                continue
            seen.add(key)
            scanned += 1
            if len(sample) < size:
                sample.append(tokens)
            else:
                position = rng.randrange(scanned)
                if position < size:
                    sample[position] = tokens
            if scanned >= scan_limit:
                return sample, scanned
    return sample, scanned
