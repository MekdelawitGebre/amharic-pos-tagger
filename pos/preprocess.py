"""Task 1: WIC vertical-format parsing, tokenisation, normalisation, article split."""
import gzip, random, re, unicodedata
from collections import Counter
from pathlib import Path

# Ethiopic letters/marks and numerals (punctuation U+1360-1368 is excluded on purpose)
ETH = r"\u1200-\u135F\u1380-\u139F\u2D80-\u2DDF\uAB00-\uAB2F"
ETH_NUM = r"\u1369-\u137C"
SENT_END = {"።", "፧", "፨", "?", "!", "::", "፡፡"}
MARKUP = re.compile(r"^<(/?)\s*([A-Za-z_][\w:.-]*)[^>]*?(/?)>\s*$")
DOC_TAGS = {"doc", "document", "article", "text"}
SENT_TAGS = {"s", "sentence"}
BLOCK_TAGS = {"title", "dateline"}           # a sentence never crosses these
VALID_TAG = re.compile(r"[A-Z]+")            # WIC tags are capital letters


def open_text(path):
    """Open a plain or gzip-compressed UTF-8 file (detected from the magic bytes)."""
    with open(path, "rb") as f:
        gz = f.read(2) == b"\x1f\x8b"
    opener = gzip.open if gz else open
    return opener(path, "rt", encoding="utf-8-sig", errors="replace")


def inspect_vertical(path, n_head=30):
    """Describe the file before any parsing decision is taken (spec 3.1)."""
    head, markup, ncols, distinct = [], Counter(), Counter(), {}
    with open_text(path) as f:
        for i, line in enumerate(f):
            line = line.rstrip("\r\n")
            if i < n_head:
                head.append(line)
            m = MARKUP.match(line) if "\t" not in line else None
            if m:
                markup[("/" if m.group(1) else "") + m.group(2)] += 1
                continue
            cols = line.split("\t")
            ncols[len(cols)] += 1
            for j, c in enumerate(cols):
                s = distinct.setdefault(j, set())
                if len(s) < 5000:
                    s.add(c)
    return {"first_lines": head, "markup_counts": dict(markup),
            "columns_per_token_line": dict(ncols),
            "distinct_values_per_column": {j: len(s) for j, s in distinct.items()}}


def parse_vertical(path, tag_column=1, tag_fixes=None, details=None):
    """Return (articles, log). articles = [[sentence, ...], ...]; sentence = [(word, tag), ...].

    Word order and sentence boundaries of the corpus are preserved. If the file has no
    sentence markup, a sentence ends at Amharic/Latin sentence-final punctuation.
    """
    tag_fixes = tag_fixes or {}
    info = inspect_vertical(path, 0)
    names = {k.lstrip("/").lower() for k in info["markup_counts"]}
    has_s = bool(names & SENT_TAGS)
    if not names & DOC_TAGS:
        raise ValueError(f"No article markup found (markup seen: {info['markup_counts']}). "
                         "Add the article tag name to DOC_TAGS in preprocess.py.")
    log = Counter()
    articles, article, sent = [], [], []

    def record(orig, corr, reason, kind):
        if details is not None:
            details.append({"original": orig, "corrected": corr, "reason": reason, "type": kind})

    def end_sentence():
        nonlocal sent
        if sent:
            article.append(sent)
        sent = []

    def end_article():
        nonlocal article
        end_sentence()
        if article:
            articles.append(article)
        article = []

    with open_text(path) as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line.strip():
                log["blank lines skipped"] += 1
                continue
            m = MARKUP.match(line) if "\t" not in line else None
            if m:
                name = m.group(2).lower()
                if name in DOC_TAGS:
                    end_article()
                elif name in SENT_TAGS or name in BLOCK_TAGS or (name == "p" and not has_s):
                    end_sentence()
                continue
            cols = line.split("\t")
            if len(cols) <= tag_column:
                log["dropped: missing tag"] += 1
                continue
            raw_word, raw_tag = cols[0], cols[tag_column]
            word_s, tag_s = raw_word.strip(), raw_tag.strip()
            if word_s != raw_word:
                log["corrected: leading/trailing whitespace removed from token"] += 1
            if tag_s != raw_tag:
                log["corrected: leading/trailing whitespace removed from tag"] += 1
            word = unicodedata.normalize("NFC", word_s)
            if word != word_s:
                log["corrected: unicode NFC normalised"] += 1
                record(word_s, word, "Unicode NFC normalization", "unicode_nfc")
            tag = tag_s
            if not word:
                log["dropped: empty token"] += 1
                continue
            if not tag:
                log["dropped: empty tag"] += 1
                continue
            if len(cols) > tag_column + 1:
                log["transliteration column excluded"] += 1
            if re.search(r"\s", word):
                orig_w = word
                word = re.sub(r"\s+", "_", word)
                log["fixed: space inside token replaced by _"] += 1
                record(orig_w, word, "Internal whitespace replaced with _", "token_whitespace")
            if re.search(r"\s", tag):
                orig_t = tag
                tag = re.sub(r"\s+", "", tag)
                log["fixed: space inside tag removed"] += 1
                record(orig_t, tag, "Internal whitespace removed from tag", "tag_whitespace")
            if word == "፡፡":
                word = "።"
                log["normalised: two word-separators to full stop"] += 1
                record("፡፡", "።", "Two word-separators normalised to full stop", "punctuation_norm")
            if tag in tag_fixes:
                orig_t = tag
                tag = tag_fixes[tag]
                log["fixed: tag mapping applied"] += 1
                record(orig_t, tag, "Configured tag mapping applied", "tag_mapping")
            if not VALID_TAG.fullmatch(tag):
                if word in SENT_END:
                    orig_t = tag
                    tag = "PUNC"
                    log["fixed: invalid tag on end punctuation set to PUNC"] += 1
                    record(orig_t, "PUNC", "Invalid tag on end punctuation set to PUNC", "punctuation_tag")
                else:
                    log["dropped: invalid tag"] += 1
                    continue
            sent.append((word, tag))
            if not has_s and word in SENT_END:
                end_sentence()
    end_article()
    if has_s:
        log["sentences formed using markup"] = sum(map(len, articles))
    else:
        log["sentences formed using final punctuation and title/dateline markup"] = sum(map(len, articles))
    return articles, dict(log)


def split_articles(articles, seed=42, train=0.8, val=0.1):
    """80/10/10 split by ARTICLE, so no article contributes to two subsets."""
    idx = list(range(len(articles)))
    random.Random(seed).shuffle(idx)
    n_tr, n_va = round(train * len(idx)), round(val * len(idx))
    parts = {"train": idx[:n_tr], "val": idx[n_tr:n_tr + n_va], "test": idx[n_tr + n_va:]}
    return {name: [s for i in sorted(ids) for s in articles[i]] for name, ids in parts.items()}, parts


def save_sentences(sentences, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("sentence_id\tword\ttag\n")
        for i, s in enumerate(sentences, 1):
            f.writelines(f"{i}\t{w}\t{t}\n" for w, t in s)


# ---------- character normalisation (kept or rejected on VALIDATION data) ----------
def _homophone_table():
    table = {}
    for src, dst in [(0x1210, 0x1200), (0x1280, 0x1200), (0x1220, 0x1230),
                     (0x12D0, 0x12A0), (0x1340, 0x1338)]:
        for order in range(7):
            table[src + order] = chr(dst + order)
    table[0x1203] = "ሀ"
    table[0x1213] = "ሀ"
    table[0x1283] = "ሀ"
    table[0x12A3] = "አ"
    table[0x12D3] = "አ"
    return table


HOMOPHONES = _homophone_table()


def normalise(word):
    return word.translate(HOMOPHONES)


# ---------- tokeniser for raw Amharic text (same conventions as the corpus) ----------
TOKEN_RE = re.compile(
    rf"\d+(?:[.,:/]\d+)*"                      # 1,250  3.5  12/04
    rf"|[{ETH}]+(?:[./\-][{ETH}]+)*\.?"        # ቤት, ት/ቤት, ዓ.ም.
    rf"|[{ETH_NUM}]+"
    rf"|[A-Za-z]+"
    rf"|\.\.\.|::|\S")


def tokenize(text, vocab=frozenset()):
    """Split raw text into tokens. A chunk already known to the training corpus stays whole."""
    text = unicodedata.normalize("NFC", text).replace("፡፡", "።")
    tokens = []
    for chunk in re.split(r"[\s\u1361]+", text):
        if not chunk:
            continue
        if chunk in vocab:
            tokens.append(chunk)
            continue
        for tok in TOKEN_RE.findall(chunk):
            # a final "." belongs to the word only if the corpus has it that way
            if len(tok) > 1 and tok.endswith(".") and tok != "..." and tok not in vocab:
                tokens.extend([tok[:-1], "."])
            else:
                tokens.append(tok)
    return tokens


def split_sentences(text):
    text = text.replace("፡፡", "።")
    return [s.strip() for s in re.split(r"(?<=[።፧፨?!])\s*|\n+", text) if s.strip()]


def load_sentences(path):
    """Read a file written by save_sentences back into [[(word, tag), ...], ...]."""
    sentences, current_id = [], None
    with open(path, encoding="utf-8") as f:
        next(f)                                   # header
        for line in f:
            sentence_id, word, tag = line.rstrip("\n").split("\t")
            if sentence_id != current_id:
                sentences.append([])
                current_id = sentence_id
            sentences[-1].append((word, tag))
    return sentences