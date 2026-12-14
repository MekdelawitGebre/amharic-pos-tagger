# Task 1: WIC Corpus Preprocessing Decisions

1. **WIC vertical file structure**: One token per tab-separated line, wrapped in `<doc id="...">`, `<title>...</title>`, and `<dateline ... />` XML-like markup. No explicit `<s>` sentence tags exist.
2. **Meaning of each column**:
   - Column 0: Amharic word/token (Ethiopic script, numbers, punctuation, or multiword expression).
   - Column 1: Manual WIC POS tag (31 valid uppercase tags).
   - Column 2: Latin transliteration (present on 200,545 lines; intentionally excluded, not treated as malformed).
3. **Article/document markup**: `<doc>` marks article boundaries (1,065 articles).
4. **Sentence-boundary detection method**: Since WIC has no `<s>` markup, sentences are segmented at sentence-final punctuation (`።`, `፧`, `፨`, `?`, `!`, `::`, `፡፡`) in Column 0 (never using Column 2 transliteration) and at `<title>`, `</title>`, `<dateline>`, and `<doc>` boundaries. Empty sentences are never emitted.
5. **Punctuation handling**: Punctuation tokens are retained with their `PUNC` tag. `፡፡` is normalised to `።`. One end-punctuation token with an invalid tag (`።` with `::` in col 1) is assigned `PUNC`.
6. **POS-tag validation and correction**: `TAG_FIXES = {}` preserves the original 31-tag WIC tagset. `VALID_TAG` (`[A-Z]+`) validates format; 15 non-punctuation rows with numeric/invalid strings in Column 1 are dropped.
7. **Malformed-row handling**: Blank lines are skipped; 31 rows with empty tokens in Column 0 are dropped; 15 rows with invalid tags in Column 1 are dropped; 1 tag with internal whitespace is cleaned.
8. **Unicode normalization**: `unicodedata.normalize("NFC", ...)` is applied to every token (0 tokens changed in WIC).
9. **Token cleaning**: Surrounding whitespace is stripped; internal spaces in 5,439 multiword tokens (e.g. `ስህፈት ቤት`, `6 ሚሊየን 876 ሺ`) are replaced with `_`.
10. **Dataset generation**: Sentence-level TSVs (`sentence_id\tword\ttag`) are written to `outputs/corpus/{train,val,test}.tsv`, preserving token order and sentence boundaries.
11. **Train/validation/test splitting**: Split **by article** (80/10/10, `SEED = 42`) into `train` (852 articles), `val` (106 articles), and `test` (107 articles) with 0 article overlap (`outputs/corpus/split_article_ids.json`).
12. **Known limitations and assumptions**: Sentence boundaries are inferred from punctuation and `<title>`/`<dateline>` markup because WIC lacks `<s>` tags; multiword tokens joined by `_` require matching handling if raw text is re-tokenised later.
