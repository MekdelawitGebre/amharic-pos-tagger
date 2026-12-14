# Task 1: Preprocessing Logging Improvements

## 1. What Was Improved
- **Transliteration exclusion**: Renamed `extra columns ignored` to `transliteration column excluded` (`200,514`) in [pos/preprocess.py](file:///c:/Users/hp/Downloads/amharic_pos_tagger/amharic_pos_tagger/pos/preprocess.py).
- **Sentence formation label**: Renamed to `sentences formed using final punctuation and title/dateline markup` (`8,072`).
- **Unicode NFC & leading/trailing whitespace**: Explicitly checks and logs `corrected: unicode NFC normalised`, `corrected: leading/trailing whitespace removed from token`, and `corrected: leading/trailing whitespace removed from tag` only when a value actually changes.
- **Detailed correction traceability**: Added `details` tracking in `parse_vertical()` and saved [outputs/results/task1_correction_details.csv](file:///c:/Users/hp/Downloads/amharic_pos_tagger/amharic_pos_tagger/outputs/results/task1_correction_details.csv) with `original`, `corrected`, `reason`, and `type` for all 5,441 nontrivial corrections (`5,439` internal token whitespace -> `_`, `1` internal tag whitespace removed, `1` end-punctuation invalid tag -> `PUNC`).

## 2. Transformations Checked That Did Not Occur in WIC
- `corrected: unicode NFC normalised`: `0` (all WIC tokens were already NFC).
- `corrected: leading/trailing whitespace removed from token/tag`: `0`.
- `normalised: two word-separators to full stop`: `0`.
- `fixed: tag mapping applied`: `0` (`TAG_FIXES = {}`).

## 3. Validation Results
- **Corpus statistics**: 100% unchanged (`1,065` articles, `8,072` sentences, `200,515` tokens, `33,912` word types, `31` tags; `train=852`, `val=106`, `test=107`, `overlap=0`).
- **Unit tests**: `audit/test_task1.py` (2/2 passed).
- **Compliance check**: `audit/verify_task1_compliance.py` (exact match).
