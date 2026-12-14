# Amharic Part-of-Speech Tagger (First-Order HMM + Viterbi)

## A. Project Overview
A supervised, first-order Hidden Markov Model (HMM) part-of-speech (POS) tagger for Amharic, trained on the annotated **WIC (Walta Information Center)** corpus, decoded from scratch in log space using the **Viterbi** algorithm, and applied to the unannotated **GPAC (General-Purpose Amharic Corpus)**.

## B. Project Structure
```text
amharic_pos_tagger/
├── README.md
├── .gitignore
├── requirements.txt
├── config.py                  # All paths, seeds, and hyperparameters
├── run_all.py                 # One-command full pipeline
├── tagger.py                  # CLI / --file / --gui tagger
├── data/
│   ├── wic.vert.gz            # Raw WIC vertical corpus
│   └── gpac/                  # Raw GPAC text
├── pos/                       # Core reusable modules (NumPy-only HMM & Viterbi)
│   ├── preprocess.py          # WIC parsing, article split, raw-text tokeniser
│   ├── hmm.py                 # Counting, add-alpha smoothing, unknown classes, save/load
│   ├── viterbi.py             # Log-space Viterbi (initialisation, recursion, termination, backtracking)
│   ├── tagging.py             # Raw text -> tokens -> Viterbi -> tagged output
│   ├── evaluate.py            # Metrics and most-frequent-tag baseline
│   ├── gpac.py                # GPAC reading, eligibility filtering, reservoir sampling
│   └── utils.py               # File I/O and heatmap helpers
├── tasks/                     # One script per assignment task (Tasks 1–7)
└── outputs/
    ├── corpus/                # train.tsv, val.tsv, test.tsv, split_article_ids.json
    ├── model/                 # params.npz, meta.json
    ├── results/               # Task 1–5 & 7 tables, plots, worked example, reports
    └── gpac/
        ├── application/       # gpac_auto_tagged.tsv, gpac_unknown_words.txt
        └── evaluation/        # gpac_manual_template.tsv (and scores once annotated)
```

## C. Requirements and Installation
- **Python**: 3.9+
- **External libraries** (`requirements.txt`): `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn` (metrics only).

### 1. Clone & Set Up Environment

**Windows (PowerShell)**:
```powershell
git clone https://github.com/MekdelawitGebre/amharic-pos-tagger.git
cd amharic-pos-tagger
python -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Linux / macOS**:
```bash
git clone https://github.com/MekdelawitGebre/amharic-pos-tagger.git
cd amharic-pos-tagger
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Download & Place Required Datasets
If `data/wic.vert.gz` or `data/gpac/gpac.txt` are not included in your clone (e.g., `gpac.txt` is ~1 GB and excluded from Git), download both corpora and place them in the exact paths below:

```text
amharic-pos-tagger/
└── data/
    ├── wic.vert.gz            # Raw WIC vertical corpus
    └── gpac/
        └── gpac.txt           # Raw GPAC plain-text corpus
```

**Windows (PowerShell)**:
```powershell
New-Item -ItemType Directory -Force -Path data\gpac
# Place your downloaded wic.vert.gz into data\wic.vert.gz
# Place your downloaded gpac.txt into data\gpac\gpac.txt
```

**Linux / macOS**:
```bash
mkdir -p data/gpac
# Place your downloaded wic.vert.gz into data/wic.vert.gz
# Place your downloaded gpac.txt into data/gpac/gpac.txt
```

## D. Running the Project
1. **Run the complete pipeline from the raw corpus** (reproduces all automated outputs):
   ```powershell
   .\.venv\Scripts\python.exe run_all.py
   ```
2. **Run individual tasks**:
   ```powershell
   .\.venv\Scripts\python.exe -m tasks.task1_preprocess
   .\.venv\Scripts\python.exe -m tasks.task2_estimate
   .\.venv\Scripts\python.exe -m tasks.task3_viterbi_demo
   .\.venv\Scripts\python.exe -m tasks.task4_tagger_demo
   .\.venv\Scripts\python.exe -m tasks.task5_evaluate
   .\.venv\Scripts\python.exe -m tasks.task6_gpac
   .\.venv\Scripts\python.exe -m tasks.task7_errors
   ```
3. **Use the integrated tagger** (loads `outputs/model/` without retraining):
   ```powershell
   .\.venv\Scripts\python.exe -m tasks.task4_tagger
   .\.venv\Scripts\python.exe -m tasks.task4_tagger "ዛሬ ጠዋት ከባድ ዝናብ ዘነበ ።"
   .\.venv\Scripts\python.exe tagger.py --gui
   .\.venv\Scripts\python.exe tagger.py --file input.txt
   ```

## E. Technical Methodology
- **Preprocessing (Task 1)**: WIC (`wic.vert.gz`) has 3 columns (word, POS tag, transliteration); transliteration is excluded. Sentences are segmented at sentence-final punctuation (`።`, `፧`, `፨`, `?`, `!`, `::`, `፡፡`) and `<title>`/`<dateline>`/`<doc>` boundaries. Original 31-tag WIC tagset is preserved (`TAG_FIXES = {}`). Split **by article** (80/10/10, `SEED = 42`, 0 overlap).
- **HMM Estimation (Task 2)**: $\pi(t)$, $A(t'\to t)$ (within sentences only), and $B(t,w)$ estimated from `train.tsv` only with add-$\alpha$ smoothing. Rare words ($\le k$) map to `<UNK>` or 6 surface-feature classes (`|V| + K = 12,266`). Hyperparameters selected on `val.tsv` only.
- **Viterbi (Task 3)**: Implemented from scratch in log space ($O(n|T|^2)$ time, $O(n|T|)$ memory) with separated initialisation, recursion, backpointers, termination, and backtracking.
- **Evaluation (Task 5)**: Token accuracy (overall, known, unknown), per-tag P/R/F1, macro/weighted F1, row-normalised confusion matrix, and comparison against a most-frequent-tag baseline aligned with the HMM vocabulary.
- **GPAC & Error Analysis (Tasks 6–7)**: Reservoir sample of 500 unique eligible GPAC sentences (4–40 tokens, $\ge 80\%$ Ethiopic/punctuation, `GPAC_SCAN_LIMIT = 200,000`). WIC test errors and smoothing sensitivity analysed in Task 7.

## F. Results
- **Corpus**: 1,065 articles, 8,072 sentences, 200,515 tokens, 33,912 word types, 31 tags (`train`: 852 / 6,450 / 160,153; `val`: 106 / 771 / 19,151; `test`: 107 / 851 / 21,211).
- **Selected hyperparameters (validation)**: `alpha = 0.001`, `k = 1`, `norm = True`, `unk_mode = "classes"` (`|V| = 12,260`, `K = 6`).
- **WIC Test Evaluation**:
  - **HMM + Viterbi**: Accuracy **84.15%** (`0.841450`), Known **89.77%**, Unknown **57.84%**, Macro F1 **0.6190**, Weighted F1 **0.8367**.
  - **Most-frequent-tag baseline**: Accuracy **79.52%** (`0.795248`), Macro F1 **0.5586**.
- **GPAC Application**: 500 sentences, 6,886 tokens, **45.67%** unknown tokens (vs. 17.62% in WIC test).
- **GPAC Manual Evaluation**: 20 sentences, 210 tokens, Accuracy **70.00%**, Macro F1 **0.496**, Cohen's kappa **0.772** (`outputs/gpac/evaluation/gpac_scores.txt`).

## G. Limitations
- Rich Amharic morphology causes high unknown-word rates (17.62% WIC test, 45.67% GPAC).
- Domain shift from WIC news to general GPAC text (e.g., `?`, `(`, `)`, split abbreviations).
- First-order HMM only conditions on the immediately preceding tag.
- Manual GPAC evaluation is pending human annotation.

## H. Reproducibility
Run `.\.venv\Scripts\python.exe run_all.py` (`SEED = 42` in `config.py`). All automated outputs are reproduced deterministically; manual GPAC evaluation requires `data/gpac_manual_gold.tsv`.

## I. Deliverables
- **Task 1**: `outputs/corpus/{train,val,test}.tsv`, `outputs/results/task1_*`
- **Task 2**: `outputs/model/{params.npz,meta.json}`, `outputs/results/task2_*`
- **Task 3**: `pos/viterbi.py`, `outputs/results/task3_*`
- **Task 4**: `tasks/task4_tagger.py`, `tagger.py`, `outputs/results/task4_tagger_demo.txt`
- **Task 5**: `outputs/results/task5_*`
- **Task 6**: `outputs/gpac/application/*`, `outputs/gpac/evaluation/*`
- **Task 7**: `outputs/results/task7_*`
