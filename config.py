"""All paths and settings of the project. Change values here, nowhere else."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ---------- input data ----------
DATA_DIR = ROOT / "data"
WIC_CANDIDATES = [DATA_DIR / "wic.vert.gz", DATA_DIR / "wic.vert"]
GPAC_DIR = DATA_DIR / "gpac"                      # .txt, .gz or .zip files
GPAC_GOLD = DATA_DIR / "gpac_manual_gold.tsv"     # your hand-tagged sentences

# ---------- outputs ----------
OUTPUT_DIR = ROOT / "outputs"
CORPUS_DIR = OUTPUT_DIR / "corpus"
MODEL_DIR = OUTPUT_DIR / "model"
RESULTS_DIR = OUTPUT_DIR / "results"
GPAC_APPLICATION_DIR = OUTPUT_DIR / "gpac" / "application"
GPAC_EVALUATION_DIR = OUTPUT_DIR / "gpac" / "evaluation"

# ---------- preprocessing ----------
SEED = 42
TAG_COLUMN = 1            # column of wic.vert that holds the POS tag (check the Task 1 output)
TAG_FIXES = {}            # e.g. {"Np": "NP"}; every entry must be justified in your report

# ---------- model selection (on validation data only) ----------
ALPHAS = [1.0, 0.1, 0.01, 0.001]
RARE_THRESHOLDS = [1, 2]
NORMALISE_OPTIONS = [False, True]
UNKNOWN_MODES = ["single", "classes"]

# ---------- examples ----------
WORKED_SENTENCE = None    # None picks a 3-4 word sentence from the validation data

DECODING_EXAMPLES = [
    "ኢትዮጵያ በአፍሪካ ትልቅ አገር ናት ።",
    "ሚኒስትሩ ትናንት በአዲስ አበባ መግለጫ ሰጡ ።",
    "ተማሪዎቹ በኳንተምኮምፒዩተር ላይ ጥናት አደረጉ ።",   # contains an unknown word
]

DEMO_SENTENCES = [
    "ዛሬ ጠዋት ከባድ ዝናብ ዘነበ ።",
    "ወንድሜ አዲስ ስልክ ገዛ ።",
    "መንግሥት የትምህርት ጥራትን ለማሻሻል እየሠራ ነው ።",
    "ሐኪሞቹ ለታማሚዎች ነፃ ሕክምና ሰጡ ።",
    "ልጆቹ በሜዳው ላይ ኳስ እየተጫወቱ ነበር ።",
]

# ---------- GPAC ----------
GPAC_SAMPLE_SIZE = 500
GPAC_SCAN_LIMIT = 200_000
GPAC_MANUAL_SENTENCES = 20
