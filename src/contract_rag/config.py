"""Every setting in one place. Change a value here, then run the evals to see what it did."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"

DATASET_URL = "https://www.kaggle.com/api/v1/datasets/download/konradb/atticus-open-contract-dataset-aok-beta"
CUAD_JSON = RAW / "CUAD_v1" / "CUAD_v1.json"

# Chunking and retrieval. Chosen on the dev contracts, never on the test contracts.
CHUNK_CHARS = 1000            # the embedding model reads about 256 tokens, roughly 1,000 characters
CANDIDATES = 20               # taken from each search before fusion and reranking
TOP_K = 10                    # chunks sent to the language model (about 10,000 characters)
USE_HEADERS = False           # put "contract | section" in front of each chunk: no gain on dev
# Answered on the first page, so the opening chunk is always sent for these (and for free questions)
FRONT_MATTER = {"Document Name", "Parties", "Agreement Date", "Effective Date"}
USE_RERANKER = True
EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# OpenAI
DEFAULT_MODEL = "gpt-6-luna"
PRICE_PER_M = (0.10, 0.50)    # USD per million input, output tokens; check the current price list
MAX_OUTPUT_TOKENS = 3000      # spending guard per call
WORKERS = 6                   # parallel clause calls

# Data split, by contract
DEV_PERCENT, TEST_PERCENT = 10, 20


def env(name, default=None):
    """Read a value from the environment, then from .env."""
    if os.environ.get(name):
        return os.environ[name]
    file = ROOT / ".env"
    for line in file.read_text().splitlines() if file.exists() else []:
        key, sep, value = line.partition("=")
        if sep and key.strip().removeprefix("export ").strip() == name:
            return value.strip().strip("\"'") or default
    return default


def api_key():
    """The OpenAI key, or None while it is still the dummy placeholder."""
    key = env("GPT_API_KEY") or env("OPENAI_API_KEY")
    return None if not key or "dummy" in key else key


def model():
    return env("OPENAI_MODEL", DEFAULT_MODEL)
