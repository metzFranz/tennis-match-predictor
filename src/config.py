"""Paths and project-wide constants (change them here, not inside the notebooks)."""
from pathlib import Path

# Project root = the folder that contains src/ -> paths work from any notebook or script
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# --- Data paths ---
RAW_DIR        = PROJECT_ROOT / "data" / "raw"
EXTERNAL_DIR   = PROJECT_ROOT / "data" / "external"
PROCESSED_DIR  = PROJECT_ROOT / "data" / "processed"
MODELS_DIR     = PROJECT_ROOT / "models"

WINGSPAN_PATH  = EXTERNAL_DIR / "wingspan.csv"
WEIGHTS_PATH   = EXTERNAL_DIR / "players_to_fill_weight.csv"
CLEAN_DATA_PATH = PROCESSED_DIR / "df_clean.parquet"

# --- Cleaning rules ---
VALID_TOURNEY_LEVELS = ["M", "G", "500", "250", "F"]   # Masters, Slams, 500, 250, ATP Finals
INVALID_RESULTS      = "RET|W/O|DEF"                   # retirements, walkovers, defaults
UNRANKED_RANK        = 3000                            # worse than any ranked player in the data (max ~2100)

# --- Validation ---
SPLIT_DATE   = "2026-01-01"   # train: 2023-2025, validation: 2026
RANDOM_STATE = 1
