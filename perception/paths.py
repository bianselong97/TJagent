"""Central path definitions for the perception module."""

from pathlib import Path

PERCEPTION_DIR = Path(__file__).resolve().parent
REPO_ROOT = PERCEPTION_DIR.parent

DATA_DIR = PERCEPTION_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CHECKPOINT_DIR = PERCEPTION_DIR / "checkpoints"
SCHEMA_DIR = PERCEPTION_DIR / "schema"
SHARED_DIR = REPO_ROOT / "shared"

# Raw dataset locations
SDNET_RAW = RAW_DIR / "visual" / "sdnet2018"
KW51_RAW = RAW_DIR / "vibration" / "kw51"
DCASE_FAN_RAW = RAW_DIR / "audio" / "dcase2020_fan"

# Processed outputs
SDNET_INDEX = PROCESSED_DIR / "visual" / "sdnet2018_index.csv"
KW51_MODES = PROCESSED_DIR / "vibration" / "kw51_modes.csv"

SEED = 42
