import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("DATA_DIR", ROOT / "data")).resolve()
OUTPUT = Path(os.environ.get("OUTPUT_DIR", ROOT / "runs")).resolve()
MODEL = Path(os.environ.get("MODEL_PATH", ROOT / "models" / "II-Medical-8B")).resolve()
PATIENTS = DATA / "synthetic_patient_benchmark"
