"""Project paths and shared constants, independent of the working directory."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = ROOT / "data" / "dataset" / "Indias_Electricity_Consumption_Dataset.csv"
CLEAN_DATA_PATH = ROOT / "data" / "cleaned_energy.csv"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DATE_COL = "Dates"
TARGET_COL = "Total Consumption"
IMPUTED_COL = "Is Imputed"

MODEL_DIR = ROOT / "models" / "final"
MODEL_FILE = "lstm_energy_final.keras"
SCALER_FILE = "scaler.json"

WINDOW_SIZE = 14
BATCH_SIZE = 32
EPOCHS = 100
PATIENCE = 10
