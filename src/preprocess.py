"""Build data/cleaned_energy.csv from the raw Kaggle file.

Usage: python -m src.preprocess [--input RAW.csv] [--output CLEAN.csv]
"""

import argparse
import hashlib
from pathlib import Path

from src.config import CLEAN_DATA_PATH, DATE_COL, IMPUTED_COL, RAW_DATA_PATH
from src.data import load_raw, regularize_daily

# SHA-256 of the raw file the committed dataset was built from.
RAW_SHA256 = "56049bce536822ff45a5a5dc8b056bd88353c84bf32cdc72848fa73826608563"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=RAW_DATA_PATH)
    parser.add_argument("--output", type=Path, default=CLEAN_DATA_PATH)
    args = parser.parse_args()

    raw = load_raw(args.input)
    if hashlib.sha256(args.input.read_bytes()).hexdigest() != RAW_SHA256:
        print("WARNING: raw file differs from the version used for the committed dataset")

    clean = regularize_daily(raw)
    imputed = clean[IMPUTED_COL]
    gaps = imputed.groupby((~imputed).cumsum()).sum()

    print(f"Raw rows          : {len(raw)}")
    print(f"Daily rows        : {len(clean)}")
    print(f"Period            : {clean[DATE_COL].min().date()} to {clean[DATE_COL].max().date()}")
    print(f"Interpolated days : {imputed.sum()} ({imputed.mean():.1%})")
    print(f"Gaps              : {(gaps > 0).sum()} (longest {gaps.max()} days)")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(args.output, index=False)
    print(f"Saved             : {args.output}")


if __name__ == "__main__":
    main()
