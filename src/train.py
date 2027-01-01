"""Train the LSTM on the training partition with early stopping on validation loss.

Writes to models/candidate by default so the shipped model is never overwritten
by accident. Evaluate the result with: python -m src.evaluate --model-dir models/candidate

Usage: python -m src.train [--seed 42] [--output-dir DIR]
"""

import argparse
from pathlib import Path

from src.config import BATCH_SIZE, EPOCHS, MODEL_FILE, PATIENCE, ROOT, SCALER_FILE, TARGET_COL, WINDOW_SIZE
from src.data import load_clean
from src.model import build_model
from src.sequences import (
    fit_scaler,
    make_sequences,
    save_scaler,
    scale,
    target_indices,
)
from src.split import chronological_split


def train(values, split, window: int = WINDOW_SIZE, seed: int = 42, epochs: int = EPOCHS):
    """Return (model, scaler, history). The test partition is never read."""
    import keras
    import tensorflow as tf

    keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()

    scaler = fit_scaler(values, split)
    scaled = scale(scaler, values[: split.val_end])
    x_train, y_train = make_sequences(scaled, target_indices(0, split.train_end, window), window)
    x_val, y_val = make_sequences(scaled, target_indices(split.train_end, split.val_end, window), window)

    model = build_model(window)
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=BATCH_SIZE,
        callbacks=[
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)
        ],
        verbose=0,
    )
    return model, scaler, history.history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models" / "candidate")
    args = parser.parse_args()

    values = load_clean()[TARGET_COL].to_numpy()
    model, scaler, history = train(values, chronological_split(len(values)), seed=args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save(args.output_dir / MODEL_FILE)
    save_scaler(scaler, args.output_dir / SCALER_FILE)
    print(f"Epochs run: {len(history['loss'])}, best validation loss: {min(history['val_loss']):.6f}")
    print(f"Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
