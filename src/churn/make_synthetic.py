"""Generate a synthetic dataset with the same schema as the Kaggle churn data.

Used so tests and the demo run without the real file. The relationships are
plausible (older, inactive, German and high-product customers churn more) but the
data is NOT real and must not be used to draw conclusions about any real bank.

Run:  python -m churn.make_synthetic
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from churn import config

SURNAMES = [
    "Hargrave", "Lindqvist", "Okafor", "Moreau", "Tanaka", "Silva", "Brennan",
    "Novak", "Haddad", "Fischer", "Costa", "Ibrahim", "Larsen", "Mendes", "Kowalski",
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate(n: int = 10_000, seed: int = config.RANDOM_SEED, target_rate: float = 0.20) -> pd.DataFrame:
    """Return a synthetic churn table with ``n`` rows and the same columns as the real data."""
    rng = np.random.default_rng(seed)

    geography = rng.choice(["France", "Germany", "Spain"], size=n, p=[0.50, 0.25, 0.25])
    gender = rng.choice(["Female", "Male"], size=n, p=[0.45, 0.55])
    age = np.clip(rng.normal(38.9, 10.5, n), 18, 92).round()
    credit = np.clip(rng.normal(650, 96, n), 350, 850).round()
    tenure = rng.integers(0, 11, n)
    balance = np.where(rng.random(n) < 0.36, 0.0, np.clip(rng.normal(120_000, 30_000, n), 1, None)).round(2)
    products = rng.choice([1, 2, 3, 4], size=n, p=[0.50, 0.46, 0.03, 0.01])
    has_card = rng.binomial(1, 0.70, n)
    active = rng.binomial(1, 0.52, n)
    salary = rng.uniform(11.58, 199_992.48, n).round(2)

    # Latent churn score: a plausible, non-causal generating process for demo purposes.
    score = (
        0.045 * (age - 40)
        + 0.80 * (geography == "Germany")
        - 0.25 * (geography == "Spain")
        + 0.25 * (gender == "Female")
        + 1.10 * np.isin(products, [3, 4])
        - 0.55 * (products == 2)
        - 0.75 * active
        - 0.004 * (credit - 650)
        - 0.10 * has_card
        + 0.6 * ((balance > 0) & (balance > 150_000))
        + rng.normal(0, 0.9, n)
    )
    # Shift the intercept so the overall churn rate is close to ``target_rate``.
    lo, hi = -10.0, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _sigmoid(score + mid).mean() > target_rate:
            hi = mid
        else:
            lo = mid
    prob = _sigmoid(score + (lo + hi) / 2)
    exited = rng.binomial(1, prob)

    surnames = rng.choice(SURNAMES, size=n)
    customer_id = rng.choice(np.arange(15_550_000, 15_999_999), size=n, replace=False)

    df = pd.DataFrame(
        {
            "RowNumber": np.arange(1, n + 1),
            "CustomerId": customer_id,
            "Surname": surnames,
            "CreditScore": credit.astype(int),
            "Geography": geography,
            "Gender": gender,
            "Age": age.astype(int),
            "Tenure": tenure,
            "Balance": balance,
            "NumOfProducts": products,
            "HasCrCard": has_card,
            "IsActiveMember": active,
            "EstimatedSalary": salary,
            "Exited": exited,
        }
    )
    return df


def write_synthetic(path: str | Path = config.SYNTHETIC_DATA_PATH, n: int = 10_000) -> Path:
    """Generate and write the synthetic dataset to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    generate(n=n).to_csv(path, index=False)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a synthetic churn dataset for demos and tests.")
    parser.add_argument("--rows", type=int, default=10_000)
    parser.add_argument("--out", type=Path, default=config.SYNTHETIC_DATA_PATH)
    args = parser.parse_args()
    path = write_synthetic(args.out, n=args.rows)
    print(f"Synthetic dataset written to {path} (NOT real data).")


if __name__ == "__main__":
    main()
