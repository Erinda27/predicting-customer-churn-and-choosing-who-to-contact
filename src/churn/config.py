"""Central configuration: paths, random seed, schema and business assumptions.

Business assumptions in this file are *illustrative* placeholders. They are not
measured from real intervention data and must be reviewed before any real use.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

RANDOM_SEED: int = 42

# ---------------------------------------------------------------- paths
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_PATH: Path = DATA_DIR / "raw" / "Churn_Modelling.csv"
SYNTHETIC_DATA_PATH: Path = DATA_DIR / "synthetic" / "churn_synthetic.csv"
PROCESSED_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = PROJECT_ROOT / "models"
MODEL_BUNDLE_PATH: Path = MODELS_DIR / "churn_model.joblib"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

# ---------------------------------------------------------------- churn definition
CHURN_DEFINITION: str = (
    "A customer is counted as churned when Exited == 1, i.e. they had closed their "
    "account or left the bank at the time the dataset snapshot was taken. The dataset "
    "has no explicit observation window, which is a limitation discussed in the README."
)

# ---------------------------------------------------------------- schema
TARGET: str = "Exited"
ID_COLUMNS: tuple[str, ...] = ("RowNumber", "CustomerId", "Surname")
NUMERIC_FEATURES: tuple[str, ...] = (
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "EstimatedSalary",
)
CATEGORICAL_FEATURES: tuple[str, ...] = ("Geography", "Gender")
BINARY_FEATURES: tuple[str, ...] = ("HasCrCard", "IsActiveMember")
FEATURES: tuple[str, ...] = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES
REQUIRED_COLUMNS: tuple[str, ...] = ID_COLUMNS + FEATURES + (TARGET,)

VALID_CATEGORIES: dict[str, tuple[str, ...]] = {
    "Geography": ("France", "Germany", "Spain"),
    "Gender": ("Female", "Male"),
}
# (min, max) plausibility bounds. None means unbounded. Values outside are set to NaN
# and imputed by the pipeline; rows are never dropped for these reasons.
VALID_RANGES: dict[str, tuple[float | None, float | None]] = {
    "CreditScore": (300, 850),
    "Age": (18, 100),
    "Tenure": (0, 10),
    "Balance": (0, None),
    "NumOfProducts": (1, 4),
    "EstimatedSalary": (0, None),
}

# ---------------------------------------------------------------- splitting and tuning
TEST_SIZE: float = 0.20
VAL_SIZE: float = 0.20  # fraction of the full dataset, so 60/20/20 overall
CV_FOLDS: int = 5
SEARCH_ITERATIONS: int = 20
THRESHOLD_GRID_STEP: float = 0.005


@dataclass(frozen=True)
class BusinessAssumptions:
    """Illustrative economics of one retention offer, in GBP.

    offer_cost:     cost of contacting one customer with the retention offer.
    customer_value: value of keeping a customer who would otherwise leave.
    success_rate:   probability the offer keeps a customer who was going to churn.
    """

    offer_cost: float = 50.0
    customer_value: float = 500.0
    success_rate: float = 0.30
    currency: str = "GBP"


DEFAULT_ASSUMPTIONS = BusinessAssumptions()
DEFAULT_THRESHOLD: float = 0.5  # the naive default we compare against
