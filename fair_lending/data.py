"""Download data, define the study population, and construct permitted features."""

from pathlib import Path
import hashlib
import shutil
import tempfile
import urllib.request
import zipfile

import numpy as np
import pandas as pd

DATA_URL = "https://www.kaggle.com/api/v1/datasets/download/jboysen/ny-home-mortgage"
DATA_FILENAME = "ny_hmda_2015.csv"
DEFAULT_DATA_PATH = Path("data/raw") / DATA_FILENAME

# Explicit allowlists prevent accidentally including new outcome-related columns.
BASE_NUMERIC_FEATURES = [
    "applicant_income_000s", "loan_amount_000s", "hud_median_family_income",
    "minority_population", "population", "tract_to_msamd_income",
    "number_of_1_to_4_family_units", "number_of_owner_occupied_units",
]
NUMERIC_FEATURES = BASE_NUMERIC_FEATURES + ["loan_to_income", "loan_to_area_income"]
CATEGORICAL_FEATURES = [
    "agency_abbr", "county_name", "loan_type", "loan_purpose", "property_type",
    "owner_occupancy", "lien_status", "preapproval",
]
RAW_FEATURES = BASE_NUMERIC_FEATURES + CATEGORICAL_FEATURES
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
PROTECTED_COLUMNS = ["applicant_race_1", "applicant_sex", "applicant_ethnicity"]
EXCLUDED_OUTCOME_FEATURES = [
    "action_taken", "action_taken_name", "purchaser_type", "purchaser_type_name",
    "hoepa_status", "hoepa_status_name", "rate_spread", "edit_status", "edit_status_name",
    "denial_reason_1", "denial_reason_2", "denial_reason_3",
    "denial_reason_name_1", "denial_reason_name_2", "denial_reason_name_3",
]


def resolve_data_path(csv_path=None):
    """Use a supplied CSV or download the public archive into a local cache."""
    if csv_path is not None:
        path = Path(csv_path)
        if not path.is_file():
            raise FileNotFoundError(f"Dataset not found: {path}")
        return path
    if DEFAULT_DATA_PATH.is_file():
        return DEFAULT_DATA_PATH
    DEFAULT_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Only extract the expected member; never extract arbitrary archive paths.
    with tempfile.TemporaryDirectory() as directory:
        archive = Path(directory) / "dataset.zip"
        request = urllib.request.Request(DATA_URL, headers={"User-Agent": "fair-lending-study/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response, archive.open("wb") as dest:
                shutil.copyfileobj(response, dest)
            with zipfile.ZipFile(archive) as zipped:
                members = [name for name in zipped.namelist() if Path(name).name == DATA_FILENAME]
                if len(members) != 1:
                    raise ValueError(f"Expected exactly one {DATA_FILENAME} in dataset archive")
                staging = DEFAULT_DATA_PATH.with_suffix(".csv.part")
                try:
                    with zipped.open(members[0]) as source, staging.open("wb") as dest:
                        shutil.copyfileobj(source, dest)
                    staging.replace(DEFAULT_DATA_PATH)
                finally:
                    staging.unlink(missing_ok=True)
        except (OSError, ValueError, zipfile.BadZipFile) as error:
            raise RuntimeError(
                "Could not download HMDA data. Download the CSV from "
                "https://www.kaggle.com/datasets/jboysen/ny-home-mortgage "
                "and rerun with --data /path/to/ny_hmda_2015.csv"
            ) from error
    return DEFAULT_DATA_PATH


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_features(raw):
    """Perform only row-local transformations; learn nothing from other rows."""
    missing = sorted(set(RAW_FEATURES).difference(raw.columns))
    if missing:
        raise ValueError(f"Missing required feature columns: {', '.join(missing)}")
    features = pd.DataFrame(index=raw.index)
    for column in BASE_NUMERIC_FEATURES:
        values = pd.to_numeric(raw[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        features[column] = values.where(values >= 0)
    income = features["applicant_income_000s"].where(lambda values: values > 0)
    area_income = features["hud_median_family_income"].where(lambda values: values > 0) / 1000
    features["loan_to_income"] = features["loan_amount_000s"] / income
    features["loan_to_area_income"] = features["loan_amount_000s"] / area_income
    for column in CATEGORICAL_FEATURES:
        if column in ("agency_abbr", "county_name"):
            values = raw[column].astype("string").str.strip().replace("", pd.NA)
        else:
            values = pd.to_numeric(raw[column], errors="coerce").astype("Int64").astype("string")
        # sklearn imputers expect np.nan, not pd.NA, for object input.
        features[column] = values.astype(object).where(values.notna(), np.nan)
    return features[FEATURES]


def demographic_groups(raw):
    """Keep sensitive attributes for auditing, outside the predictive features."""
    groups = pd.DataFrame(index=raw.index)
    mappings = {
        "race": ("applicant_race_1", {
            1: "American Indian or Alaska Native", 2: "Asian",
            3: "Black or African American", 4: "Native Hawaiian or Pacific Islander",
            5: "White", 6: "Not reported", 7: "Not applicable",
        }),
        "sex": ("applicant_sex", {1: "Male", 2: "Female", 3: "Not reported", 4: "Not applicable"}),
        "ethnicity": ("applicant_ethnicity", {
            1: "Hispanic or Latino", 2: "Not Hispanic or Latino",
            3: "Not reported", 4: "Not applicable",
        }),
    }
    for group_name, (column, mapping) in mappings.items():
        groups[group_name] = pd.to_numeric(raw[column], errors="coerce").map(mapping).fillna("Not reported")
    income = pd.to_numeric(raw["applicant_income_000s"], errors="coerce")
    income = income.where(income >= 0)
    groups["income_band"] = pd.cut(
        income, [-np.inf, 50, 100, 200, np.inf],
        labels=["Under $50k", "$50k–$100k", "$100k–$200k", "$200k or more"], right=False,
    ).astype(object).fillna("Not reported")
    return groups


def load_study(csv_path):
    required = RAW_FEATURES + PROTECTED_COLUMNS + ["action_taken"]
    raw = pd.read_csv(csv_path, usecols=lambda column: column in required, low_memory=False)
    missing = sorted(set(required).difference(raw.columns))
    if missing:
        raise ValueError(f"Training dataset is missing columns: {', '.join(missing)}")
    action = pd.to_numeric(raw["action_taken"], errors="coerce")
    # Use standard application decisions only. Preapproval-only records (7/8),
    # withdrawals (4), incomplete files (5), and purchases (6) are out of scope.
    included = action.isin([1, 2, 3])
    study = raw.loc[included].copy()
    target = action.loc[included].isin([1, 2]).astype(int).rename("is_approved")
    metadata = {
        "source_url": "https://www.kaggle.com/datasets/jboysen/ny-home-mortgage",
        "csv_sha256": file_sha256(csv_path),
        "raw_rows": int(len(raw)), "study_rows": int(len(study)),
        "excluded_rows": int((~included).sum()),
        "action_counts": {str(int(key)): int(value) for key, value in action.value_counts().items()},
        "approved_rows": int(target.sum()), "denied_rows": int((target == 0).sum()),
        "target_definition": "1: action_taken 1 or 2; 0: action_taken 3; all other codes excluded",
        "missing_feature_counts": {key: int(value) for key, value in study[RAW_FEATURES].isna().sum().items()},
    }
    return prepare_features(study), target, demographic_groups(study), metadata
