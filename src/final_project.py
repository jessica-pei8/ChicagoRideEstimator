"""Reproducible Chicago taxi and TNP trip analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from .geo import MAX_CENTROID_DISTANCE_KM
except ImportError:
    from geo import MAX_CENTROID_DISTANCE_KM


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "reports"
FIGURE_DIR = OUTPUT_DIR / "figures"
MODEL_DIR = ROOT / "models"
SEED = 42
SAMPLE_FRACTION = 0.005
CHUNK_SIZE = 200_000
START_DATE = pd.Timestamp("2025-01-01")
MAX_DURATION_MIN = 240
MAX_SPEED_MPH = 80

SOURCES = {
    "taxi": {
        "files": ["Taxi_Trips.csv"],
        "columns": [
            "Trip ID", "Trip Start Timestamp", "Trip End Timestamp",
            "Trip Seconds", "Trip Miles", "Pickup Community Area",
            "Dropoff Community Area", "Fare", "Tips", "Tolls", "Extras",
            "Trip Total", "Pickup Centroid Latitude", "Pickup Centroid Longitude",
            "Dropoff Centroid Latitude", "Dropoff Centroid Longitude",
        ],
    },
    "tnp": {
        "files": ["TNP_Trips.csv", "TNP_Trips_pt2.csv"],
        "columns": [
            "Trip ID", "Trip Start Timestamp", "Trip End Timestamp",
            "Trip Seconds", "Trip Miles", "Pickup Community Area",
            "Dropoff Community Area", "Fare", "Tip", "Additional Charges",
            "Trip Total", "Shared Trip Match", "Trips Pooled",
            "Percent Time Chicago", "Percent Distance Chicago",
            "Pickup Centroid Latitude", "Pickup Centroid Longitude",
            "Dropoff Centroid Latitude", "Dropoff Centroid Longitude",
        ],
    },
}

NUMERIC_FEATURES = ["distance_mi", "duration_min", "hour", "day_of_week", "month"]
CATEGORICAL_FEATURES = ["pickup_zone", "dropoff_zone"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _number(values: pd.Series) -> pd.Series:
    """Parse numeric and currency-formatted CSV fields."""
    return pd.to_numeric(
        values.astype("string").str.replace(r"[$,]", "", regex=True).str.strip(),
        errors="coerce",
    )


def _as_fraction(values: pd.Series) -> pd.Series:
    """Convert percent strings to proportions while accepting numeric values."""
    return pd.to_numeric(
        values.astype("string").str.replace("%", "", regex=False).str.strip(),
        errors="coerce",
    ) / 100


def load_sample(
    data_dir: Path = DATA_DIR,
    sample_fraction: float = SAMPLE_FRACTION,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read local source CSVs in chunks and take a reproducible sample."""
    if not 0 < sample_fraction <= 1:
        raise ValueError("sample_fraction must be greater than 0 and at most 1")
    rng = np.random.default_rng(seed)
    sample_parts: list[pd.DataFrame] = []
    source_stats: list[dict[str, Any]] = []
    centroid_count_parts: list[pd.DataFrame] = []

    for mode, spec in SOURCES.items():
        mode_parts: list[pd.DataFrame] = []
        total_rows = 0
        rows_since_2025 = 0
        earliest: pd.Timestamp | None = None
        latest: pd.Timestamp | None = None
        for filename in spec["files"]:
            path = data_dir / filename
            if not path.is_file():
                raise FileNotFoundError(f"Required local dataset not found: {path}")
            for chunk in pd.read_csv(
                path,
                usecols=spec["columns"],
                dtype="string",
                chunksize=CHUNK_SIZE,
                low_memory=False,
            ):
                total_rows += len(chunk)
                for area_col, latitude_col, longitude_col in (
                    (
                        "Pickup Community Area",
                        "Pickup Centroid Latitude",
                        "Pickup Centroid Longitude",
                    ),
                    (
                        "Dropoff Community Area",
                        "Dropoff Centroid Latitude",
                        "Dropoff Centroid Longitude",
                    ),
                ):
                    points = chunk[[area_col, latitude_col, longitude_col]].copy()
                    points["community_area"] = points[area_col].astype("string").str.strip()
                    points["latitude"] = pd.to_numeric(points[latitude_col], errors="coerce")
                    points["longitude"] = pd.to_numeric(points[longitude_col], errors="coerce")
                    points = points.loc[
                        points["community_area"].notna()
                        & ~points["community_area"].isin(["", "0", "nan"])
                        & points["latitude"].notna()
                        & points["longitude"].notna(),
                        ["community_area", "latitude", "longitude"],
                    ]
                    if not points.empty:
                        points["latitude"] = points["latitude"].round(6)
                        points["longitude"] = points["longitude"].round(6)
                        centroid_count_parts.append(
                            points.groupby(
                                ["community_area", "latitude", "longitude"],
                                observed=True,
                            )
                            .size()
                            .rename("observations")
                            .reset_index()
                        )
                starts = pd.to_datetime(
                    chunk["Trip Start Timestamp"],
                    format="%m/%d/%Y %I:%M:%S %p",
                    errors="coerce",
                )
                valid_dates = starts.dropna()
                if not valid_dates.empty:
                    chunk_min, chunk_max = valid_dates.min(), valid_dates.max()
                    earliest = chunk_min if earliest is None else min(earliest, chunk_min)
                    latest = chunk_max if latest is None else max(latest, chunk_max)
                in_scope = starts.ge(START_DATE)
                rows_since_2025 += int(in_scope.sum())
                if in_scope.any():
                    part = chunk.loc[in_scope].copy()
                    part["Trip Start Timestamp"] = starts.loc[in_scope]
                    n = max(1, int(round(len(part) * sample_fraction)))
                    if sample_fraction < 1:
                        n = min(n, len(part))
                    sampled = part.sample(
                        n=n, random_state=int(rng.integers(0, 2**32 - 1))
                    )
                    mode_parts.append(sampled)
        if not mode_parts:
            raise ValueError(f"No {mode} records dated {START_DATE.date()} or later")
        mode_sample = pd.concat(mode_parts, ignore_index=True)
        mode_sample = mode_sample.drop_duplicates("Trip ID")
        mode_sample.insert(0, "mode", mode)
        sample_parts.append(mode_sample)
        source_stats.append(
            {
                "mode": mode,
                "source_rows": total_rows,
                "rows_since_2025": rows_since_2025,
                "sample_rows": len(mode_sample),
                "earliest_trip_start": earliest,
                "latest_trip_start": latest,
                "sample_fraction": sample_fraction,
            }
        )
    if not centroid_count_parts:
        raise ValueError("No usable community-area centroid coordinates were found")
    centroids = (
        pd.concat(centroid_count_parts, ignore_index=True)
        .groupby(["community_area", "latitude", "longitude"], observed=True)[
            "observations"
        ]
        .sum()
        .reset_index()
        .sort_values(["community_area", "observations"], ascending=[True, False])
        .reset_index(drop=True)
    )
    return (
        pd.concat(sample_parts, ignore_index=True),
        pd.DataFrame(source_stats),
        centroids,
    )


def standardize_and_clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Standardize taxi/TNP schemas and report mutually exclusive removals."""
    required = [
        "Trip ID", "Trip Start Timestamp", "Trip End Timestamp", "Trip Seconds",
        "Trip Miles", "Pickup Community Area", "Dropoff Community Area",
        "Fare", "Trip Total",
    ]
    frames: list[pd.DataFrame] = []
    quality: list[dict[str, Any]] = []

    for mode in ("taxi", "tnp"):
        source = raw.loc[raw["mode"].eq(mode)].copy()
        input_rows = len(source)
        source = source.drop_duplicates("Trip ID")
        duplicates = input_rows - len(source)

        start = pd.to_datetime(source["Trip Start Timestamp"], errors="coerce")
        end = pd.to_datetime(
            source["Trip End Timestamp"],
            format="%m/%d/%Y %I:%M:%S %p",
            errors="coerce",
        )
        duration_seconds = _number(source["Trip Seconds"])
        distance = _number(source["Trip Miles"])
        fare = _number(source["Fare"])
        tip_col = "Tip" if mode == "tnp" else "Tips"
        tip = _number(source.get(tip_col, pd.Series(index=source.index, dtype="string"))).fillna(0)
        if mode == "tnp":
            extras = _number(source["Additional Charges"]).fillna(0)
        else:
            extras = (
                _number(source["Tolls"]).fillna(0)
                + _number(source["Extras"]).fillna(0)
            )
        total_cost = _number(source["Trip Total"])
        pickup = source["Pickup Community Area"].astype("string").str.strip()
        dropoff = source["Dropoff Community Area"].astype("string").str.strip()

        missing = (
            start.isna() | end.isna() | duration_seconds.isna() | distance.isna()
            | fare.isna() | total_cost.isna() | pickup.isna() | dropoff.isna()
            | pickup.isin(["", "0", "nan"]) | dropoff.isin(["", "0", "nan"])
        )
        missing_count = int(missing.sum())
        keep = ~missing

        seconds = duration_seconds.loc[keep]
        miles = distance.loc[keep]
        fares = fare.loc[keep]
        duration_min = seconds / 60
        speed = miles / (seconds / 3600)
        invalid = (
            seconds.le(0) | miles.le(0) | fares.le(0)
            | duration_min.gt(MAX_DURATION_MIN) | speed.gt(MAX_SPEED_MPH)
        )
        invalid_count = int(invalid.sum())
        keep.loc[invalid.index[invalid]] = False

        if mode == "tnp":
            chicago_time = _as_fraction(source["Percent Time Chicago"])
            chicago_distance = _as_fraction(source["Percent Distance Chicago"])
            outside = (
                chicago_time.isna()
                | chicago_distance.isna()
                | chicago_time.lt(0.8)
                | chicago_distance.lt(0.8)
            )
            outside_count = int((keep & outside).sum())
            keep &= ~outside
        else:
            outside_count = 0

        accepted = source.loc[keep].copy()
        accepted_start = start.loc[keep]
        accepted_seconds = duration_seconds.loc[keep]
        accepted_miles = distance.loc[keep]
        accepted_fare = fare.loc[keep]
        accepted_tip = tip.loc[keep]
        accepted_extras = extras.loc[keep]
        accepted_total = total_cost.loc[keep]
        is_shared = pd.Series(False, index=accepted.index)
        if mode == "tnp":
            match = accepted["Shared Trip Match"].astype("string").str.lower().eq("true")
            pooled = _number(accepted["Trips Pooled"]).fillna(1).gt(1)
            is_shared = (match | pooled).fillna(False)

        clean = pd.DataFrame(
            {
                "mode": mode,
                "trip_start": accepted_start,
                "trip_end": end.loc[keep],
                "duration_min": accepted_seconds / 60,
                "distance_mi": accepted_miles,
                "fare": accepted_fare,
                "tip": accepted_tip,
                "extras": accepted_extras,
                "total_cost": accepted_total,
                "target_cost": accepted_fare + accepted_extras,
                "pickup_zone": pickup.loc[keep].astype(str),
                "dropoff_zone": dropoff.loc[keep].astype(str),
                "is_shared": is_shared.astype(bool),
            },
            index=accepted.index,
        )
        clean["hour"] = clean["trip_start"].dt.hour
        clean["day_of_week"] = clean["trip_start"].dt.day_of_week
        clean["month"] = clean["trip_start"].dt.month
        clean["year"] = clean["trip_start"].dt.year
        clean["cost_per_mile"] = clean["target_cost"] / clean["distance_mi"]
        clean["cost_per_minute"] = clean["target_cost"] / clean["duration_min"]
        clean["average_speed_mph"] = clean["distance_mi"] / (clean["duration_min"] / 60)
        clean["is_weekend"] = clean["day_of_week"].ge(5)
        clean["time_bin"] = pd.cut(
            clean["hour"],
            bins=[-1, 5, 9, 15, 19, 23],
            labels=["overnight", "morning peak", "midday", "evening peak", "night"],
        ).astype("string")

        frames.append(clean.reset_index(drop=True))
        quality.append(
            {
                "mode": mode,
                "rows_in_sample": input_rows,
                "duplicate_ids_removed": duplicates,
                "missing_or_unparseable_removed": missing_count,
                "invalid_distance_duration_fare_removed": invalid_count,
                "outside_chicago_share_removed": outside_count,
                "rows_out": len(clean),
            }
        )
    result = pd.concat(frames, ignore_index=True)
    if result[MODEL_FEATURES].isna().any().any():
        raise AssertionError("Model input columns must not contain null values")
    return result, pd.DataFrame(quality)


def _model_pipeline() -> Pipeline:
    numeric = Pipeline([("scale", StandardScaler())])
    preprocess = ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            (
                "zones",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline(
        [
            ("preprocess", preprocess),
            (
                "regressor",
                HistGradientBoostingRegressor(
                    max_iter=160, learning_rate=0.08, max_leaf_nodes=15,
                    l2_regularization=1.0, random_state=SEED,
                ),
            ),
        ]
    )


def train_models(trips: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Fit per-mode chronological train/validation/test models and intervals."""
    metrics: list[dict[str, Any]] = []
    fitted: dict[str, dict[str, Any]] = {}
    for mode, group in trips.groupby("mode", sort=True):
        group = group.loc[~group["is_shared"]].sort_values("trip_start").reset_index(drop=True)
        if len(group) < 100:
            raise ValueError(f"At least 100 cleaned non-shared {mode} records are required")
        unique_starts = group["trip_start"].drop_duplicates().sort_values().reset_index(drop=True)
        validation_start = unique_starts.iloc[int(len(unique_starts) * 0.6)]
        test_start = unique_starts.iloc[int(len(unique_starts) * 0.8)]
        train = group.loc[group["trip_start"] < validation_start]
        validation = group.loc[
            group["trip_start"].ge(validation_start) & group["trip_start"].lt(test_start)
        ]
        test = group.loc[group["trip_start"].ge(test_start)]
        if train.empty or validation.empty or test.empty:
            raise ValueError(f"Chronological split produced an empty partition for {mode}")
        X_train = train[MODEL_FEATURES]
        X_validation = validation[MODEL_FEATURES]
        X_test = test[MODEL_FEATURES]
        y_train = train["target_cost"]
        y_validation = validation["target_cost"]
        y_test = test["target_cost"]

        baseline = LinearRegression().fit(train[NUMERIC_FEATURES[:2]], y_train)
        baseline_validation = baseline.predict(validation[NUMERIC_FEATURES[:2]])
        baseline_pred = baseline.predict(test[NUMERIC_FEATURES[:2]])
        model = _model_pipeline().fit(X_train, y_train)
        model_validation = model.predict(X_validation)
        model_prediction = model.predict(X_test)
        validation_mae = {
            "linear baseline": mean_absolute_error(y_validation, baseline_validation),
            "gradient boosting": mean_absolute_error(y_validation, model_validation),
        }
        selected_name = min(validation_mae, key=validation_mae.get)
        predictions = {
            "linear baseline": baseline_pred,
            "gradient boosting": model_prediction,
        }
        validation_predictions = {
            "linear baseline": baseline_validation,
            "gradient boosting": model_validation,
        }
        selected_prediction = predictions[selected_name]
        selected_validation = validation_predictions[selected_name]
        selected_validation_residuals = y_validation.to_numpy() - selected_validation
        low_residual, high_residual = np.quantile(
            selected_validation_residuals, [0.1, 0.9]
        )
        selected_residuals = y_test.to_numpy() - selected_prediction
        mape = np.mean(
            np.abs(selected_residuals) / np.maximum(np.abs(y_test.to_numpy()), 1)
        )
        interval_low = np.maximum(0, selected_prediction + low_residual)
        interval_high = np.maximum(0, selected_prediction + high_residual)
        calibration_rows = min(2_000, len(test))
        importance_sample = test.sample(n=calibration_rows, random_state=SEED)
        importance = permutation_importance(
            model,
            importance_sample[MODEL_FEATURES],
            importance_sample["target_cost"],
            scoring="neg_mean_absolute_error",
            n_repeats=2,
            random_state=SEED,
        )
        for name, predicted in predictions.items():
            errors = y_test.to_numpy() - predicted
            validation_residuals = (
                y_validation.to_numpy() - validation_predictions[name]
            )
            model_low_residual, model_high_residual = np.quantile(
                validation_residuals, [0.1, 0.9]
            )
            model_interval_low = np.maximum(0, predicted + model_low_residual)
            model_interval_high = np.maximum(0, predicted + model_high_residual)
            metrics.append(
                {
                    "mode": mode,
                    "model": name,
                    "selected_for_estimates": name == selected_name,
                    "validation_mae_dollars": validation_mae[name],
                    "train_rows": len(train),
                    "validation_rows": len(validation),
                    "test_rows": len(test),
                    "test_start": test["trip_start"].min(),
                    "test_end": test["trip_start"].max(),
                    "mae_dollars": mean_absolute_error(y_test, predicted),
                    "rmse_dollars": mean_squared_error(y_test, predicted) ** 0.5,
                    "mape": np.mean(np.abs(errors) / np.maximum(np.abs(y_test.to_numpy()), 1)),
                    "interval_coverage_10_90": (
                        float(((y_test.to_numpy() >= model_interval_low)
                               & (y_test.to_numpy() <= model_interval_high)).mean())
                    ),
                }
            )
        distance_bands = pd.cut(
            test["distance_mi"], bins=[0, 3, 10, np.inf],
            labels=["short (0-3 mi)", "medium (3-10 mi)", "long (10+ mi)"],
            include_lowest=True,
        )
        for band in distance_bands.dropna().unique():
            band_mask = distance_bands.eq(band).to_numpy()
            band_actual = y_test.to_numpy()[band_mask]
            band_predicted = selected_prediction[band_mask]
            band_error = band_actual - band_predicted
            metrics.append(
                {
                    "mode": mode,
                    "model": f"{selected_name} | {band}",
                    "selected_for_estimates": True,
                    "validation_mae_dollars": validation_mae[selected_name],
                    "train_rows": len(train),
                    "validation_rows": len(validation),
                    "test_rows": int(band_mask.sum()),
                    "test_start": test.loc[band_mask, "trip_start"].min(),
                    "test_end": test.loc[band_mask, "trip_start"].max(),
                    "mae_dollars": mean_absolute_error(band_actual, band_predicted),
                    "rmse_dollars": mean_squared_error(band_actual, band_predicted) ** 0.5,
                    "mape": np.mean(np.abs(band_error) / np.maximum(np.abs(band_actual), 1)),
                    "interval_coverage_10_90": float(
                        ((band_actual >= interval_low[band_mask])
                         & (band_actual <= interval_high[band_mask])).mean()
                    ),
                }
            )
        fitted[mode] = {
            "model": model,
            "baseline": baseline,
            "selected_model": selected_name,
            "residual_quantiles": (float(low_residual), float(high_residual)),
            "features": MODEL_FEATURES,
            "training_start": train["trip_start"].min(),
            "training_end": train["trip_start"].max(),
            "calibration_start": validation["trip_start"].min(),
            "calibration_end": validation["trip_start"].max(),
            "validation_test_start": test["trip_start"].min(),
            "validation_test_end": test["trip_start"].max(),
            "test_mape": float(mape),
            "feature_importance": {
                feature: float(value)
                for feature, value in zip(MODEL_FEATURES, importance.importances_mean)
            },
        }
    return pd.DataFrame(metrics), fitted


def estimate_cost(
    models: dict[str, dict[str, Any]],
    mode: str,
    distance_mi: float,
    duration_min: float,
    start_time: str | pd.Timestamp,
    pickup_zone: str | int,
    dropoff_zone: str | int,
) -> dict[str, float]:
    """Return a cost estimate and empirical 10th-90th residual interval."""
    normalized_mode = mode.lower()
    if normalized_mode not in models:
        raise ValueError("mode must be 'taxi' or 'tnp'")
    if not np.isfinite(distance_mi) or not np.isfinite(duration_min):
        raise ValueError("distance_mi and duration_min must be finite")
    if distance_mi <= 0 or duration_min <= 0:
        raise ValueError("distance_mi and duration_min must be positive")
    when = pd.Timestamp(start_time)
    row = pd.DataFrame(
        [
            {
                "distance_mi": float(distance_mi),
                "duration_min": float(duration_min),
                "hour": when.hour,
                "day_of_week": when.day_of_week,
                "month": when.month,
                "pickup_zone": str(pickup_zone),
                "dropoff_zone": str(dropoff_zone),
            }
        ]
    )
    fitted = models[normalized_mode]
    if fitted.get("selected_model", "gradient boosting") == "linear baseline":
        prediction = fitted["baseline"].predict(row[NUMERIC_FEATURES[:2]])
    else:
        prediction = fitted["model"].predict(row[MODEL_FEATURES])
    point = max(0.0, float(prediction[0]))
    low_residual, high_residual = fitted["residual_quantiles"]
    return {
        "estimate": point,
        "low": max(0.0, point + low_residual),
        "high": max(0.0, point + high_residual),
    }


def create_analysis(trips: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    """Save reproducible summary tables and figures."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    monthly = (
        trips.assign(month_start=trips["trip_start"].dt.to_period("M").dt.to_timestamp())
        .groupby(["month_start", "mode"], observed=True)
        .size().rename("sample_trips").reset_index()
    )
    monthly["mode_share"] = monthly["sample_trips"] / monthly.groupby(
        "month_start"
    )["sample_trips"].transform("sum")
    shared_coverage_start = (
        trips.groupby("mode")["trip_start"].min().max().to_period("M").to_timestamp()
    )
    monthly.loc[monthly["month_start"] < shared_coverage_start, "mode_share"] = np.nan
    monthly.to_csv(OUTPUT_DIR / "monthly_sample_counts.csv", index=False)
    trips.groupby(["mode", "year"], observed=True).size().rename(
        "sample_trips"
    ).reset_index().to_csv(OUTPUT_DIR / "trips_by_mode_year.csv", index=False)
    trips.groupby(["mode", "day_of_week"], observed=True).agg(
        sample_size=("target_cost", "size"),
        median_cost=("target_cost", "median"),
        mean_cost=("target_cost", "mean"),
        median_cost_per_mile=("cost_per_mile", "median"),
    ).reset_index().to_csv(OUTPUT_DIR / "weekday_summary.csv", index=False)
    trips.groupby(["mode", "time_bin"], observed=True).agg(
        sample_size=("target_cost", "size"),
        median_cost=("target_cost", "median"),
        mean_cost=("target_cost", "mean"),
        median_cost_per_mile=("cost_per_mile", "median"),
    ).reset_index().to_csv(OUTPUT_DIR / "time_bin_summary.csv", index=False)
    trips[NUMERIC_FEATURES + ["target_cost"]].corr().to_csv(
        OUTPUT_DIR / "correlations.csv"
    )
    summary = trips.groupby("mode").agg(
        trips=("target_cost", "size"),
        median_fare_plus_mandatory_charges=("target_cost", "median"),
        mean_fare_plus_mandatory_charges=("target_cost", "mean"),
        median_total_including_tips=("total_cost", "median"),
        mean_total_including_tips=("total_cost", "mean"),
        median_distance_mi=("distance_mi", "median"),
        median_duration_min=("duration_min", "median"),
        median_cost_per_mile=("cost_per_mile", "median"),
        mean_cost_per_mile=("cost_per_mile", "mean"),
        median_cost_per_minute=("cost_per_minute", "median"),
        mean_cost_per_minute=("cost_per_minute", "mean"),
    ).reset_index()
    summary.to_csv(OUTPUT_DIR / "mode_summary.csv", index=False)
    metrics.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    mode_sizes = trips.groupby("mode").size()
    for mode, group in monthly.groupby("mode"):
        axes[0].plot(
            group["month_start"],
            group["sample_trips"],
            marker="o",
            label=f"{mode} (n={mode_sizes[mode]:,})",
        )
    axes[0].set(title="Sampled trips by month", xlabel="Trip start month", ylabel="Sampled trips")
    axes[0].legend(title="Mode")
    for mode, group in trips.groupby("mode"):
        axes[1].scatter(
            group["distance_mi"],
            group["target_cost"],
            s=5,
            alpha=0.15,
            label=f"{mode} (n={len(group):,})",
        )
    axes[1].set(
        title="Fare plus mandatory charges vs distance",
        xlabel="Trip distance (miles)", ylabel="Observed cost ($)",
        xlim=(0, trips["distance_mi"].quantile(0.99)),
        ylim=(0, trips["target_cost"].quantile(0.99)),
    )
    axes[1].legend(title="Mode")
    for mode, group in trips.groupby("mode"):
        axes[2].scatter(
            group["duration_min"],
            group["target_cost"],
            s=5,
            alpha=0.15,
            label=f"{mode} (n={len(group):,})",
        )
    axes[2].set(
        title="Fare plus mandatory charges vs duration",
        xlabel="Trip duration (minutes)",
        ylabel="Observed cost ($)",
        xlim=(0, trips["duration_min"].quantile(0.99)),
        ylim=(0, trips["target_cost"].quantile(0.99)),
    )
    axes[2].legend(title="Mode")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "monthly_and_distance.png", dpi=160)
    plt.close(fig)

    monthly_share = monthly.pivot(
        index="month_start", columns="mode", values="mode_share"
    )
    overlap_sample_size = int(
        monthly.loc[monthly["month_start"] >= shared_coverage_start, "sample_trips"].sum()
    )
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for mode in monthly_share.columns:
        ax.plot(monthly_share.index, monthly_share[mode], marker="o", label=mode)
    ax.set(
        title=f"Mode share in overlapping source period (n={overlap_sample_size:,})",
        xlabel="Trip start month",
        ylabel="Share of sampled trips",
        ylim=(0, 1),
    )
    ax.legend(title="Mode")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "monthly_mode_share.png", dpi=160)
    plt.close(fig)

    hour_summary = trips.groupby(["hour", "mode"], observed=True).agg(
        median_cost=("target_cost", "median"),
        median_cost_per_mile=("cost_per_mile", "median"),
        sample_size=("target_cost", "size"),
    ).reset_index()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for mode, group in hour_summary.groupby("mode"):
        ax.plot(
            group["hour"],
            group["median_cost_per_mile"],
            marker="o",
            label=f"{mode} (n={int(group['sample_size'].sum()):,})",
        )
    ax.set(
        title="Median cost per mile by pickup hour",
        xlabel="Hour of day",
        ylabel="Median fare plus mandatory charges ($/mi)",
    )
    ax.legend(title="Mode")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "median_cost_by_hour.png", dpi=160)
    plt.close(fig)
    hour_summary.to_csv(OUTPUT_DIR / "hour_summary.csv", index=False)

    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    weekday = trips.assign(
        weekday_name=trips["trip_start"].dt.day_name()
    ).groupby(["weekday_name", "mode"], observed=True).agg(
        sample_size=("target_cost", "size"),
        median_cost_per_mile=("cost_per_mile", "median"),
    ).reset_index()
    weekday["weekday_name"] = pd.Categorical(
        weekday["weekday_name"], categories=weekday_order, ordered=True
    )
    weekday = weekday.sort_values("weekday_name")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for mode, group in weekday.groupby("mode"):
        ax.plot(
            group["weekday_name"].astype(str),
            group["median_cost_per_mile"],
            marker="o",
            label=f"{mode} (n={int(group['sample_size'].sum()):,})",
        )
    ax.set(
        title="Median cost per mile by weekday",
        xlabel="Day of week",
        ylabel="Median fare plus mandatory charges ($/mi)",
    )
    ax.legend(title="Mode")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "cost_per_mile_by_weekday.png", dpi=160)
    plt.close(fig)
    weekday.to_csv(OUTPUT_DIR / "weekday_summary.csv", index=False)

    bin_order = ["overnight", "morning peak", "midday", "evening peak", "night"]
    fig, ax = plt.subplots(figsize=(10, 5))
    positions: list[int] = []
    labels: list[str] = []
    samples: list[np.ndarray] = []
    for mode_index, mode in enumerate(("taxi", "tnp")):
        for bin_index, time_bin in enumerate(bin_order):
            values = trips.loc[
                trips["mode"].eq(mode) & trips["time_bin"].eq(time_bin),
                "cost_per_mile",
            ]
            if not values.empty:
                positions.append(bin_index * 3 + mode_index + 1)
                labels.append(f"{time_bin}\n{mode}")
                samples.append(values.to_numpy())
    ax.boxplot(samples, positions=positions, showfliers=False)
    ax.set(
        title="Cost per mile by time-of-day bin (outliers hidden)",
        xlabel="Time bin and mode",
        ylabel="Fare plus mandatory charges per mile ($/mi)",
    )
    ax.set_xticks(positions, labels, rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "cost_per_mile_by_time_bin.png", dpi=160)
    plt.close(fig)

    route_summary = trips.groupby(
        ["pickup_zone", "dropoff_zone", "mode"], observed=True
    ).agg(sample_size=("target_cost", "size"), median_cost=("target_cost", "median")).reset_index()
    route_summary = route_summary.sort_values("sample_size", ascending=False).head(20)
    route_summary.to_csv(OUTPUT_DIR / "busiest_routes.csv", index=False)
    zone_summary = trips.groupby(["pickup_zone", "mode"], observed=True).agg(
        sample_size=("target_cost", "size"),
        median_cost_per_mile=("cost_per_mile", "median"),
    ).reset_index()
    zone_summary = zone_summary.sort_values("sample_size", ascending=False).head(20)
    zone_summary.to_csv(OUTPUT_DIR / "pickup_zone_costs.csv", index=False)
    fig, ax = plt.subplots(figsize=(11, 5))
    zone_summary["label"] = [
        f"{zone} / {mode} (n={count:,})"
        for zone, mode, count in zip(
            zone_summary["pickup_zone"], zone_summary["mode"], zone_summary["sample_size"]
        )
    ]
    ax.bar(
        zone_summary["label"],
        zone_summary["median_cost_per_mile"],
        color=["#4267a6" if mode == "taxi" else "#d97736" for mode in zone_summary["mode"]],
    )
    ax.set(
        title="Median cost per mile for the most-sampled pickup zones",
        xlabel="Pickup community area / mode",
        ylabel="Median fare plus mandatory charges ($/mi)",
    )
    ax.tick_params(axis="x", labelrotation=60)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "pickup_zone_costs.png", dpi=160)
    plt.close(fig)
    return summary


def create_centroid_analysis(centroids: pd.DataFrame) -> pd.DataFrame:
    """Write a lookup and inspect the coverage of observed centroid coordinates."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    for area, group in centroids.groupby("community_area", sort=True):
        dominant = group.loc[group["observations"].idxmax()]
        summary_rows.append(
            {
                "community_area": area,
                "observed_centroid_pairs": len(group),
                "coordinate_observations": int(group["observations"].sum()),
                "dominant_latitude": dominant["latitude"],
                "dominant_longitude": dominant["longitude"],
                "dominant_pair_observations": int(dominant["observations"]),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT_DIR / "community_area_centroid_summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 8))
    for index, (area, group) in enumerate(centroids.groupby("community_area", sort=True)):
        sizes = 14 + np.log1p(group["observations"].to_numpy()) * 4
        ax.scatter(
            group["longitude"],
            group["latitude"],
            s=sizes,
            alpha=0.65,
            label=f"Area {area}",
        )
        dominant = group.loc[group["observations"].idxmax()]
        ax.annotate(
            str(area),
            (dominant["longitude"], dominant["latitude"]),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=8,
        )
    ax.set(
        title=(
            f"Observed trip centroid coordinates: {centroids['community_area'].nunique()} "
            f"community areas, {len(centroids)} coordinate pairs"
        ),
        xlabel="Longitude",
        ylabel="Latitude",
    )
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(title="Community area", loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "observed_trip_centroids.png", dpi=160)
    plt.close(fig)

    report_lines = [
        "# Local centroid coverage",
        "",
        f"The source CSVs contain {len(centroids)} distinct observed coordinate pairs "
        f"across {centroids['community_area'].nunique()} community-area IDs.",
        "The assignment helper selects the nearest observed point using great-circle distance "
        f"and rejects matches farther than {MAX_CENTROID_DISTANCE_KM:g} km.",
        "This is an approximation based on the trip files, not a community-area boundary lookup. "
        "Addresses outside the represented area IDs or farther than the threshold are rejected.",
        "",
        summary.to_string(index=False),
    ]
    (OUTPUT_DIR / "centroid_analysis.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )
    return summary


def run_pipeline(sample_fraction: float = SAMPLE_FRACTION) -> None:
    raw_sample, source_stats, centroids = load_sample(sample_fraction=sample_fraction)
    trips, quality = standardize_and_clean(raw_sample)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "processed").mkdir(parents=True, exist_ok=True)
    centroids.to_csv(DATA_DIR / "processed" / "community_area_centroids.csv", index=False)
    create_centroid_analysis(centroids)
    source_stats.to_csv(OUTPUT_DIR / "source_data_summary.csv", index=False)
    quality.to_csv(OUTPUT_DIR / "data_quality.csv", index=False)
    try:
        trips.to_parquet(DATA_DIR / "processed" / "trips.parquet", index=False)
    except ImportError as exc:
        raise RuntimeError(
            "Saving Parquet requires pyarrow or fastparquet. Install requirements.txt."
        ) from exc
    metrics, fitted = train_models(trips)
    joblib.dump(fitted, MODEL_DIR / "cost_models.joblib")
    summary = create_analysis(trips, metrics)
    metrics_for_json = metrics.copy()
    numeric_columns = metrics_for_json.select_dtypes(include="number").columns
    metrics_for_json[numeric_columns] = metrics_for_json[numeric_columns].round(4)
    (MODEL_DIR / "model_card.json").write_text(
        json.dumps(
            {
                "target": "fare plus mandatory charges; tips excluded",
                "features": MODEL_FEATURES,
                "sample_fraction": sample_fraction,
                "training_periods": {
                    mode: {
                        "train_start": str(result["training_start"]),
                        "train_end": str(result["training_end"]),
                        "calibration_start": str(result["calibration_start"]),
                        "calibration_end": str(result["calibration_end"]),
                        "test_start": str(result["validation_test_start"]),
                        "test_end": str(result["validation_test_end"]),
                        "selected_model": result["selected_model"],
                    }
                    for mode, result in fitted.items()
                },
                "metrics": metrics_for_json.to_dict(orient="records"),
                "limitations": [
                    "Estimates reflect historical data, not live quotes or surge prices.",
                    "The cost model uses community-area IDs; address matching is a separate approximate web-app step.",
                    "Transit routing and fares are unavailable until a verified OTP/GTFS service is configured.",
                ],
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    period_start = trips["trip_start"].min().date()
    period_end = trips["trip_start"].max().date()
    shared_coverage_start = (
        trips.groupby("mode")["trip_start"].min().max().to_period("M").to_timestamp()
    )
    summary_by_mode = summary.set_index("mode")
    source_by_mode = source_stats.set_index("mode")
    sample_monthly = (
        trips.assign(month_start=trips["trip_start"].dt.to_period("M").dt.to_timestamp())
        .groupby(["mode", "month_start"], observed=True).size()
    )
    month_findings = []
    for mode in ("taxi", "tnp"):
        counts = sample_monthly.loc[mode]
        peak_month = counts.idxmax()
        month_findings.append(
            f"- {mode.upper() if mode == 'tnp' else mode.title()} has sampled trips in "
            f"{len(counts)} months; its largest sample month is {peak_month:%Y-%m} "
            f"({int(counts.max()):,} trips). These are sample counts, not full-system volumes."
        )
    hour_summary = pd.read_csv(OUTPUT_DIR / "hour_summary.csv")
    hour_findings = []
    for mode, group in hour_summary.groupby("mode"):
        low_hour = group.loc[group["median_cost_per_mile"].idxmin()]
        high_hour = group.loc[group["median_cost_per_mile"].idxmax()]
        hour_findings.append(
            f"- {mode.upper() if mode == 'tnp' else mode.title()} median cost per mile ranges "
            f"from ${low_hour['median_cost_per_mile']:.2f}/mi at hour {int(low_hour['hour'])} "
            f"(n={int(low_hour['sample_size']):,}) to "
            f"${high_hour['median_cost_per_mile']:.2f}/mi at hour {int(high_hour['hour'])} "
            f"(n={int(high_hour['sample_size']):,}) in this sample."
        )
    busiest_route = pd.read_csv(OUTPUT_DIR / "busiest_routes.csv").iloc[0]
    report_lines = [
        "# Final project: Chicago taxi vs TNP",
        "",
        "All figures and metrics below are generated from the local trip CSVs by `src/final_project.py`.",
        f"The analysis uses a deterministic chunk-stratified {sample_fraction:.2%} sample.",
        "Rows are reported as sampled counts and must not be interpreted as population totals.",
        f"The cleaned sample covers {period_start} through {period_end}; this is a partial-period view, not a year-over-year comparison.",
        "",
        "## Local source coverage",
        "",
        *[
            f"- {mode.upper() if mode == 'tnp' else mode.title()}: "
            f"{int(source_by_mode.loc[mode, 'source_rows']):,} rows in the local files, "
            f"timestamps range {source_by_mode.loc[mode, 'earliest_trip_start']} to "
            f"{source_by_mode.loc[mode, 'latest_trip_start']}."
            for mode in ("taxi", "tnp")
        ],
        "",
        (
            f"Centroid analysis found {len(centroids)} observed coordinate pairs across "
            f"{centroids['community_area'].nunique()} area IDs. Address assignment uses a "
            f"{MAX_CENTROID_DISTANCE_KM:g} km nearest-centroid limit and is approximate."
        ),
        "",
        "## Mode summary",
        "",
        summary.round(2).to_string(index=False),
        "",
        "## Findings",
        "",
        *[
            (
                f"- {mode.upper() if mode == 'tnp' else mode.title()} has "
                f"{int(summary_by_mode.loc[mode, 'trips']):,} cleaned sample trips; "
                f"median fare plus mandatory charges are "
                f"${summary_by_mode.loc[mode, 'median_fare_plus_mandatory_charges']:.2f} "
                f"(mean ${summary_by_mode.loc[mode, 'mean_fare_plus_mandatory_charges']:.2f}). "
                f"Median trip distance is {summary_by_mode.loc[mode, 'median_distance_mi']:.2f} mi "
                f"and median duration is {summary_by_mode.loc[mode, 'median_duration_min']:.1f} min."
            )
            for mode in ("taxi", "tnp")
        ],
        *[
            (
                f"- {mode.upper() if mode == 'tnp' else mode.title()} estimates use "
                f"{result['selected_model']}; the model was selected by lower chronological "
                f"validation MAE. The nonlinear candidate's top associated inputs are "
                f"{', '.join(sorted(result['feature_importance'], key=result['feature_importance'].get, reverse=True)[:3])}."
            )
            for mode, result in fitted.items()
        ],
        "- Test distance bands use short (0-3 mi), medium (3-10 mi), and long (10+ mi); sparse bands must not be interpreted as stable results.",
        f"- Monthly trip volume is shown as a reproducible sample; mode share is only plotted during overlapping source coverage from {shared_coverage_start:%Y-%m}, because the local TNP files have no 2025 records.",
        "- The model feature-importance table reports predictive association, not causal effects.",
        "",
        "## Figure findings",
        "",
        *month_findings,
        *hour_findings,
        (
            f"- The busiest sampled community-area pair is {busiest_route['pickup_zone']} to "
            f"{busiest_route['dropoff_zone']} ({busiest_route['mode']}, "
            f"n={int(busiest_route['sample_size']):,}, median observed cost "
            f"${busiest_route['median_cost']:.2f}); sparse routes are not reliable zone-price estimates."
        ),
        "",
        "## Held-out model metrics",
        "",
        metrics.assign(
            **{
                column: metrics[column].round(3)
                for column in metrics.select_dtypes(include="number").columns
            }
        ).to_string(index=False),
        "",
        "## Limits",
        "",
        "- 2026 is incomplete; the time series describes the observed period, not year-over-year change.",
        "- The target is fare plus listed mandatory charges; tips are excluded. Observed total including tips is secondary.",
        "- Source data has community-area IDs but no official boundaries; the website's address matching uses a nearest-observed-centroid approximation.",
        "- The website estimates road distance and duration through public OSRM after consent; route duration is not live traffic.",
        "- Historical estimates are not live fare quotes; surge/pricing changes may not be represented.",
        "- No verified OTP instance, GTFS bundle, or current fare source is configured, so transit results are not fabricated.",
    ]
    (OUTPUT_DIR / "final_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    importance_rows = [
        {"mode": mode, "feature": feature, "permutation_importance_mae": value}
        for mode, result in fitted.items()
        for feature, value in result["feature_importance"].items()
    ]
    pd.DataFrame(importance_rows).to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)
    card_lines = [
        "# Cost model card",
        "",
        "- Target: fare plus listed mandatory charges; discretionary tips excluded.",
        "- Models: separate taxi and non-shared TNP estimators; linear distance/duration baseline and HistGradientBoostingRegressor candidate. The selected estimator is chosen by validation MAE.",
        "- Input features: distance, duration, start hour, day of week, month, pickup community area, and drop-off community area.",
        "- Split: earliest 60% of rows for training, next 20% for residual calibration, latest 20% for final chronological test.",
        "- Interval: additive 10th/90th percentile residuals measured on the calibration period.",
        "- Scope: deterministic sample from the local source files; exact dates and metrics are listed below.",
        "",
        "## Chronological periods and selected models",
        "",
        *[
            (
                f"- {mode.upper() if mode == 'tnp' else mode.title()}: train "
                f"{result['training_start']} to {result['training_end']}; calibrate "
                f"{result['calibration_start']} to {result['calibration_end']}; test "
                f"{result['validation_test_start']} to {result['validation_test_end']}; "
                f"selected `{result['selected_model']}` by validation MAE."
            )
            for mode, result in fitted.items()
        ],
        "",
        metrics.assign(
            **{
                column: metrics[column].round(3)
                for column in metrics.select_dtypes(include="number").columns
            }
        ).to_string(index=False),
        "",
        "## Known limits",
        "",
        "- Estimates are historical and are not live fare quotes.",
        "- Address matching is a separate approximate web-app step; the cost model itself uses community-area IDs.",
        "- Public OSRM provides estimated road distance and duration, not live traffic.",
        "- HistGradientBoosting feature associations do not establish causal price effects.",
        "- Interval coverage is empirical and may drift as fare policies or market conditions change.",
    ]
    (MODEL_DIR / "model_card.md").write_text("\n".join(card_lines), encoding="utf-8")
    print(summary.round(2).to_string(index=False))
    print("\nModel metrics:")
    print(
        metrics.assign(
            **{
                column: metrics[column].round(3)
                for column in metrics.select_dtypes(include="number").columns
            }
        ).to_string(index=False)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-fraction", type=float, default=SAMPLE_FRACTION)
    args = parser.parse_args()
    run_pipeline(sample_fraction=args.sample_fraction)


if __name__ == "__main__":
    main()
