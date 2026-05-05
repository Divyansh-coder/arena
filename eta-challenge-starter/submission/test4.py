#!/usr/bin/env python
"""Improved XGBoost training script with leakage-safe encodings and clustering.

Output style mirrors baseline.py:
- data loading counts
- training time
- Dev MAE
- saved model path
"""

from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold

DATA_DIR = Path(__file__).parent / "data"
SHAPEFILE = Path(__file__).parent / "extra" / "taxi_zones" / "taxi_zones" / "taxi_zones.shp"
MODEL_PATH = Path(__file__).parent / "model_test4.pkl"

EARTH_RADIUS_KM = 6371.0
FEET_TO_METER = 0.304800609601219
N_ZONE_CLUSTERS = 20

FEATURES = [
    # Base categorical/time
    "pickup_zone",
    "dropoff_zone",
    "month",
    "year",
    "week_of_month",
    "weekday_num",
    "hour",
    "is_weekend",
    "is_peak_hour",
    "is_night",
    # Cyclic time
    "hour_sin",
    "hour_cos",
    # Geo/static
    "bearing_sin",
    "bearing_cos",
    "haversine_km",
    "manhattan_km",
    "pickup_trip_density",
    "pickup_avg_speed_kmh",
    "expected_duration",
    # NEW FEATURE: route-level
    "route_trip_count",
    "route_avg_duration",
    # NEW FEATURE: zone-time
    "pickup_zone_hour_avg_duration",
    "dropoff_zone_hour_avg_duration",
    # K-FOLD ENCODING
    "pickup_zone_te",
    "dropoff_zone_te",
    # CLUSTER FEATURE
    "pickup_cluster",
    "dropoff_cluster",
    "cluster_pair",
]


def haversine_km(lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series) -> np.ndarray:
    lat1 = np.asarray(lat1, dtype=float)
    lon1 = np.asarray(lon1, dtype=float)
    lat2 = np.asarray(lat2, dtype=float)
    lon2 = np.asarray(lon2, dtype=float)
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))


def bearing_deg(lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series) -> np.ndarray:
    phi1 = np.radians(np.asarray(lat1, dtype=float))
    phi2 = np.radians(np.asarray(lat2, dtype=float))
    lam1 = np.radians(np.asarray(lon1, dtype=float))
    lam2 = np.radians(np.asarray(lon2, dtype=float))
    y = np.sin(lam2 - lam1) * np.cos(phi2)
    x = np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(lam2 - lam1)
    b = np.degrees(np.arctan2(y, x))
    return (b + 360.0) % 360.0


def manhattan_km(lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series) -> np.ndarray:
    d_ns = haversine_km(lat1, lon1, lat2, lon1)
    d_ew = haversine_km(lat2, lon1, lat2, lon2)
    return d_ns + d_ew


def minmax_scale(series: pd.Series) -> pd.Series:
    smin = series.min()
    smax = series.max()
    if pd.isna(smin) or pd.isna(smax) or smax == smin:
        return pd.Series(0.0, index=series.index)
    return (series - smin) / (smax - smin)


def load_zones(shapefile_path: Path) -> pd.DataFrame:
    import geopandas as gpd

    if not shapefile_path.exists():
        raise SystemExit(f"Missing shapefile: {shapefile_path}")

    zones = gpd.read_file(shapefile_path)
    if "LocationID" not in zones.columns:
        if "locationid" in zones.columns:
            zones = zones.rename(columns={"locationid": "LocationID"})
        else:
            raise SystemExit(f"LocationID not found. Columns: {list(zones.columns)}")

    zones["area_km2"] = zones.geometry.area.astype(float) * (FEET_TO_METER**2) / 1_000_000.0
    cent = zones[["LocationID", "geometry"]].copy()
    cent["geometry"] = cent.geometry.centroid
    cent = cent.to_crs(epsg=4326)
    cent["lat"] = cent.geometry.y
    cent["lon"] = cent.geometry.x
    return zones.merge(cent[["LocationID", "lat", "lon"]], on="LocationID", how="left")


def build_zone_cluster_map(zones_df: pd.DataFrame, n_clusters: int = N_ZONE_CLUSTERS) -> pd.Series:
    # CLUSTER FEATURE
    z = zones_df[["LocationID", "lat", "lon"]].drop_duplicates("LocationID").copy()
    coords = z[["lat", "lon"]].to_numpy(dtype=float)
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    z["cluster_id"] = km.fit_predict(coords).astype("int32")
    return z.set_index("LocationID")["cluster_id"]


def build_pair_static_features(zones_df: pd.DataFrame, train_df: pd.DataFrame) -> pd.DataFrame:
    """Static geo features for all zone pairs.

    # REMOVED FEATURE:
    - crossed_density_sum
    - shapely LineString intersection logic
    """
    zone_meta = zones_df[["LocationID", "lat", "lon", "area_km2"]].drop_duplicates("LocationID")
    z = zone_meta.set_index("LocationID")

    pickup_counts = train_df.groupby("pickup_zone").size()
    pickup_trip_density = pickup_counts / z["area_km2"]

    pu_lat = train_df["pickup_zone"].map(z["lat"])
    pu_lon = train_df["pickup_zone"].map(z["lon"])
    do_lat = train_df["dropoff_zone"].map(z["lat"])
    do_lon = train_df["dropoff_zone"].map(z["lon"])
    train_dist = haversine_km(pu_lat, pu_lon, do_lat, do_lon)
    trip_hours = train_df["duration_seconds"].astype(float) / 3600.0
    trip_hours = trip_hours.replace(0, np.nan)
    speed_kmh = train_dist / trip_hours
    tmp_speed = train_df[["pickup_zone"]].copy()
    tmp_speed["speed_kmh"] = speed_kmh
    pickup_avg_speed = tmp_speed.groupby("pickup_zone")["speed_kmh"].mean()

    all_zone_ids = np.array(sorted(z.index.astype(int).tolist()))
    pairs = pd.MultiIndex.from_product(
        [all_zone_ids, all_zone_ids], names=["pickup_zone", "dropoff_zone"]
    ).to_frame(index=False)
    pairs["pickup_lat"] = pairs["pickup_zone"].map(z["lat"])
    pairs["pickup_lon"] = pairs["pickup_zone"].map(z["lon"])
    pairs["dropoff_lat"] = pairs["dropoff_zone"].map(z["lat"])
    pairs["dropoff_lon"] = pairs["dropoff_zone"].map(z["lon"])

    bdeg = bearing_deg(pairs["pickup_lat"], pairs["pickup_lon"], pairs["dropoff_lat"], pairs["dropoff_lon"])
    pairs["bearing_sin"] = np.sin(np.deg2rad(bdeg))
    pairs["bearing_cos"] = np.cos(np.deg2rad(bdeg))
    pairs["haversine_km"] = haversine_km(
        pairs["pickup_lat"], pairs["pickup_lon"], pairs["dropoff_lat"], pairs["dropoff_lon"]
    )
    pairs["manhattan_km"] = manhattan_km(
        pairs["pickup_lat"], pairs["pickup_lon"], pairs["dropoff_lat"], pairs["dropoff_lon"]
    )
    pairs["pickup_trip_density"] = pairs["pickup_zone"].map(pickup_trip_density)
    pairs["pickup_avg_speed_kmh"] = pairs["pickup_zone"].map(pickup_avg_speed)

    for col in ["pickup_trip_density", "pickup_avg_speed_kmh", "bearing_sin", "bearing_cos"]:
        med = pairs[col].median(skipna=True)
        if pd.isna(med):
            med = 0.0
        pairs[col] = pairs[col].fillna(med)

    pairs["pickup_trip_density"] = np.log1p(np.clip(pairs["pickup_trip_density"], a_min=0, a_max=None))
    for col in ["bearing_sin", "bearing_cos", "haversine_km", "manhattan_km", "pickup_avg_speed_kmh"]:
        pairs[col] = minmax_scale(pairs[col]).astype("float32")

    return pairs[
        [
            "pickup_zone",
            "dropoff_zone",
            "bearing_sin",
            "bearing_cos",
            "haversine_km",
            "manhattan_km",
            "pickup_trip_density",
            "pickup_avg_speed_kmh",
        ]
    ]


def build_dynamic_aggregates(train_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    ts = pd.to_datetime(train_df["requested_at"])
    base = train_df[["pickup_zone", "dropoff_zone", "duration_seconds"]].copy()
    base["hour"] = ts.dt.hour.astype("int8")

    # NEW FEATURE: route-level
    route_agg = (
        base.groupby(["pickup_zone", "dropoff_zone"], as_index=False)
        .agg(
            route_trip_count=("duration_seconds", "size"),
            route_avg_duration=("duration_seconds", "mean"),
        )
    )

    # NEW FEATURE: zone-time interactions
    pu_hour_agg = (
        base.groupby(["pickup_zone", "hour"], as_index=False)
        .agg(pickup_zone_hour_avg_duration=("duration_seconds", "mean"))
    )
    do_hour_agg = (
        base.groupby(["dropoff_zone", "hour"], as_index=False)
        .agg(dropoff_zone_hour_avg_duration=("duration_seconds", "mean"))
    )

    return {
        "route_agg": route_agg,
        "pu_hour_agg": pu_hour_agg,
        "do_hour_agg": do_hour_agg,
        "global_route_trip_count_median": float(route_agg["route_trip_count"].median()),
        "global_route_avg_duration_median": float(route_agg["route_avg_duration"].median()),
        "global_pickup_zone_hour_avg_duration_median": float(pu_hour_agg["pickup_zone_hour_avg_duration"].median()),
        "global_dropoff_zone_hour_avg_duration_median": float(do_hour_agg["dropoff_zone_hour_avg_duration"].median()),
    }


def kfold_target_encoding(
    train_df: pd.DataFrame,
    dev_df: pd.DataFrame,
    target_log: pd.Series,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Leakage-safe K-fold TE for pickup/dropoff zones using log target."""
    # K-FOLD ENCODING
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    global_mean = float(target_log.mean())

    pickup_te_train = pd.Series(index=train_df.index, dtype=float)
    dropoff_te_train = pd.Series(index=train_df.index, dtype=float)

    for tr_idx, va_idx in kf.split(train_df):
        tr_part = train_df.iloc[tr_idx]
        y_part = target_log.iloc[tr_idx]
        va_part = train_df.iloc[va_idx]

        pu_mean_map = y_part.groupby(tr_part["pickup_zone"]).mean()
        do_mean_map = y_part.groupby(tr_part["dropoff_zone"]).mean()

        pickup_te_train.iloc[va_idx] = va_part["pickup_zone"].map(pu_mean_map).fillna(global_mean).to_numpy()
        dropoff_te_train.iloc[va_idx] = va_part["dropoff_zone"].map(do_mean_map).fillna(global_mean).to_numpy()

    full_pu_map = target_log.groupby(train_df["pickup_zone"]).mean()
    full_do_map = target_log.groupby(train_df["dropoff_zone"]).mean()
    pickup_te_dev = dev_df["pickup_zone"].map(full_pu_map).fillna(global_mean)
    dropoff_te_dev = dev_df["dropoff_zone"].map(full_do_map).fillna(global_mean)

    return pickup_te_train, dropoff_te_train, pickup_te_dev, dropoff_te_dev


def engineer_features(
    df: pd.DataFrame,
    pair_features: pd.DataFrame,
    dynamic: dict[str, pd.DataFrame],
    zone_cluster_map: pd.Series,
    pickup_te: pd.Series,
    dropoff_te: pd.Series,
) -> pd.DataFrame:
    ts = pd.to_datetime(df["requested_at"])
    out = pd.DataFrame(
        {
            "pickup_zone": df["pickup_zone"].astype("int32"),
            "dropoff_zone": df["dropoff_zone"].astype("int32"),
            "month": ts.dt.month.astype("int32"),
            "year": ts.dt.year.astype("int32"),
            "week_of_month": (((ts.dt.day - 1) // 7) + 1).astype("int32"),
            "weekday_num": (ts.dt.dayofweek + 1).astype("int32"),  # Monday=1
            "hour": ts.dt.hour.astype("int32"),
        }
    )

    out["is_weekend"] = (out["weekday_num"] >= 6).astype("int32")
    out["is_peak_hour"] = out["hour"].isin([8, 9, 10, 17, 18, 19]).astype("int32")
    out["is_night"] = out["hour"].isin([0, 1, 2, 3, 4]).astype("int32")

    hour = out["hour"].astype(float)
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0).astype("float32")
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0).astype("float32")

    out = out.merge(pair_features, on=["pickup_zone", "dropoff_zone"], how="left")

    out = out.merge(dynamic["route_agg"], on=["pickup_zone", "dropoff_zone"], how="left")
    out["route_trip_count"] = out["route_trip_count"].fillna(dynamic["global_route_trip_count_median"])
    out["route_avg_duration"] = out["route_avg_duration"].fillna(dynamic["global_route_avg_duration_median"])

    out = out.merge(dynamic["pu_hour_agg"], on=["pickup_zone", "hour"], how="left")
    out = out.merge(dynamic["do_hour_agg"], on=["dropoff_zone", "hour"], how="left")
    out["pickup_zone_hour_avg_duration"] = out["pickup_zone_hour_avg_duration"].fillna(
        dynamic["global_pickup_zone_hour_avg_duration_median"]
    )
    out["dropoff_zone_hour_avg_duration"] = out["dropoff_zone_hour_avg_duration"].fillna(
        dynamic["global_dropoff_zone_hour_avg_duration_median"]
    )

    out["pickup_zone_te"] = pickup_te.astype(float).to_numpy()
    out["dropoff_zone_te"] = dropoff_te.astype(float).to_numpy()

    # CLUSTER FEATURE
    out["pickup_cluster"] = out["pickup_zone"].map(zone_cluster_map)
    out["dropoff_cluster"] = out["dropoff_zone"].map(zone_cluster_map)
    out["cluster_pair"] = (out["pickup_cluster"].fillna(-1) * 100 + out["dropoff_cluster"].fillna(-1))

    out["expected_duration"] = (
        (out["manhattan_km"] / out["pickup_avg_speed_kmh"].replace(0, np.nan)) * 3600.0
    ).replace([np.inf, -np.inf], np.nan)

    continuous_cols = [
        "hour_sin",
        "hour_cos",
        "bearing_sin",
        "bearing_cos",
        "haversine_km",
        "manhattan_km",
        "pickup_trip_density",
        "pickup_avg_speed_kmh",
        "expected_duration",
        "route_trip_count",
        "route_avg_duration",
        "pickup_zone_hour_avg_duration",
        "dropoff_zone_hour_avg_duration",
        "pickup_zone_te",
        "dropoff_zone_te",
    ]
    for col in continuous_cols:
        med = out[col].median(skipna=True)
        if pd.isna(med):
            med = 0.0
        out[col] = out[col].fillna(med).astype("float32")

    int_cols = [
        "pickup_zone",
        "dropoff_zone",
        "month",
        "year",
        "week_of_month",
        "weekday_num",
        "hour",
        "is_weekend",
        "is_peak_hour",
        "is_night",
        "pickup_cluster",
        "dropoff_cluster",
        "cluster_pair",
    ]
    for col in int_cols:
        out[col] = out[col].fillna(-1).astype("int32")

    return out[FEATURES]


def main() -> None:
    train_path = DATA_DIR / "train.parquet"
    dev_path = DATA_DIR / "dev.parquet"
    for p in (train_path, dev_path):
        if not p.exists():
            raise SystemExit(f"Missing {p.name}. Run `python data/download_data.py` first.")

    print("Loading data...")
    train = pd.read_parquet(train_path)
    dev = pd.read_parquet(dev_path)
    print(f"  train: {len(train):,} rows")
    print(f"  dev:   {len(dev):,} rows")

    # Outlier filtering only on training set. Dev is kept intact (not minimized).
    train = train[(train["duration_seconds"] > 30) & (train["duration_seconds"] < 7200)].copy()
    print(f"  train after outlier filter: {len(train):,} rows")

    print("\nBuilding static/dynamic/encoding features...")
    zones = load_zones(SHAPEFILE)
    zone_cluster_map = build_zone_cluster_map(zones, n_clusters=N_ZONE_CLUSTERS)
    pair_features = build_pair_static_features(zones, train)
    dynamic = build_dynamic_aggregates(train)

    # TARGET TRANSFORMATION (CRITICAL)
    y_train = train["duration_seconds"].astype(float)
    y_train_log = np.log1p(y_train)
    y_dev = dev["duration_seconds"].astype(float).to_numpy()

    pickup_te_train, dropoff_te_train, pickup_te_dev, dropoff_te_dev = kfold_target_encoding(
        train_df=train,
        dev_df=dev,
        target_log=y_train_log,
    )

    X_train = engineer_features(
        df=train,
        pair_features=pair_features,
        dynamic=dynamic,
        zone_cluster_map=zone_cluster_map,
        pickup_te=pickup_te_train,
        dropoff_te=dropoff_te_train,
    )
    X_dev = engineer_features(
        df=dev,
        pair_features=pair_features,
        dynamic=dynamic,
        zone_cluster_map=zone_cluster_map,
        pickup_te=pickup_te_dev,
        dropoff_te=dropoff_te_dev,
    )

    print("\nTraining XGBoost...")
    model = xgb.XGBRegressor(
        max_depth=6,
        learning_rate=0.05,
        n_estimators=800,
        min_child_weight=5,
        gamma=1.0,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
    )
    t0 = time.time()
    model.fit(X_train, y_train_log.to_numpy(), verbose=False)
    print(f"  trained in {time.time() - t0:.0f}s")

    preds_log = model.predict(X_dev)
    preds = np.expm1(preds_log)
    preds = np.clip(preds, a_min=0.0, a_max=None)
    mae = float(np.mean(np.abs(preds - y_dev)))
    print(f"\nDev MAE: {mae:.1f} seconds")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
