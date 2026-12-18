"""

Reads directly from the compressed IDEAL archives without unzipping them

Outputs (under ./processed/):
- daily_energy_weather.parquet
- daily_energy_weather.csv
- home_summary.csv
"""

from __future__ import annotations

import re
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

#Reading from the unzipped files
BASE_DIR = Path(__file__).resolve().parent
META_ZIP = BASE_DIR / "metadata_and_surveys.zip"
SENSORS_ZIP = BASE_DIR / "household_sensors.zip"
AUX_ZIP = BASE_DIR / "auxiliarydata.zip"
OUT_DIR = BASE_DIR / "processed"

#Accounting for the server error between 08:50 and 09:50 UTC on 17 Apr 2018.
KNOWN_BAD_HOURS = pd.DatetimeIndex(
    [pd.Timestamp("2018-04-17 08:00:00"), pd.Timestamp("2018-04-17 09:00:00")]
)

HOME_RE = re.compile(r"home(\d+)_")

#Loading metadata
def load_metadata(meta_zip: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    with zipfile.ZipFile(meta_zip) as zf:
        home = pd.read_csv(zf.open("metadata/home.csv"))
        location = pd.read_csv(zf.open("metadata/location.csv"))
        weatherfeed = pd.read_csv(zf.open("metadata/weatherfeed.csv"))

    for col in ("starttime", "starttime_enhanced", "endtime"):
        if col in home.columns:
            home[col] = pd.to_datetime(home[col], dayfirst=True, errors="coerce")

    home["homeid"] = home["homeid"].astype(int)
    home = home.merge(location, left_on="location", right_on="locationid", how="left")
    if "locationid" in home.columns:
        home = home.drop(columns=["locationid"])

    return home, location, weatherfeed

#Finds most common values and drops missing values
def _mode_or_na(series: pd.Series) -> object:
    counts = series.dropna().value_counts()
    return counts.index[0] if not counts.empty else pd.NA

#Builds the daily weather file
def build_daily_weather(sensors_zip: Path, weatherfeed: pd.DataFrame) -> pd.DataFrame:
    with zipfile.ZipFile(sensors_zip) as zf:
        with zf.open("sensordata/weatherreading.csv.gz") as f:
            raw = pd.read_csv(f, compression="gzip", parse_dates=["time"])

    wf_cols = weatherfeed[["feedid", "weather_type", "locationid", "unit"]].drop_duplicates()
    w = raw.merge(wf_cols, on="feedid", how="inner")
    w["date"] = w["time"].dt.floor("D")

    num_types = {"temperature", "humidity", "windspeed"}
    w_num = w[w["weather_type"].isin(num_types)].copy()
    w_num["num_val"] = pd.to_numeric(w_num["value"], errors="coerce") / 10.0


    valid_mask = (
        ((w_num["weather_type"] == "temperature") & w_num["num_val"].between(-50.0, 60.0))
        | ((w_num["weather_type"] == "humidity") & w_num["num_val"].between(0.0, 100.0))
        | ((w_num["weather_type"] == "windspeed") & w_num["num_val"].between(0.0, 250.0))
    )
    w_num.loc[~valid_mask, "num_val"] = np.nan

    temp = (
        w_num[w_num["weather_type"] == "temperature"]
        .groupby(["locationid", "date"])["num_val"]
        .agg(temp_mean_c="mean", temp_min_c="min", temp_max_c="max", weather_obs_count="count")
    )
    hum = (
        w_num[w_num["weather_type"] == "humidity"]
        .groupby(["locationid", "date"])["num_val"]
        .agg(humidity_mean_pct="mean", humidity_min_pct="min", humidity_max_pct="max")
    )
    wind = (
        w_num[w_num["weather_type"] == "windspeed"]
        .groupby(["locationid", "date"])["num_val"]
        .agg(windspeed_mean_kph="mean", windspeed_max_kph="max")
    )
    cond = (
        w[w["weather_type"] == "conditions"]
        .groupby(["locationid", "date"])["value"]
        .agg(weather_condition=_mode_or_na)
    )

    daily = pd.concat([temp, hum, wind, cond], axis=1).reset_index()
    daily["hdd_15_5"] = np.maximum(0.0, 15.5 - daily["temp_mean_c"])
    return daily

#Scans auxillarydata.zip and maps each homeid to its compressed files
def _index_auxiliary_files(zf: zipfile.ZipFile) -> dict[str, dict[int, list[str]]]:
    index: dict[str, dict[int, list[str]]] = {
        "hourly_gas": defaultdict(list),
        "hourly_elec": defaultdict(list),
        "prop_gas": defaultdict(list),
        "prop_elec": defaultdict(list),
    }

    for name in zf.namelist():
        if not name.endswith(".csv.gz"):
            continue
        m = HOME_RE.search(name)
        if not m:
            continue
        hid = int(m.group(1))

        if name.startswith("auxiliarydata/hourly_readings/"):
            if name.endswith("_gas-pulse_gas.csv.gz"):
                index["hourly_gas"][hid].append(name)
            elif name.endswith("_electric-mains_electric-combined.csv.gz"):
                index["hourly_elec"][hid].append(name)
        elif name.startswith("auxiliarydata/propagation/"):
            if name.endswith("_gas-pulse_gas.csv.gz"):
                index["prop_gas"][hid].append(name)
            elif name.endswith("_electric-mains_30A.csv.gz") or name.endswith("_electric-mains_100A.csv.gz"):
                index["prop_elec"][hid].append(name)

    return index

#Reads the electricity files
def _read_hourly_csv(zf: zipfile.ZipFile, member: str, col_name: str, floor_hour: bool = False) -> pd.Series:
    with zf.open(member) as f:
        df = pd.read_csv(
            f,
            compression="gzip",
            header=None,
            names=["time", col_name],
            parse_dates=["time"],
        )
    if floor_hour:
        df["time"] = df["time"].dt.floor("h")
    df = df.groupby("time", as_index=True)[col_name].mean()
    return df

#Reads the gas files
def _read_hourly_sum_csv(zf: zipfile.ZipFile, member: str, col_name: str) -> pd.Series:
    with zf.open(member) as f:
        df = pd.read_csv(
            f,
            compression="gzip",
            header=None,
            names=["time", col_name],
            parse_dates=["time"],
        )
    return df.groupby("time", as_index=True)[col_name].sum()

#Data cleaning
def process_home_energy(
    zf: zipfile.ZipFile,
    aux_index: dict[str, dict[int, list[str]]],
    home_row: pd.Series,
) -> pd.DataFrame:
    hid = int(home_row["homeid"])
    start_day = pd.Timestamp(home_row["starttime"]).floor("D")
    end_day = pd.Timestamp(home_row["endtime"]).floor("D")

    #Builds hourly index from starttime to endtime
    hourly_idx = pd.date_range(start_day, end_day + pd.Timedelta(hours=23), freq="1h")
    hdf = pd.DataFrame(index=hourly_idx)

    #Gas hourly energy (Wh)
    gas_files = aux_index["hourly_gas"].get(hid, [])
    if gas_files:
        gas_wh = pd.concat([_read_hourly_sum_csv(zf, p, "gas_wh") for p in gas_files]).groupby(level=0).sum()
        gas_wh = gas_wh.where(gas_wh >= 0)
        hdf["gas_wh"] = gas_wh.reindex(hourly_idx)
    else:
        hdf["gas_wh"] = np.nan

    #Gas propagation (%)
    pg_files = aux_index["prop_gas"].get(hid, [])
    if pg_files:
        gas_prop = pd.concat(
            [_read_hourly_csv(zf, p, "gas_prop", floor_hour=True) for p in pg_files]
        ).groupby(level=0).max()
        hdf["gas_prop"] = gas_prop.reindex(hourly_idx)
    else:
        hdf["gas_prop"] = np.nan

    #Electric mains combined hourly mean power (W -> Wh over 1h)
    elec_files = aux_index["hourly_elec"].get(hid, [])
    if elec_files:
        elec_w = pd.concat([_read_hourly_csv(zf, p, "elec_w") for p in elec_files]).groupby(level=0).mean()
        elec_w = elec_w.where(elec_w >= 0)
        hdf["elec_w"] = elec_w.reindex(hourly_idx)
    else:
        hdf["elec_w"] = np.nan

    #Electric mains propagation (max across 30A/100A clamps)
    pe_files = aux_index["prop_elec"].get(hid, [])
    if pe_files:
        elec_prop = pd.concat(
            [_read_hourly_csv(zf, p, "elec_prop", floor_hour=True) for p in pe_files]
        ).groupby(level=0).max()
        hdf["elec_prop"] = elec_prop.reindex(hourly_idx)
    else:
        hdf["elec_prop"] = np.nan

    #Mask the server-error houses
    bad_mask = hdf.index.isin(KNOWN_BAD_HOURS)
    hdf.loc[bad_mask, ["gas_wh", "gas_prop", "elec_w", "elec_prop"]] = np.nan

    #Valid-hour indicators
    hdf["gas_has_pulse"] = hdf["gas_wh"].notna()
    hdf["gas_hour_valid"] = hdf["gas_wh"].notna() | (hdf["gas_prop"].fillna(0) > 0)
    hdf["gas_wh_valid"] = np.where(hdf["gas_hour_valid"], hdf["gas_wh"].fillna(0.0), np.nan)
    hdf["gas_prop_filled"] = np.where(bad_mask, np.nan, hdf["gas_prop"].fillna(0.0))

    hdf["elec_hour_valid"] = hdf["elec_w"].notna()
    hdf["elec_wh_valid"] = np.where(hdf["elec_hour_valid"], hdf["elec_w"], np.nan)
    hdf["elec_prop_filled"] = np.where(bad_mask, np.nan, hdf["elec_prop"].fillna(0.0))

    hdf["date"] = hdf.index.floor("D")
    daily = hdf.groupby("date", as_index=False).agg(
        gas_wh_sum=("gas_wh_valid", "sum"),
        gas_wh_hour_max=("gas_wh_valid", "max"),
        gas_hours_valid=("gas_hour_valid", "sum"),
        gas_hours_with_pulses=("gas_has_pulse", "sum"),
        gas_prop_mean=("gas_prop_filled", "mean"),
        elec_wh_sum=("elec_wh_valid", "sum"),
        elec_hours_valid=("elec_hour_valid", "sum"),
        elec_prop_mean=("elec_prop_filled", "mean"),
    )

    daily["homeid"] = hid
    daily["gas_kwh"] = np.where(daily["gas_hours_valid"] > 0, daily["gas_wh_sum"] / 1000.0, np.nan)
    daily["gas_max_hour_kwh"] = np.where(
        daily["gas_hours_valid"] > 0, daily["gas_wh_hour_max"].fillna(0.0) / 1000.0, np.nan
    )
    daily["gas_has_catchup_spike"] = daily["gas_max_hour_kwh"] > 60.0
    daily["gas_day_clean"] = (daily["gas_hours_valid"] >= 22) & (~daily["gas_has_catchup_spike"])
    daily["elec_kwh"] = np.where(daily["elec_hours_valid"] > 0, daily["elec_wh_sum"] / 1000.0, np.nan)
    daily["elec_day_clean"] = daily["elec_hours_valid"] >= 22

    return daily[
        [
            "homeid",
            "date",
            "gas_kwh",
            "gas_max_hour_kwh",
            "gas_has_catchup_spike",
            "gas_hours_valid",
            "gas_hours_with_pulses",
            "gas_prop_mean",
            "gas_day_clean",
            "elec_kwh",
            "elec_hours_valid",
            "elec_prop_mean",
            "elec_day_clean",
        ]
    ]

#Joins daily weather, regional stations outside Edinburgh began later (27-11-2027)
def attach_weather_with_fallback(daily_df: pd.DataFrame, weather_df: pd.DataFrame) -> pd.DataFrame:
    """Join daily weather by (location, date), falling back to Edinburgh before regional feeds start."""
    weather_cols = [
        "temp_mean_c",
        "temp_min_c",
        "temp_max_c",
        "hdd_15_5",
        "humidity_mean_pct",
        "humidity_min_pct",
        "humidity_max_pct",
        "windspeed_mean_kph",
        "windspeed_max_kph",
        "weather_condition",
        "weather_obs_count",
    ]

    local_w = weather_df.rename(columns={"locationid": "location"})
    merged = daily_df.merge(local_w[["location", "date", *weather_cols]], on=["location", "date"], how="left")

    edin_w = (
        weather_df[weather_df["locationid"] == "Edinburgh"][["date", *weather_cols]]
        .rename(columns={c: f"{c}_edin" for c in weather_cols})
    )
    merged = merged.merge(edin_w, on="date", how="left")

    has_local = merged["temp_mean_c"].notna()
    has_edin = merged["temp_mean_c_edin"].notna()

    merged["weather_source"] = np.where(
        has_local,
        "local",
        np.where(has_edin, "Edinburgh_fallback", "missing"),
    )

    for c in weather_cols:
        merged[c] = merged[c].where(has_local, merged[f"{c}_edin"])

    merged = merged.drop(columns=[f"{c}_edin" for c in weather_cols])
    return merged

#Builds the per-home dataset
def build_home_summary(daily_df: pd.DataFrame, home_df: pd.DataFrame) -> pd.DataFrame:
    agg = (
        daily_df.assign(
            gas_day_ge22=daily_df["gas_hours_valid"] >= 22,
            both_day_clean=daily_df["gas_day_clean"] & daily_df["elec_day_clean"],
            gas_day_any=daily_df["gas_kwh"].notna(),
            elec_day_any=daily_df["elec_kwh"].notna(),
        )
        .groupby("homeid", as_index=False)
        .agg(
            study_days=("date", "count"),
            first_date=("date", "min"),
            last_date=("date", "max"),
            gas_days_any=("gas_day_any", "sum"),
            gas_days_ge22h=("gas_day_ge22", "sum"),
            gas_catchup_spike_days=("gas_has_catchup_spike", "sum"),
            gas_days_clean=("gas_day_clean", "sum"),
            elec_days_any=("elec_day_any", "sum"),
            elec_days_clean=("elec_day_clean", "sum"),
            both_days_clean=("both_day_clean", "sum"),
            gas_kwh_mean_clean=("gas_kwh", lambda s: s[daily_df.loc[s.index, "gas_day_clean"]].mean()),
            elec_kwh_mean_clean=("elec_kwh", lambda s: s[daily_df.loc[s.index, "elec_day_clean"]].mean()),
            local_weather_days=("weather_source", lambda s: (s == "local").sum()),
            fallback_weather_days=("weather_source", lambda s: (s == "Edinburgh_fallback").sum()),
        )
    )
    return home_df.merge(agg, on="homeid", how="left")

#Builds dataset
def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading metadata...")
    home_df, _, weatherfeed_df = load_metadata(META_ZIP)
    print(f"      Loaded {len(home_df)} homes across {home_df['location'].nunique()} locations.")

    print("[2/4] Aggregating weather readings from household_sensors.zip...")
    weather_df = build_daily_weather(SENSORS_ZIP, weatherfeed_df)
    print(f"      Built {len(weather_df):,} daily weather rows.")

    print("[3/4] Aggregating hourly gas, electricity, and propagation from auxiliarydata.zip...")
    home_frames: list[pd.DataFrame] = []
    with zipfile.ZipFile(AUX_ZIP) as zf:
        aux_index = _index_auxiliary_files(zf)
        for i, (_, row) in enumerate(home_df.sort_values("homeid").iterrows(), start=1):
            home_frames.append(process_home_energy(zf, aux_index, row))
            if i % 50 == 0 or i == len(home_df):
                print(f"      Processed {i}/{len(home_df)} homes ({time.perf_counter() - t0:.1f}s)")

    daily_energy = pd.concat(home_frames, ignore_index=True)

    print("[4/4] Merging weather, calendar features, and home metadata...")
    #Joins the home metadata first so the location is available for weather join
    daily = daily_energy.merge(home_df, on="homeid", how="left")
    daily = attach_weather_with_fallback(daily, weather_df)

    daily["year"] = daily["date"].dt.year.astype("int16")
    daily["month"] = daily["date"].dt.month.astype("int8")
    daily["dayofweek"] = daily["date"].dt.day_of_week.astype("int8")
    daily["is_weekend"] = daily["dayofweek"] >= 5

    #Orders columns
    front_cols = [
        "homeid",
        "date",
        "year",
        "month",
        "dayofweek",
        "is_weekend",
        "gas_kwh",
        "gas_max_hour_kwh",
        "gas_has_catchup_spike",
        "gas_hours_valid",
        "gas_hours_with_pulses",
        "gas_prop_mean",
        "gas_day_clean",
        "elec_kwh",
        "elec_hours_valid",
        "elec_prop_mean",
        "elec_day_clean",
        "weather_source",
        "weather_centre",
        "temp_mean_c",
        "temp_min_c",
        "temp_max_c",
        "hdd_15_5",
        "humidity_mean_pct",
        "humidity_min_pct",
        "humidity_max_pct",
        "windspeed_mean_kph",
        "windspeed_max_kph",
        "weather_condition",
        "weather_obs_count",
    ]
    meta_cols = [c for c in home_df.columns if c not in front_cols]
    daily = daily[front_cols + meta_cols].sort_values(["homeid", "date"]).reset_index(drop=True)

    home_summary = build_home_summary(daily, home_df)

    parquet_path = OUT_DIR / "daily_energy_weather.parquet"
    csv_path = OUT_DIR / "daily_energy_weather.csv"
    summary_path = OUT_DIR / "home_summary.csv"

    daily.to_parquet(parquet_path, index=False)
    daily.to_csv(csv_path, index=False)
    home_summary.to_csv(summary_path, index=False)

    elapsed = time.perf_counter() - t0
    print("\n=== Build Complete ===")
    print(f"Elapsed: {elapsed:.1f}s")
    print(f"Rows: {len(daily):,} | Homes: {daily['homeid'].nunique()} | Columns: {daily.shape[1]}")
    print(f"Date range: {daily['date'].min().date()} to {daily['date'].max().date()}")
    print(f"Valid gas days (>=22h, no >60kWh/h spike): {daily['gas_day_clean'].sum():,} ({daily['gas_day_clean'].mean():.1%})")
    print(f"Gas catch-up spike days (>60 kWh/h): {daily['gas_has_catchup_spike'].sum():,}")
    print(f"Valid elec days (>=22h): {daily['elec_day_clean'].sum():,} ({daily['elec_day_clean'].mean():.1%})")
    print(f"Weather sources: {daily['weather_source'].value_counts().to_dict()}")
    print(f"Saved:\n  - {parquet_path}\n  - {csv_path}\n  - {summary_path}")


if __name__ == "__main__":
    main()
