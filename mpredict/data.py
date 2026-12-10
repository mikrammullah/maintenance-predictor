"""Loading sensor data into one schema, plus basic data-quality checks.

Canonical schema (one row per machine per time step):
    machine_id, t, <sensor columns...>, [rul]

`t` is an integer step (cycle, hour, sample index). `rul` = remaining steps
until failure, present only when failure information is known.
"""
from __future__ import annotations

import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

# Public mirror of NASA C-MAPSS (the official NASA download sits behind a portal).
# Files are verified against known SHA-256 hashes after download.
CMAPSS_MIRROR = "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData/"
CMAPSS_SHA256 = {
    "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
}
CMAPSS_COLS = ["machine_id", "t", "setting_1", "setting_2", "setting_3"] + [f"s{i}" for i in range(1, 22)]


@dataclass
class DataSpec:
    """Maps a user's CSV columns onto the canonical schema."""

    machine_col: str
    time_col: str
    sensor_cols: list[str]
    # How failure information is provided (pick at most one):
    run_to_failure: bool = False  # every machine's last row is its failure
    rul_col: str | None = None  # an explicit remaining-life column
    failed_col: str | None = None  # 1 on the row where the machine failed, else 0
    name: str = "custom"
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "DataSpec":
        cfg = yaml.safe_load(Path(path).read_text())
        return cls(**cfg)

    @property
    def has_labels(self) -> bool:
        return self.run_to_failure or bool(self.rul_col) or bool(self.failed_col)


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def download_cmapss(dest: Path = RAW_DIR) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for name, digest in CMAPSS_SHA256.items():
        f = dest / name
        if not f.exists():
            urllib.request.urlretrieve(CMAPSS_MIRROR + name, f)
        if _sha256(f) != digest:
            f.unlink()
            raise RuntimeError(f"{name}: checksum mismatch, file removed. Download it manually into {dest}.")


def _read_cmapss(name: str) -> pd.DataFrame:
    df = pd.read_csv(RAW_DIR / name, sep=r"\s+", header=None)
    df = df.iloc[:, : len(CMAPSS_COLS)]
    df.columns = CMAPSS_COLS
    return df


def load_cmapss_fd001() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, test) in canonical schema, both with a true `rul` column.

    Train engines run to failure, so rul = last cycle - t.
    Test engines stop early; their true RUL at the last cycle is in RUL_FD001.txt,
    so rul at any test row = final_rul + (last cycle - t).
    """
    download_cmapss()
    train = _read_cmapss("train_FD001.txt")
    train["rul"] = train.groupby("machine_id")["t"].transform("max") - train["t"]

    test = _read_cmapss("test_FD001.txt")
    final = pd.read_csv(RAW_DIR / "RUL_FD001.txt", header=None).iloc[:, 0].to_numpy()
    last_t = test.groupby("machine_id")["t"].transform("max")
    test["rul"] = test["machine_id"].map(dict(zip(range(1, len(final) + 1), final))) + (last_t - test["t"])
    return train, test


def cmapss_spec() -> DataSpec:
    return DataSpec(
        machine_col="machine_id",
        time_col="t",
        sensor_cols=["setting_1", "setting_2", "setting_3"] + [f"s{i}" for i in range(1, 22)],
        rul_col="rul",
        name="NASA C-MAPSS FD001",
    )


def next_failure_rul(t: np.ndarray, failure_steps) -> np.ndarray:
    """Remaining steps from each `t` to the next failure step at or after it; NaN after
    the last failure. A failure row itself gets 0."""
    f = np.unique(np.asarray(failure_steps, dtype=float))
    t = np.asarray(t, dtype=float)
    if f.size == 0:
        return np.full(t.shape, np.nan)
    i = np.searchsorted(f, t, side="left")
    ok = i < f.size
    out = np.full(t.shape, np.nan)
    out[ok] = f[i[ok]] - t[ok]
    return out


def to_canonical(df: pd.DataFrame, spec: DataSpec) -> pd.DataFrame:
    """Rename a user's frame to the canonical schema and derive `rul` if possible."""
    missing = [c for c in [spec.machine_col, spec.time_col, *spec.sensor_cols] if c not in df.columns]
    if missing:
        raise ValueError(f"Columns not found in data: {missing}")
    out = pd.DataFrame({"machine_id": df[spec.machine_col].astype(str)})
    t = df[spec.time_col]
    if not pd.api.types.is_numeric_dtype(t):
        t = pd.to_datetime(t)
    out["_t_raw"] = t
    for c in spec.sensor_cols:
        out[c] = pd.to_numeric(df[c], errors="coerce")
    if spec.rul_col:
        out["rul"] = pd.to_numeric(df[spec.rul_col], errors="coerce")
    elif spec.failed_col:
        out["_failed"] = pd.to_numeric(df[spec.failed_col], errors="coerce").fillna(0).astype(int)

    out = out.sort_values(["machine_id", "_t_raw"]).reset_index(drop=True)
    # Integer step per machine. RUL is counted in rows/steps, not wall-clock time.
    out["t"] = out.groupby("machine_id").cumcount() + 1

    if spec.run_to_failure and "rul" not in out:
        out["rul"] = out.groupby("machine_id")["t"].transform("max") - out["t"]
    elif "_failed" in out:
        # Steps until the NEXT failure row, so a machine that failed, was repaired and
        # failed again gives one labelled run per failure. Rows after a machine's last
        # failure, and machines that never failed, get NaN (right-censored: we don't
        # know when they will fail).
        out["rul"] = np.nan
        for _, idx in out.groupby("machine_id").groups.items():
            g = out.loc[idx]
            out.loc[idx, "rul"] = next_failure_rul(g["t"].to_numpy(), g.loc[g["_failed"] == 1, "t"].to_numpy())
        out = out.drop(columns="_failed")
    return out.drop(columns="_t_raw")


def quality_report(df: pd.DataFrame, sensor_cols: list[str]) -> pd.DataFrame:
    """Per-sensor data-quality flags. Real plant data fails these often."""
    rows = []
    for c in sensor_cols:
        s = df[c]
        std = s.std()
        # Flatline: same value for 20+ consecutive rows within a machine (stuck sensor).
        run = s.groupby([df["machine_id"], (s != s.shift()).cumsum()]).transform("size")
        rows.append(
            {
                "sensor": c,
                "missing_pct": round(100 * s.isna().mean(), 2),
                "constant": bool(std == 0 or np.isnan(std)),
                "flatline_rows_pct": round(100 * (run >= 20).mean(), 2),
                "outlier_rows_pct": round(100 * ((s - s.mean()).abs() > 6 * (std or 1)).mean(), 2),
            }
        )
    return pd.DataFrame(rows)


def usable_sensors(df: pd.DataFrame, sensor_cols: list[str]) -> list[str]:
    """Drop sensors that are constant (or nearly) or mostly missing."""
    keep = []
    for c in sensor_cols:
        s = df[c]
        if s.isna().mean() > 0.5:
            continue
        if s.nunique(dropna=True) <= 2 or s.std() < 1e-6 * max(1.0, abs(s.mean())):
            continue
        keep.append(c)
    return keep
