from pathlib import Path
import pandas as pd

from .fault_taxonomy import classify_fault

FEATURE_COLUMNS = [
    "z_rms_velocity_mm_s", "x_rms_velocity_mm_s",
    "temperature_c",
    "z_peak_acceleration_g", "x_peak_acceleration_g",
    "z_peak_vel_comp_freq_hz", "x_peak_vel_comp_freq_hz",
    "z_rms_acceleration_g", "x_rms_acceleration_g",
    "z_kurtosis", "x_kurtosis",
    "z_crest_factor", "x_crest_factor",
    "z_peak_velocity_mm_s", "x_peak_velocity_mm_s",
    "z_high_freq_rms_accel_g", "x_high_freq_rms_accel_g",
    "rpm",
]

REQUIRED_RAW_COLUMNS = FEATURE_COLUMNS + ["id", "created_at", "fault"]

def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    missing = set(REQUIRED_RAW_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"banner.csv sem colunas esperadas: {missing}")

    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)

    classified = pd.DataFrame(list(df["fault"].apply(classify_fault)))
    df["fault_category"] = classified["category"].values
    df["fault_family"] = classified["family"].values
    df["fault_documented"] = classified["documented"].values

    n_unmapped = int((df["fault_category"] == "NAO_MAPEADO").sum())
    if n_unmapped:
        print(f"[aviso] {n_unmapped} registros com fault_category=NAO_MAPEADO "
              f"(rótulo bruto não reconhecido pela taxonomia atual).")
    return df

def get_fault_events(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["fault_category"] == "falha"].reset_index(drop=True)

def get_operational_events(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["fault_category"] == "estado_operacional"].reset_index(drop=True)
