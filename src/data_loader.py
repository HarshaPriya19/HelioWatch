"""Load a PVDAQ-style CSV and map whatever columns it actually has."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Internal name -> column-name prefixes to look for, in preference order.
# Matching is case-insensitive and allows a suffix such as "__421".
FIELD_CANDIDATES: dict[str, list[str]] = {
    "timestamp": ["measured_on", "timestamp", "datetime", "date_time"],
    "power_generation": ["ac_power", "pac", "power_generation"],
    "irradiance": ["poa_irradiance", "poa", "ghi", "irradiance"],
    "ambient_temperature": ["ambient_temp", "ambient_temperature"],
    "module_temperature": ["module_temp_1", "module_temp", "module_temperature"],
    "dc_voltage": ["dc_pos_voltage", "dc_voltage"],
    "dc_current": ["dc_pos_current", "dc_current"],
    "inverter_temperature": ["inverter_temp", "inverter_temperature"],
    "dc_power": ["dc_power"],
    "ac_voltage": ["ac_voltage"],
    "module_temperature_2": ["module_temp_2"],
    "module_temperature_3": ["module_temp_3"],
    "inverter_status": ["inverter_status", "inv_status"],
}

REQUIRED_FOR_FORECAST = ["timestamp", "power_generation"]
DIAGNOSTIC_FIELDS = [
    "irradiance",
    "ambient_temperature",
    "module_temperature",
    "dc_voltage",
    "dc_current",
    "inverter_temperature",
    "dc_power",
    "ac_voltage",
    "module_temperature_2",
    "module_temperature_3",
    "inverter_status",
]


def _matches(column: str, token: str) -> bool:
    name = column.strip().lower()
    token = token.lower()
    return name == token or name.startswith(token + "_") or name.startswith(token + "__")


def map_columns(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str | None]]:
    """Rename known sensors to internal names. Unmatched sensors are dropped."""
    used: set[str] = set()
    mapping: dict[str, str | None] = {}
    renamed = frame.copy()
    for internal, tokens in FIELD_CANDIDATES.items():
        found = None
        for token in tokens:
            for column in frame.columns:
                if column in used:
                    continue
                if _matches(str(column), token):
                    found = column
                    break
            if found is not None:
                break
        mapping[internal] = found
        if found is not None:
            used.add(found)
            renamed = renamed.rename(columns={found: internal})
    keep = [name for name, source in mapping.items() if source is not None]
    return renamed[keep].copy(), mapping


def unavailable_fields(mapping: dict[str, str | None]) -> list[str]:
    return [name for name, source in mapping.items() if source is None]


def load_csv(path: str | Path) -> tuple[pd.DataFrame, dict[str, str | None]]:
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError("The CSV has no rows.")
    mapped, mapping = map_columns(frame)
    if mapping.get("timestamp") is None or mapping.get("power_generation") is None:
        raise ValueError(
            "Could not find a timestamp column and an AC power column. "
            "Use the data explorer to check the headers."
        )
    return mapped, mapping


def describe_mapping(mapping: dict[str, str | None]) -> pd.DataFrame:
    rows = []
    for internal, source in mapping.items():
        rows.append(
            {
                "internal_name": internal,
                "source_column": source if source else "unavailable",
                "available": source is not None,
            }
        )
    return pd.DataFrame(rows)
