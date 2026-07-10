"""Parser for TA Instruments TRIOS text exports.

TRIOS exports vary across instrument versions and export selections.  The
parser intentionally uses permissive header matching and preserves all numeric
columns while exposing a stable set of canonical signals.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np


CANONICAL_SIGNALS = (
    "time_min",
    "temperature_c",
    "weight_pct",
    "weight_mg",
    "weight_change_pct",
    "dtg_instrument_pct_per_c",
    "heat_flow_w_g",
    "temperature_rate_c_min",
    "step_time_min",
    "sample_flow_ml_min",
    "balance_flow_ml_min",
    "setpoint_c",
    "temperature_difference_c",
)


@dataclass
class ParsedTGA:
    metadata: dict[str, Any]
    signals: dict[str, np.ndarray | None]
    units: dict[str, str | None]
    raw_columns: dict[str, np.ndarray] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def row_count(self) -> int:
        for value in self.signals.values():
            if value is not None:
                return len(value)
        return 0

    @property
    def has_instrument_dtg(self) -> bool:
        value = self.signals.get("dtg_instrument_pct_per_c")
        return value is not None and bool(np.isfinite(value).any())

    def available_signals(self) -> dict[str, bool]:
        return {
            key: value is not None and bool(np.isfinite(value).any())
            for key, value in self.signals.items()
        }


def _norm(value: str) -> str:
    value = value.lower().replace("°", "").replace("%", " pct ")
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())


def _metadata(lines: list[str], filename: str) -> dict[str, Any]:
    result: dict[str, Any] = {
        "filename": filename,
        "sample_name": None,
        "sample_mass_mg": None,
        "run_date": None,
        "procedure": None,
    }
    aliases = {
        "sample_name": ("sample name", "sample"),
        "sample_mass_mg": ("sample mass", "size"),
        "run_date": ("run date", "date"),
        "procedure": ("procedure", "method"),
    }
    for line in lines:
        stripped = line.strip().lstrip("#;")
        if not stripped:
            continue
        parts = re.split(r"\t|,|: ?", stripped, maxsplit=1)
        if len(parts) != 2:
            continue
        key, value = _norm(parts[0]), parts[1].strip().strip('"')
        for target, names in aliases.items():
            if key in names:
                if target == "sample_mass_mg":
                    match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", value)
                    if match:
                        result[target] = float(match.group())
                else:
                    result[target] = value or None
                break
    return result


def _delimiter(line: str) -> str:
    counts = {"\t": line.count("\t"), ",": line.count(","), ";": line.count(";")}
    delimiter = max(counts, key=counts.get)
    return delimiter if counts[delimiter] else "\t"


def _cells(line: str, delimiter: str) -> list[str]:
    return [cell.strip().strip('"') for cell in next(csv.reader([line], delimiter=delimiter))]


def _looks_like_header(cells: list[str]) -> bool:
    normalized = [_norm(cell) for cell in cells]
    has_temperature = any("temperature" in cell and "rate" not in cell and "difference" not in cell for cell in normalized)
    has_time = any(cell == "time" or cell.endswith(" time") for cell in normalized)
    has_weight = any("weight" in cell for cell in normalized)
    return len(cells) >= 2 and has_temperature and (has_time or has_weight)


def _find_table(lines: list[str]) -> tuple[int, str]:
    step_positions = [i for i, line in enumerate(lines) if re.match(r"^\s*\[?step(?:\s+\d+)?\]?\s*$", line, re.I)]
    starts = step_positions or [0]
    for start in starts:
        for index in range(start + 1, min(len(lines), start + 30)):
            delimiter = _delimiter(lines[index])
            if _looks_like_header(_cells(lines[index], delimiter)):
                return index, delimiter
    for index, line in enumerate(lines):
        delimiter = _delimiter(line)
        if _looks_like_header(_cells(line, delimiter)):
            return index, delimiter
    raise ValueError("Could not locate a TRIOS [step] table header containing temperature and time/weight.")


def _is_units_row(cells: list[str]) -> bool:
    if not cells:
        return False
    numeric = sum(bool(re.fullmatch(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", cell)) for cell in cells if cell)
    hints = ("min", "c", "mg", "%", "w/g", "ml/min", "c/min", "1/c", "%/c")
    return numeric == 0 and any(any(hint in cell.lower().replace("°", "") for hint in hints) for cell in cells)


def _match_column(name: str, unit: str) -> str | None:
    n = _norm(name)
    u = _norm(unit)
    if n == "time" or n == "time min":
        return "time_min"
    if "step time" in n:
        return "step_time_min"
    if "temperature rate" in n or "heating rate" in n:
        return "temperature_rate_c_min"
    if "set point" in n and "temperature" in n:
        return "setpoint_c"
    if "temperature difference" in n or n in {"delta t", "temperature delta"}:
        return "temperature_difference_c"
    if n == "temperature" or n.startswith("temperature c"):
        return "temperature_c"
    if "deriv" in n and "weight" in n or n in {"dtg", "derivative weight"}:
        return "dtg_instrument_pct_per_c"
    if "weight change" in n:
        return "weight_change_pct"
    if "weight" in n and ("mg" in n or u == "mg"):
        return "weight_mg"
    if n == "weight" or "weight pct" in n or "weight percent" in n:
        return "weight_pct"
    if "corrected heat flow" in n or "heat flow" in n:
        return "heat_flow_w_g"
    if "sample flow" in n:
        return "sample_flow_ml_min"
    if "balance flow" in n:
        return "balance_flow_ml_min"
    return None


def _to_float(value: str) -> float:
    value = value.strip()
    if not value or value.lower() in {"nan", "--", "n/a"}:
        return np.nan
    try:
        return float(value)
    except ValueError:
        return np.nan


def parse_trios_txt(text: str | bytes, filename: str = "upload.txt", max_rows: int | None = None) -> ParsedTGA:
    """Parse a TRIOS TXT export into metadata and canonical numpy arrays."""
    if isinstance(text, bytes):
        text = text.decode("utf-8-sig", errors="replace")
    else:
        text = text.lstrip("\ufeff")
    lines = text.splitlines()
    if not lines:
        raise ValueError("The uploaded TXT file is empty.")
    header_index, delimiter = _find_table(lines)
    headers = _cells(lines[header_index], delimiter)
    next_index = header_index + 1
    possible_units = _cells(lines[next_index], delimiter) if next_index < len(lines) else []
    has_units = _is_units_row(possible_units)
    units = possible_units if has_units else [""] * len(headers)
    data_start = next_index + 1 if has_units else next_index

    rows: list[list[float]] = []
    for line in lines[data_start:]:
        if not line.strip():
            if rows:
                break
            continue
        cells = _cells(line, delimiter)
        values = [_to_float(cell) for cell in cells[: len(headers)]]
        values.extend([np.nan] * (len(headers) - len(values)))
        if np.isfinite(values).sum() < 2:
            if rows:
                break
            continue
        rows.append(values)
        if max_rows is not None and len(rows) > max_rows:
            raise ValueError(f"TXT data exceeds MAX_ROWS={max_rows}.")
    if not rows:
        raise ValueError("The TRIOS table contains no numeric data rows.")

    matrix = np.asarray(rows, dtype=float)
    raw_columns = {header: matrix[:, i] for i, header in enumerate(headers)}
    signals: dict[str, np.ndarray | None] = {key: None for key in CANONICAL_SIGNALS}
    canonical_units: dict[str, str | None] = {key: None for key in CANONICAL_SIGNALS}
    warnings: list[str] = []
    for i, header in enumerate(headers):
        unit = units[i] if i < len(units) else ""
        canonical = _match_column(header, unit)
        if canonical and signals[canonical] is None:
            signals[canonical] = matrix[:, i]
            canonical_units[canonical] = unit or None

    # Four-column exports often call the percentage channel simply "Weight".
    weight = signals["weight_pct"]
    if weight is not None and canonical_units["weight_pct"] and "mg" in canonical_units["weight_pct"].lower():
        signals["weight_mg"] = weight
        canonical_units["weight_mg"] = canonical_units["weight_pct"]
        signals["weight_pct"] = None
        canonical_units["weight_pct"] = None

    # TRIOS can export Deriv. Weight per minute.  Canonical DTG is per degree C.
    dtg = signals["dtg_instrument_pct_per_c"]
    dtg_unit = (canonical_units["dtg_instrument_pct_per_c"] or "").lower().replace("°", "")
    rate = signals["temperature_rate_c_min"]
    if dtg is not None and "/min" in dtg_unit and "/c" not in dtg_unit:
        if rate is not None:
            converted = np.full_like(dtg, np.nan)
            valid_rate = np.isfinite(rate) & (np.abs(rate) > 1e-12)
            converted[valid_rate] = dtg[valid_rate] / rate[valid_rate]
            signals["dtg_instrument_pct_per_c"] = converted
            canonical_units["dtg_instrument_pct_per_c"] = "%/°C"
            warnings.append("Converted instrument Deriv. Weight from %/min to %/°C using Temperature Rate.")
        else:
            warnings.append("Instrument Deriv. Weight is per minute but Temperature Rate is absent, so %/°C conversion is unavailable.")

    required = ("time_min", "temperature_c", "weight_pct")
    for key in CANONICAL_SIGNALS:
        if signals[key] is None:
            warnings.append(f"Signal '{key}' is absent from this export.")
    missing = [key for key in required if signals[key] is None]
    if missing:
        raise ValueError("Required signal(s) missing: " + ", ".join(missing))
    if signals["dtg_instrument_pct_per_c"] is None:
        warnings.append("Instrument Deriv. Weight is unavailable; calculated DTG will be used.")

    return ParsedTGA(
        metadata=_metadata(lines[:header_index], filename),
        signals=signals,
        units=canonical_units,
        raw_columns=raw_columns,
        warnings=list(dict.fromkeys(warnings)),
    )
