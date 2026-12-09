"""Per-axis physical pixel spacing from slide properties.

Each axis is judged independently. Candidate values come from every known property, and a value is
reported only when all valid candidates agree. Conflicts are surfaced, never silently resolved.
Nominal scanner magnification is deliberately not used.
"""

import math
from dataclasses import dataclass, field
from typing import Literal

Status = Literal["reported", "unavailable", "invalid", "conflicting"]

REL_TOLERANCE = 1e-4  # candidates closer than 0.01% count as agreeing
_MM_TO_UM = 1000.0
_PIIM_LEVEL0 = "philips.PIIM_PIXEL_DATA_REPRESENTATION_SEQUENCE[0].DICOM_PIXEL_SPACING"


@dataclass(frozen=True)
class AxisCalibration:
    status: Status
    um_per_pixel: float | None
    sources: list[dict[str, object]] = field(default_factory=list)


def _positive_float(text: str) -> float | None:
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) and value > 0 else None


def _dicom_spacing_um(text: str) -> tuple[float, float] | None:
    """Parse DICOM PixelSpacing (millimetres, row spacing then column spacing) as (x, y) in um."""
    parts = text.replace('"', " ").split()
    if len(parts) != 2:
        return None
    row, col = (_positive_float(p) for p in parts)
    if row is None or col is None:
        return None
    return col * _MM_TO_UM, row * _MM_TO_UM


def calibration_from_properties(props: dict[str, str]) -> dict[str, AxisCalibration]:
    valid: dict[str, list[dict[str, object]]] = {"x": [], "y": []}
    invalid: dict[str, list[str]] = {"x": [], "y": []}

    for axis in "xy":
        key = f"openslide.mpp-{axis}"
        if key in props:
            value = _positive_float(props[key])
            if value is None:
                invalid[axis].append(key)
            else:
                valid[axis].append({"source": key, "um_per_pixel": value})

    for key in ("philips.DICOM_PIXEL_SPACING", _PIIM_LEVEL0):
        if key not in props:
            continue
        spacing = _dicom_spacing_um(props[key])
        if spacing is None:
            invalid["x"].append(key)
            invalid["y"].append(key)
        else:
            valid["x"].append({"source": key, "um_per_pixel": spacing[0]})
            valid["y"].append({"source": key, "um_per_pixel": spacing[1]})

    result: dict[str, AxisCalibration] = {}
    for axis in "xy":
        sources = valid[axis]
        if not sources:
            status: Status = "invalid" if invalid[axis] else "unavailable"
            result[axis] = AxisCalibration(status, None, [])
            continue
        values = [float(s["um_per_pixel"]) for s in sources]  # type: ignore[arg-type]
        if all(math.isclose(v, values[0], rel_tol=REL_TOLERANCE) for v in values):
            result[axis] = AxisCalibration("reported", values[0], sources)
        else:
            result[axis] = AxisCalibration("conflicting", None, sources)
    return result
