"""ASAP (CAMELYON16) polygon annotations in the level-0 frame, and window rasterization.

Semantics (from the CAMELYON16 README): "Tumor" polygons are tumor. "Exclusion" polygons are
non-tumor areas cut out of tumor polygons. Anything not annotated is UNKNOWN: it is neither
tumor nor confirmed normal, so it is not valid supervision on its own.
"""

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.validation import make_valid

from wsi import Window

GROUPS = ("Tumor", "Exclusion")
DEFAULT_MAX_MASK_PIXELS = 16_000_000


class AnnotationError(Exception):
    """The annotation file cannot be trusted as ground truth."""


@dataclass(frozen=True)
class Annotation:
    name: str
    group: str
    points: tuple[tuple[float, float], ...]  # level-0 pixels, X right, Y down


@dataclass(frozen=True)
class Masks:
    """Boolean arrays indexed [y, x]."""

    tumor: np.ndarray
    valid_supervision: np.ndarray  # True where the label is known (tumor or exclusion)


def load_asap_xml(path: Path) -> list[Annotation]:
    path = Path(path)
    if not path.is_file():
        raise AnnotationError(f"{path} does not exist or is not a file")
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as e:
        raise AnnotationError(f"{path.name} is not valid XML: {e}") from e
    if root.tag != "ASAP_Annotations":
        raise AnnotationError(f"{path.name} is not an ASAP annotation file (root <{root.tag}>)")

    result = []
    for node in root.findall("./Annotations/Annotation"):
        name = node.get("Name", "")
        if node.get("Type") != "Polygon":
            raise AnnotationError(f"{name!r}: unsupported annotation type {node.get('Type')!r}")
        group = node.get("PartOfGroup", "")
        if group not in GROUPS:
            raise AnnotationError(f"{name!r}: unknown group {group!r}, expected one of {GROUPS}")
        coords = node.findall("./Coordinates/Coordinate")
        try:
            coords.sort(key=lambda c: int(c.get("Order", "0")))
            points = tuple((float(c.get("X")), float(c.get("Y"))) for c in coords)
        except (TypeError, ValueError) as e:
            raise AnnotationError(f"{name!r}: invalid coordinate ({e})") from e
        if len(points) < 3:
            raise AnnotationError(f"{name!r}: a polygon needs at least 3 points")
        if not all(math.isfinite(v) for p in points for v in p):
            raise AnnotationError(f"{name!r}: coordinates must be finite")
        result.append(Annotation(name, group, points))
    return result


def _geometry(annotation: Annotation):  # noqa: ANN202
    """Polygon repaired if self-intersecting (bow-ties become their parts)."""
    polygon = Polygon(annotation.points)
    return polygon if polygon.is_valid else make_valid(polygon)


def check_annotations(
    annotations: list[Annotation], slide_size: tuple[int, int]
) -> list[dict[str, str]]:
    """Problems worth knowing about before using the annotations as ground truth."""
    w, h = slide_size
    issues = []
    for a in annotations:
        if any(not (0 <= x <= w and 0 <= y <= h) for x, y in a.points):
            issues.append({"annotation": a.name, "issue": "out_of_bounds"})
        geometry = _geometry(a)
        if geometry.area == 0:
            issues.append({"annotation": a.name, "issue": "zero_area"})
        elif not Polygon(a.points).is_valid:
            issues.append({"annotation": a.name, "issue": "invalid_geometry"})
    return issues


def tumor_area(annotations: list[Annotation]) -> float:
    """Level-0 pixel area of tumor polygons minus exclusions."""
    tumor = shapely.union_all([_geometry(a) for a in annotations if a.group == "Tumor"])
    cut = shapely.union_all([_geometry(a) for a in annotations if a.group == "Exclusion"])
    return float(tumor.difference(cut).area)


def tumor_lesions(annotations: list[Annotation]) -> list[Polygon]:
    """Connected pieces of tumor (Tumor minus Exclusion), ordered by position so runs repeat.

    A lesion is a connected piece of the final tumor region, so overlapping polygons merge and an
    exclusion that cuts a polygon in two gives two lesions.
    """
    tumor = shapely.union_all([_geometry(a) for a in annotations if a.group == "Tumor"])
    cut = shapely.union_all([_geometry(a) for a in annotations if a.group == "Exclusion"])
    parts = shapely.get_parts(tumor.difference(cut))
    lesions = [g for g in parts if g.geom_type == "Polygon" and g.area > 0]
    return sorted(lesions, key=lambda g: g.bounds)


def _inside(geometry, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:  # noqa: ANN001
    """Which (x, y) grid points lie inside the geometry. Only the bounding box is evaluated."""
    out = np.zeros((len(ys), len(xs)), dtype=bool)
    if geometry.is_empty:
        return out
    minx, miny, maxx, maxy = geometry.bounds
    i0, i1 = np.searchsorted(xs, minx, "left"), np.searchsorted(xs, maxx, "right")
    j0, j1 = np.searchsorted(ys, miny, "left"), np.searchsorted(ys, maxy, "right")
    if i0 >= i1 or j0 >= j1:
        return out
    gx, gy = np.meshgrid(xs[i0:i1], ys[j0:j1])
    out[j0:j1, i0:i1] = shapely.contains_xy(geometry, gx, gy)
    return out


def rasterize_window(
    annotations: list[Annotation],
    window: Window,
    size: tuple[int, int],
    max_pixels: int = DEFAULT_MAX_MASK_PIXELS,
) -> Masks:
    """Rasterize one level-0 window to a (width, height) grid, never a whole-slide mask.

    An output pixel is set when its centre lies inside the polygon. Pixel (i, j) covers
    [x0 + i*dx, x0 + (i+1)*dx) with dx = window.width / width, so any scale can be requested.
    """
    width, height = size
    if width <= 0 or height <= 0:
        raise ValueError(f"output size must be positive, got {size}")
    if width * height > max_pixels:
        raise ValueError(f"output {width}x{height} exceeds max_pixels={max_pixels}")
    xs = window.x0 + (np.arange(width) + 0.5) * (window.width / width)
    ys = window.y0 + (np.arange(height) + 0.5) * (window.height / height)

    def union(group: str):  # noqa: ANN202
        return shapely.union_all([_geometry(a) for a in annotations if a.group == group])

    in_tumor = _inside(union("Tumor"), xs, ys)
    in_exclusion = _inside(union("Exclusion"), xs, ys)
    return Masks(tumor=in_tumor & ~in_exclusion, valid_supervision=in_tumor | in_exclusion)
