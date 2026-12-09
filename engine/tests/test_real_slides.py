"""Opt-in checks on the real CAMELYON16 fixtures. Run with: pytest -m real_slide -s"""

import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import pytest

FIXTURES = Path(__file__).resolve().parents[2] / "data" / "fixtures"
SLIDES = ["tumor_002", "normal_004"]

pytestmark = pytest.mark.real_slide


@pytest.mark.parametrize("name", SLIDES)
def test_real_slide_inspection(name: str, tmp_path: Path) -> None:
    slide = FIXTURES / f"{name}.tif"
    if not slide.is_file():
        pytest.skip(f"fixture missing: {slide}")
    script = Path(__file__).resolve().parents[1] / "inspect_slide.py"
    cmd = [sys.executable, str(script), str(slide), "--out-dir", str(tmp_path)]
    start = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elapsed = time.perf_counter() - start
    assert proc.returncode == 0, proc.stderr
    report = json.loads((tmp_path / f"{name}.inspection.json").read_text())
    child_peak_mb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    print(
        f"\n{name}: preview level {report['preview']['level']} "
        f"{report['preview']['width']}x{report['preview']['height']} "
        f"wall={elapsed:.1f}s reported_peak_rss={report['run']['peak_rss_mb']:.0f}MB "
        f"(children max {child_peak_mb:.0f}MB) "
        f"calibration={report['calibration']['x']['status']}"
    )
    assert len(report["levels"]) == 10
    assert report["preview"]["status"] == "ok"


def test_real_tissue_mask(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[1] / "tissue.py"
    for name, annotated in [("tumor_002", True), ("normal_004", False)]:
        slide = FIXTURES / f"{name}.tif"
        if not slide.is_file():
            pytest.skip(f"fixture missing: {slide}")
        cmd = [sys.executable, str(script), str(slide), "--out-dir", str(tmp_path)]
        if annotated:
            cmd += ["--annotation", str(FIXTURES / f"{name}.xml")]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr
        report = json.loads((tmp_path / f"{name}.tissue.json").read_text())
        m = report["metrics"]
        print(
            f"\n{name}: tissue {100 * m['tissue_fraction']:.2f}% of area, "
            f"{m['tissue_components']} pieces, rejected {m['rejected_area_level0_px2']:.3g} px2, "
            f"elapsed {report['run']['elapsed_seconds']:.1f}s "
            f"peak {report['run']['peak_rss_mb']:.0f}MB"
            + (f", tumor retained {m['tumor_retained_fraction']:.4f}" if annotated else "")
        )
        assert 0.005 < m["tissue_fraction"] < 0.2
        if annotated:
            assert m["tumor_retained_fraction"] >= 0.95


def test_real_tiling(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[1] / "tiling.py"
    for name, annotated in [("tumor_002", True), ("normal_004", False)]:
        slide = FIXTURES / f"{name}.tif"
        if not slide.is_file():
            pytest.skip(f"fixture missing: {slide}")
        cmd = [sys.executable, str(script), str(slide), "--out-dir", str(tmp_path)]
        cmd += ["--read-tiles", "32"]
        if annotated:
            cmd += ["--annotation", str(FIXTURES / f"{name}.xml")]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr
        r = json.loads((tmp_path / f"{name}.tiles.json").read_text())
        cal = r["calibration"]
        assert cal["um_per_pixel_x"] == pytest.approx(0.243094)
        assert cal["alternatives"][0]["um_per_pixel_x"] == pytest.approx(0.243902)
        print(
            f"\n{name}: {r['tiles']['kept']} of {r['grid']['cells_total']} cells kept, "
            f"elapsed {r['run']['elapsed_seconds']:.1f}s peak {r['run']['peak_rss_mb']:.0f}MB"
        )
        assert 0.5 < r["tissue"]["covered_by_kept_tiles_fraction"] <= 1
        if annotated:
            t = r["tumor_retention"]
            assert t["lesions_total"] >= 1 and t["lesions_missed"] == 0
            assert t["pixel_retained_fraction"] >= 0.95


def test_real_views_at_different_scales_show_the_same_tissue() -> None:
    """The fine view must match the centre of the coarse view better at zero shift than at any
    shift of up to 3 coarse pixels, and must match an unresampled level-0 read of its footprint."""
    import cv2
    import numpy as np
    import openslide

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tiling import read_view
    from wsi import resolve_calibration

    slide_path = FIXTURES / "tumor_002.tif"
    if not slide_path.is_file():
        pytest.skip(f"fixture missing: {slide_path}")

    def corr(a, b) -> float:
        return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])

    with openslide.OpenSlide(str(slide_path)) as slide:
        cal = resolve_calibration(dict(slide.properties), list(slide.level_dimensions))
        um = (cal["um_per_pixel_x"], cal["um_per_pixel_y"])
        for center in [(47000.0, 103500.0), (30000.0, 100000.0)]:
            fine, _, _ = read_view(slide, center, 256, 0.5, um)
            coarse, _, _ = read_view(slide, center, 256, 2.0, um)
            small = cv2.resize(fine, (64, 64), interpolation=cv2.INTER_AREA).astype(float).mean(2)
            gray = coarse.astype(float).mean(axis=2)  # fine view = central 64 of the coarse 256
            scores = {
                (dx, dy): corr(gray[96 + dy : 160 + dy, 96 + dx : 160 + dx], small)
                for dx in range(-3, 4)
                for dy in range(-3, 4)
            }
            best = max(scores, key=scores.get)
            fov = round(256 * 0.5 / um[0])
            direct = slide.read_region(
                (round(center[0] - fov / 2), round(center[1] - fov / 2)), 0, (fov, fov)
            ).convert("RGB")
            direct = cv2.resize(np.asarray(direct), (64, 64), interpolation=cv2.INTER_AREA)
            direct_corr = corr(direct.astype(float).mean(2), small)
            print(
                f"\n{center}: zero-shift {scores[(0, 0)]:.3f}, best shift {best}, "
                f"direct level-0 read {direct_corr:.3f}"
            )
            assert best == (0, 0)
            assert scores[(0, 0)] > 0.8
            assert direct_corr > 0.97
