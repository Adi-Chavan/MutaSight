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
