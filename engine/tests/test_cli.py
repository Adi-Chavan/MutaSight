import json
import subprocess
import sys
from pathlib import Path

from mutasight.cli import main


def test_cli_success_writes_outputs(make_slide, tmp_path: Path, capsys) -> None:
    slide = make_slide()
    out = tmp_path / "out"
    code = main(["inspect", str(slide), "--out-dir", str(out), "--max-source-pixels", "400000"])
    assert code == 0
    assert (out / "slide.inspection.json").is_file()
    assert (out / "slide.preview.png").is_file()
    assert "slide.inspection.json" in capsys.readouterr().out


def test_cli_unsupported_input_exits_2_with_message(tmp_path: Path, capsys) -> None:
    bogus = tmp_path / "bad.tif"
    bogus.write_text("nope")
    code = main(["inspect", str(bogus), "--out-dir", str(tmp_path / "out")])
    assert code == 2
    assert "bad.tif" in capsys.readouterr().err


def test_cli_unsupported_preview_exits_3_but_writes_json(
    make_slide, tmp_path: Path, capsys
) -> None:
    slide = make_slide()
    out = tmp_path / "out"
    code = main(["inspect", str(slide), "--out-dir", str(out), "--max-source-pixels", "1000"])
    assert code == 3
    assert (
        json.loads((out / "slide.inspection.json").read_text())["preview"]["status"]
        == "unsupported"
    )
    assert "preview" in capsys.readouterr().err.lower()


def test_module_entry_point_runs_as_subprocess(make_slide, tmp_path: Path) -> None:
    slide = make_slide()
    out = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, "-m", "mutasight", "inspect", str(slide), "--out-dir", str(out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (out / "slide.preview.png").is_file()
