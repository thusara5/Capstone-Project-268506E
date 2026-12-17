from pathlib import Path
import ast

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "Uncertainty-aware-inventory-forecasting"


def test_project_directory():
    assert PROJECT.is_dir()


def test_app_exists():
    assert (PROJECT / "app.py").is_file()


def test_requirements_exists():
    assert (PROJECT / "requirements.txt").is_file()


def test_source_directory():
    assert (PROJECT / "src").is_dir()


def test_results_directory():
    assert (PROJECT / "results").is_dir()


def test_app_syntax():
    source = (PROJECT / "app.py").read_text(
        encoding="utf-8-sig"
    )
    ast.parse(source)


def test_source_syntax():
    files = list((PROJECT / "src").rglob("*.py"))
    assert files, "No Python source files found"

    for file in files:
        ast.parse(
            file.read_text(encoding="utf-8-sig"),
            filename=str(file)
        )


def test_architecture_exists():
    assert (
        PROJECT / "assets" /
        "system_architecture_final.png"
    ).is_file()