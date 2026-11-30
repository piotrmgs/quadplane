"""The documentation is executed: code blocks, examples, tables and metadata.

Every fenced ``python`` block of README.md and docs/*.md is run, in order,
within one namespace per file.  A block that is followed by a fenced
``output`` block must print exactly that text.
"""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import io
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import quadplane
from quadplane import ORBIT_IDS_REAL, Field, critical_type, orbit_info, orbit_representative

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
EXAMPLES = sorted((ROOT / "examples").glob("*.py"))

FENCE = re.compile(r"^```(\w*)\n(.*?)^```$", re.MULTILINE | re.DOTALL)

pytestmark = pytest.mark.skipif(
    not (ROOT / "README.md").exists(), reason="documentation files are not available"
)


def _blocks(path: Path) -> list[tuple[str, str]]:
    return [(m.group(1), m.group(2)) for m in FENCE.finditer(path.read_text(encoding="utf-8"))]


@pytest.mark.parametrize("path", DOCUMENTS, ids=lambda p: p.name)
def test_code_blocks_run_and_print_the_documented_output(path: Path) -> None:
    pytest.importorskip("sympy")
    blocks = _blocks(path)
    namespace: dict[str, object] = {"__name__": "__docs__"}
    for index, (language, code) in enumerate(blocks):
        if language != "python":
            continue
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            exec(compile(code, f"{path.name}[block {index}]", "exec"), namespace)
        if index + 1 < len(blocks) and blocks[index + 1][0] == "output":
            assert stream.getvalue() == blocks[index + 1][1], f"{path.name}, block {index}"


def test_every_document_with_output_blocks_has_code() -> None:
    for path in DOCUMENTS:
        languages = [language for language, _ in _blocks(path)]
        for i, language in enumerate(languages):
            if language == "output":
                assert i > 0 and languages[i - 1] == "python", path.name


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_examples_run(path: Path) -> None:
    if "import sympy" in path.read_text(encoding="utf-8"):
        pytest.importorskip("sympy")
    env_path = str(ROOT / "src")
    proc = subprocess.run(
        [sys.executable, str(path)],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": env_path},
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip()


def _catalog_row(orbit_id: str) -> str:
    info = orbit_info(orbit_id, field=Field.REAL)
    f = orbit_representative(orbit_id)
    kind = critical_type(f).replace("_", " ")
    mu = "-" if info.mu is None else str(info.mu)
    return f"| {orbit_id} | `{f}` | {kind} | {info.dimension} | {mu} |"


@pytest.mark.parametrize("name", ["README.md", "docs/orbits.md"])
def test_orbit_table_matches_the_catalog(name: str) -> None:
    text = (ROOT / name).read_text(encoding="utf-8")
    for orbit_id in ORBIT_IDS_REAL:
        assert _catalog_row(orbit_id) in text, orbit_id


def test_api_reference_lists_every_public_name() -> None:
    text = (ROOT / "docs" / "api.md").read_text(encoding="utf-8")
    missing = [name for name in quadplane.__all__ if f"`{name}" not in text]
    assert not missing


def _split_parameters(text: str) -> list[str]:
    """Names of the parameters in ``a, b=(0, 0), *, c=None`` (without the bare ``*``)."""
    parts, depth, current = [], 0, ""
    for ch in text:
        if ch == "," and depth == 0:
            parts.append(current)
            current = ""
            continue
        depth += ch in "([{"
        depth -= ch in ")]}"
        current += ch
    parts.append(current)
    names = [part.split("=")[0].strip() for part in parts]
    return [name for name in names if name and name != "*"]


def test_api_reference_shows_the_actual_signatures() -> None:
    text = (ROOT / "docs" / "api.md").read_text(encoding="utf-8")
    checked = 0
    for name in quadplane.__all__:
        obj = getattr(quadplane, name)
        documented = [
            _split_parameters(m.group(1))
            for m in re.finditer(rf"`{re.escape(name)}\(([^`]*)\)`", text)
        ]
        if inspect.isfunction(obj):
            expected = list(inspect.signature(obj).parameters)
        elif dataclasses.is_dataclass(obj) and documented:
            expected = [f.name for f in dataclasses.fields(obj)]
        else:
            continue
        assert expected in documented, name
        checked += 1
    assert checked >= 30


def test_version_is_the_same_everywhere() -> None:
    version = quadplane.__version__
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert re.search(rf"^## {re.escape(version)} ", changelog, re.MULTILINE)
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert re.search(rf'^version: "?{re.escape(version)}"?$', citation, re.MULTILINE)
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'path = "src/quadplane/__init__.py"' in pyproject
