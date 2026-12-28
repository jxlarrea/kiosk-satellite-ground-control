"""The web app's files, as a browser reads them."""

from __future__ import annotations

import re
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent / "ground_control" / "web"
CSS = WEB / "app.css"
SCRIPTS = {p.relative_to(WEB).as_posix(): p.read_text() for p in sorted(WEB.rglob("*.js"))}
IMPORT = re.compile(r'^import \{([^}]+)\} from "([^"]+)"', re.M)
EXPORT = re.compile(r"^export (?:async )?(?:const|let|function|class) (\w+)", re.M)


def _rules() -> tuple[list[str], list[int]]:
    """The selector of every top-level rule, and the lines with a closing brace that closes nothing."""
    text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group().count("\n"), CSS.read_text(), flags=re.S)
    selectors, stray, depth, start, line = [], [], 0, 0, 1
    for i, ch in enumerate(text):
        if ch == "\n":
            line += 1
        elif ch == "{":
            if depth == 0:
                selectors.append(text[start:i].strip())
            depth += 1
        elif ch == "}":
            if depth == 0:
                stray.append(line)
            else:
                depth -= 1
            if depth == 0:
                start = i + 1
    assert depth == 0, "a block is never closed"
    return selectors, stray


def test_no_closing_brace_closes_nothing():
    """A browser reads a stray closing brace as the start of the next rule's
    selector and drops that rule. One before ``.toast`` left every short
    message as plain text under the footer (#14)."""
    assert _rules()[1] == []


def test_short_messages_float_over_the_page():
    selectors, _ = _rules()
    assert ".toast" in selectors
    toast = re.search(r"^\.toast \{([^}]*)\}", CSS.read_text(), flags=re.M).group(1)
    assert "position: fixed" in toast and "z-index" in toast


def test_session_page_labels_ks_aec_and_legacy_gtcrn():
    session_js = (CSS.parent / "pages" / "session.js").read_text()
    assert 'ks_aec: "KS-AEC"' in session_js
    assert 'gtcrn: "GTCRN"' in session_js


def test_every_import_is_exported():
    """There is no build step: a wrong name leaves a page blank in the browser."""
    for name, text in SCRIPTS.items():
        for names, source in IMPORT.findall(text):
            target = (WEB / name).parent.joinpath(source).resolve().relative_to(WEB).as_posix()
            assert target in SCRIPTS, f"{name} imports {source}, which doesn't exist"
            exported = set(EXPORT.findall(SCRIPTS[target]))
            for one in names.split(","):
                assert one.split(" as ")[0].strip() in exported, f"{name} imports {one.strip()} from {source}"


def test_no_script_imports_the_shell():
    """index.html loads app.js with a version in its address. An import without
    it is another module to the browser and runs the whole app twice."""
    for name, text in SCRIPTS.items():
        assert not re.search(r'from "[./]*app\.js', text), name


def test_the_version_in_the_addresses_is_the_same():
    versions = set(re.findall(r"\?v=(\w+)", (WEB / "index.html").read_text() + SCRIPTS["app.js"]))
    assert len(versions) == 1


def test_every_page_in_the_shell_exists():
    pages = set(re.findall(r"\./(pages/\w+\.js)", SCRIPTS["app.js"]))
    assert pages and pages <= set(SCRIPTS)


def test_every_icon_exists():
    paths = re.search(r"const PATHS = \{(.*?)\n\};", SCRIPTS["ui.js"], flags=re.S).group(1)
    known = set(re.findall(r"^  (\w+):", paths, flags=re.M))
    for name, text in SCRIPTS.items():
        used = set(re.findall(r'\bicon\("(\w+)"', text)) | set(re.findall(r'\bicon: "(\w+)"', text))
        assert used <= known, f"{name}: {used - known}"


def test_files_to_save_are_not_parsed():
    """api() parses JSON, so a kiosk's backup read with it has no blob to save."""
    for name, text in SCRIPTS.items():
        assert not re.search(r"await \(?await api\([^)]*\)\)\.blob\(\)", text), name


def test_fonts_are_shipped():
    for path in re.findall(r"url\([\"']?([^)\"']+)", CSS.read_text()):
        if not path.startswith("data:"):
            assert (WEB / path).is_file(), path
