"""Check tracked text for machine paths, attribution, and banned prose."""

import ast
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    "machine path": r"[/]Users/|[/]home/(?!runner)[a-z]|[/]private/tmp|/data\d+/|C:\\Users",
    "AI mention": r"Co-Authored-By|Generated with|Claude|Anthropic|ChatGPT|\bGPT\b|OpenAI|Gemini|Codex|Copilot",
}


def _tracked():
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
    ).stdout.decode()
    return [p for p in out.split("\0") if p and p != Path(__file__).relative_to(ROOT).as_posix()]


def test_tracked_text_is_clean():
    bad = []
    for rel in _tracked():
        try:
            text = (ROOT / rel).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for name, pattern in PATTERNS.items():
            for m in re.finditer(pattern, text):
                bad.append(f"{rel}: {name}: {m.group(0)}")
    assert not bad, "\n".join(bad[:20])


PROSE_WORDS = re.compile(
    r"\b(?:delve|leverag\w*|utiliz\w*|robust\w*|cutting[- ]edge|seamless\w*"
    r"|powerful|comprehensive\w*|it'?s worth noting|in order to|state[- ]of[- ]the[- ]art"
    r"|best[- ]in[- ]class|production[- ]ready|flagship|headline|first[- ]class|demonstrably"
    r"|pivotal|holistic|streamlin\w*|ecosystems?|landscapes?|synergy|moreover|furthermore"
    r"|additionally|not\s+just)\b",
    re.IGNORECASE,
)

GERUND_TAIL = re.compile(
    r",\s+(?:allowing|enabling|ensuring|giving|making|providing|reducing|yielding)"
    r"\s+(?:a|an|the|each|every|it|them|this|that|you|users|callers|us|both)\b",
    re.IGNORECASE,
)
EXCLAMATION = re.compile(r"(?<!\w)!(?!\[|=)|\w!(?=[\s.,;:)\"']|$)")


def _prose_lines(text, *, rst):
    fence = None
    indent = None
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        leading = len(line) - len(line.lstrip())
        if indent is not None:
            if not stripped or leading > indent:
                continue
            indent = None
        if rst and (re.match(r"\.\. (?:code(?:-block)?|sourcecode|math|raw)::", stripped)
                    or stripped.endswith("::")):
            indent = leading
        if fence is None and stripped.startswith("$$") and stripped.count("$$") == 2:
            continue
        marker = re.match(r"^(`{3,}|~{3,}|\$\$)", stripped)
        if marker:
            token = marker[0][0]
            if fence is None:
                fence = token
            elif fence == token:
                fence = None
            continue
        if fence is None:
            line = re.sub(r"``[^`]*``|`[^`]*`|\$[^$]*\$", "", line)
            line = re.sub(r"(?<=\])\([^)]*\)|(?<=\|)\s*—\s*(?=\|)", "", line)
            yield lineno, line


def test_prose_is_clean():
    bad = []
    for rel in _tracked():
        path = ROOT / rel
        if path.suffix in {".md", ".rst"} and (
            rel == "README.md" or rel.startswith(("docs/", "examples/"))
        ):
            parts = [(0, path.read_text(encoding="utf-8"), path.suffix == ".rst")]
        elif path.suffix == ".py" and rel.startswith(("examples/", "src/booz_xform_jax/", "benchmarks/")):
            parts = [
                (node.body[0].lineno - 1, doc, True)
                for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and (doc := ast.get_docstring(node, clean=True))
            ]
        else:
            continue
        for offset, text, rst in parts:
            previous, previous_line = "", 0
            for lineno, line in _prose_lines(text, rst=rst):
                prefix = previous + " " if lineno == previous_line + 1 else ""
                issue = None
                if hit := PROSE_WORDS.search(line):
                    issue = hit[0]
                elif "—" in line:
                    issue = "em dash"
                elif EXCLAMATION.search(line):
                    issue = "exclamation mark"
                elif any(match.end() > len(prefix) for match in GERUND_TAIL.finditer(prefix + line)):
                    issue = "trailing gerund phrase"
                if issue:
                    bad.append(f"{rel}:{offset + lineno}: {issue}")
                previous, previous_line = line, lineno
    assert not bad, "\n".join(bad)


def test_prose_resumes_after_a_single_line_math_block():
    text = "Before math.\n$$x = 1$$\nAfter math."
    assert list(_prose_lines(text, rst=False)) == [(1, "Before math."), (3, "After math.")]


# Titles from the publisher records of the DOIs the documentation cites.
DOI_TITLES = {
    "10.1063/1.863297": "Plasma equilibrium with rational magnetic surfaces",
    "10.1088/0741-3335/42/6/303": "Ballooning stability optimization of low-aspect-ratio stellarators",
}


def test_doi_links_name_the_cited_paper():
    links = []
    for rel in _tracked():
        if rel.endswith((".rst", ".md")):
            text = " ".join((ROOT / rel).read_text(encoding="utf-8").split())
            links += [(rel, doi, title) for title, doi in re.findall(r"`([^`<]+?) <https://doi\.org/([^>]+)>`_", text)]
    assert links
    bad = [f"{rel}: {doi} is not {title!r}" for rel, doi, title in links if DOI_TITLES.get(doi) != title]
    assert not bad, "\n".join(bad)
