"""Checks on the website: the two languages correspond, listings exist and
are current, and every page and every demo loads without errors."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
LANGUAGES = ["en", "hu"]
CHAPTERS = re.search(r"CHAPTERS = \[(.*?)\]", (SITE / "js/main.js").read_text()).group(1).replace("'", "").replace(" ", "").split(",")
DEMOS = re.findall(r"^\s*'([\w-]+)': \(\) => import", (SITE / "js/demo.js").read_text(), flags=re.M)
# Demos that run an image model: slower, and they need site/models/*.onnx.
IMAGE_DEMOS = {"sampling-image", "guidance-image", "arch-compare", "text-to-image", "sketch", "sdedit", "inpaint"}


def string_keys(lang):
    return re.findall(r"^\s*'([^']+)':", (SITE / f"js/strings/{lang}.js").read_text(), flags=re.M)


def structure(lang, chapter):
    """The sequence of demos, listings, headings and formulas of a chapter: the part that must not depend on the language."""
    html = (SITE / "content" / lang / f"{chapter}.html").read_text()
    items = []
    for match in re.finditer(r"<gd-demo[^>]*>|<gd-code[^>]*>|<h[123]|\$\$.*?\$\$|\$[^$]+\$", html, flags=re.S):
        token = match.group(0)
        items.append(re.sub(r"\s+", " ", token) if token.startswith(("<gd", "$")) else token)
    return items


def test_chapter_and_demo_lists():
    assert len(CHAPTERS) == 9 and len(DEMOS) >= 15
    for name in DEMOS:
        assert (SITE / "js/demos" / f"{name}.js").exists(), name


def test_string_tables_have_the_same_keys_and_no_duplicates():
    en, hu = string_keys("en"), string_keys("hu")
    assert len(en) == len(set(en)) and len(hu) == len(set(hu)), "duplicate key"
    assert set(en) == set(hu), set(en) ^ set(hu)
    for name in DEMOS:
        assert f"demo.{name}.title" in en, name


def test_strings_used_by_the_code_exist():
    keys = set(string_keys("en"))
    for path in (SITE / "js").rglob("*.js"):
        for key in re.findall(r"\b(?:t|tr)\('([\w.\-]+)'", path.read_text()):
            assert key in keys, f"{path.name}: {key}"


@pytest.mark.parametrize("chapter", CHAPTERS)
def test_languages_have_the_same_structure(chapter):
    assert structure("en", chapter) == structure("hu", chapter)


def test_listings_and_demos_referenced_in_the_text_exist():
    snippets = json.loads((SITE / "data/snippets.json").read_text())
    for lang in LANGUAGES:
        for chapter in CHAPTERS:
            html = (SITE / "content" / lang / f"{chapter}.html").read_text()
            for name in re.findall(r'<gd-code snippet="(\w+)"', html):
                assert name in snippets, f"{lang}/{chapter}: snippet {name}"
            for name in re.findall(r'<gd-demo name="([\w-]+)"', html):
                assert name in DEMOS, f"{lang}/{chapter}: demo {name}"
            assert html.count("<gd-code") == html.count("</gd-code>") and html.count("<gd-demo") == html.count("</gd-demo>")


def test_every_demo_appears_in_the_text():
    text = "".join((SITE / "content/en" / f"{c}.html").read_text() for c in CHAPTERS)
    for name in DEMOS:
        assert f'<gd-demo name="{name}"' in text, name


def test_snippets_file_is_current():
    subprocess.run([sys.executable, "-m", "tools.build_snippets", "--check"], cwd=ROOT, check=True)


# ------------------------------------------------------------------ browser

IGNORED = ("No available adapters",)  # headless Chromium has no WebGPU adapter; the code falls back to WebAssembly


def open_page(browser, url, wait_for):
    page = browser.new_page(viewport={"width": 1100, "height": 900})
    problems = []
    page.on("pageerror", lambda e: problems.append(f"exception: {e}"))
    page.on("console", lambda m: problems.append(f"{m.type}: {m.text}")
            if m.type in ("error", "warning") and not any(s in m.text for s in IGNORED) else None)
    page.on("requestfailed", lambda r: problems.append(f"request failed: {r.url}"))
    page.on("response", lambda r: problems.append(f"{r.status}: {r.url}") if r.status >= 400 else None)
    page.goto(url)
    page.wait_for_selector(wait_for, timeout=60000)
    return page, problems


@pytest.mark.browser
@pytest.mark.parametrize("lang", LANGUAGES)
def test_course_page_loads(browser, server, lang):
    page, problems = open_page(browser, f"{server}/site/index.html?lang={lang}", "html[data-ready]")
    assert page.locator("section[id] > h2").count() == len(CHAPTERS) - 1
    assert page.locator(".katex").count() > 50
    assert page.locator(".katex-error").count() == 0
    assert page.locator("gd-code").count() == page.locator("gd-code pre").count() > 20  # every listing rendered
    assert page.evaluate("document.documentElement.lang") == lang
    page.close()
    assert not problems, problems


@pytest.mark.browser
@pytest.mark.parametrize("lang", LANGUAGES)
@pytest.mark.parametrize("name", DEMOS)
def test_demo_runs_alone(browser, server, name, lang):
    if name in IMAGE_DEMOS and not (SITE / "models/manifest.json").exists():
        pytest.skip("no exported models")
    query = "&steps=4" if name in IMAGE_DEMOS else ""
    page, problems = open_page(browser, f"{server}/site/embed.html?demo={name}&lang={lang}{query}", "gd-demo .demo-body > *")
    page.wait_for_timeout(1500)
    if name in IMAGE_DEMOS:  # wait until the first run has finished: the button shows its idle label again
        page.wait_for_function("document.querySelector('button.primary') && !['Stop', 'Leállítás'].includes(document.querySelector('button.primary').textContent)", timeout=120000)
    assert page.locator(".demo-error").count() == 0
    assert page.locator(".demo-title").inner_text().strip() not in ("", f"demo.{name}.title")
    text = page.locator("gd-demo").inner_text()
    assert not re.search(r"\b(demo|opt|ui)\.[\w.-]+", text), f"untranslated key in: {text[:200]}"
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "horizontal overflow"
    page.close()
    assert not problems, problems


@pytest.mark.browser
def test_gallery_lists_every_demo(browser, server):
    page, problems = open_page(browser, f"{server}/site/gallery.html?lang=en", "html[data-ready]")
    assert page.locator(".gallery-item").count() == len(DEMOS)
    page.close()
    assert not problems, problems
