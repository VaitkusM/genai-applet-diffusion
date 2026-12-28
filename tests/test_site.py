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
# Topic files (one per diagram block) plus the page lead.
TOPICS = re.search(r"TOPICS = \[(.*?)\]", (SITE / "js/main.js").read_text(), flags=re.S).group(1).replace("'", "").split(",")
TOPICS = [t.strip() for t in TOPICS if t.strip()]
CHAPTERS = TOPICS + ["lead"]
DEMOS = re.findall(r"^\s*'([\w-]+)': \(\) => import", (SITE / "js/demo.js").read_text(), flags=re.M)
# Demos that run an image model: slower, and they need site/models/*.onnx.
IMAGE_DEMOS = {"sampling-image", "guidance-image", "arch-compare", "text-to-image", "sketch", "sdedit", "inpaint"}


def string_keys(lang):
    return re.findall(r"^\s*'([^']+)':", (SITE / f"js/strings/{lang}.js").read_text(), flags=re.M)


def structure(lang, chapter):
    """The sequence of demos, listings, headings and formulas of a topic file: the part that must not depend on the language."""
    html = (SITE / "content" / lang / f"{chapter}.html").read_text()
    items = []
    for match in re.finditer(r"<gd-demo[^>]*>|<gd-code[^>]*>|<h[123]|\$\$.*?\$\$|\$[^$]+\$", html, flags=re.S):
        token = match.group(0)
        items.append(re.sub(r"\s+", " ", token) if token.startswith(("<gd", "$")) else token)
    return items


def test_topic_and_demo_lists():
    assert len(TOPICS) == 17 and len(DEMOS) >= 18
    for lang in LANGUAGES:
        assert sorted(f.stem for f in (SITE / "content" / lang).glob("*.html")) == sorted(CHAPTERS)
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


def open_page(browser, url, wait_for, state="visible"):
    page = browser.new_page(viewport={"width": 1100, "height": 900})
    problems = []
    page.on("pageerror", lambda e: problems.append(f"exception: {e}"))
    page.on("console", lambda m: problems.append(f"{m.type}: {m.text}")
            if m.type in ("error", "warning") and not any(s in m.text for s in IGNORED) else None)
    page.on("requestfailed", lambda r: problems.append(f"request failed: {r.url}"))
    page.on("response", lambda r: problems.append(f"{r.status}: {r.url}") if r.status >= 400 else None)
    page.goto(url)
    page.wait_for_selector(wait_for, timeout=60000, state=state)
    return page, problems


def test_every_diagram_block_has_a_topic_and_strings():
    pipeline = (SITE / "js/pipeline.js").read_text()
    keys = set(string_keys("en"))
    for block in re.findall(r"\{ id: '([\w-]+)'", pipeline):
        assert f"block.{block}" in keys and f"block.{block}.sub" in keys, block
    used = set(re.findall(r"topic: '([\w-]+)'", pipeline))
    assert used <= set(TOPICS), used - set(TOPICS)
    assert set(TOPICS) - used == {"overview", "outlook"}  # every other topic is reachable from a block
    for topic in TOPICS:
        assert f"topic.{topic}" in keys, topic


def test_links_between_topics_resolve():
    for lang in LANGUAGES:
        for chapter in CHAPTERS:
            html = (SITE / "content" / lang / f"{chapter}.html").read_text()
            for target in re.findall(r'href="#([\w-]+)"', html):
                assert target in TOPICS, f"{lang}/{chapter}: #{target}"


@pytest.mark.browser
@pytest.mark.parametrize("lang", LANGUAGES)
def test_course_page_with_all_topics_loads(browser, server, lang):
    page, problems = open_page(browser, f"{server}/site/index.html?lang={lang}&view=all", "html[data-ready]")
    assert page.locator("#panel > section.topic").count() == len(TOPICS)
    assert page.locator("#pipelines .pipeline-drawing .block").count() == 19
    assert page.locator(".katex").count() > 80
    assert page.locator(".katex-error").count() == 0
    assert page.locator("gd-code").count() == page.locator("gd-code pre").count() > 20  # every listing rendered
    assert page.evaluate("document.documentElement.lang") == lang
    assert not re.search(r"\b(block|topic|pipeline|site)\.[\w.-]+", page.locator("#content").inner_text()), "untranslated key"
    page.close()
    assert not problems, problems


@pytest.mark.browser
def test_selecting_blocks_switches_the_panel(browser, server):
    page, problems = open_page(browser, f"{server}/site/index.html?lang=en", "html[data-ready]")
    visible = lambda: page.evaluate("[...document.querySelectorAll('#panel > section:not([hidden])')].map(s => s.dataset.topic)")
    pressed = lambda: page.evaluate("[...document.querySelectorAll('.block[aria-pressed=true]')].map(b => b.dataset.topic)")
    assert visible() == ["overview"] and pressed() == []
    page.click(".pipeline-drawing button[data-topic=forward] >> nth=0")
    page.wait_for_selector("#topic-forward:not([hidden])")
    assert visible() == ["forward"] and set(pressed()) == {"forward"} and page.url.endswith("#forward")
    assert page.locator("#topics a.active").inner_text() == "Add noise"
    assert -5 < page.evaluate("document.getElementById('topics').getBoundingClientRect().top") < 5  # the panel is in view
    page.keyboard.press("Tab")  # blocks are buttons: keyboard users can reach and activate them
    page.focus(".pipeline-drawing button[data-topic=network] >> nth=0")
    page.keyboard.press("Enter")
    page.wait_for_selector("#topic-network:not([hidden])")
    assert visible() == ["network"] and len(pressed()) == 2  # the network block appears in both diagrams
    page.evaluate("window.scrollTo(0, document.body.scrollHeight)")  # deep inside the long network panel
    page.click("#topic-network .pager a >> nth=1")  # "Next"
    page.wait_for_selector("#topic-target:not([hidden])")
    heading = page.evaluate("document.querySelector('#topic-target h2').getBoundingClientRect().top")
    assert 0 < heading < 200, heading  # the new panel starts at its heading, below the sticky bar
    page.go_back()
    page.wait_for_selector("#topic-network:not([hidden])")
    assert visible() == ["network"]
    page.close()
    assert not [p for p in problems if "in the manifest" not in p], problems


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


# ------------------------------------------------- regressions found in review

@pytest.mark.browser
def test_page_stays_responsive_during_an_image_run(browser, server):
    """WebAssembly inference is synchronous; the queue must yield between network evaluations."""
    page, problems = open_page(browser, f"{server}/site/embed.html?demo=sampling-image&steps=10&backend=wasm", "gd-demo .demo-body > *")
    page.evaluate("""() => { window.gaps = []; let last = performance.now();
        setInterval(() => { const now = performance.now(); window.gaps.push(now - last); last = now; }, 20); }""")
    page.wait_for_function("document.querySelector('.status').textContent.includes('wasm')", timeout=120000)
    assert page.evaluate("Math.max(...window.gaps)") < 1500  # one evaluation of a batch, not the whole run
    page.close()
    assert not problems, problems


@pytest.mark.browser
def test_two_quick_starts_give_one_run(browser, server):
    page, problems = open_page(browser, f"{server}/site/embed.html?demo=sampling-image&steps=6", "gd-demo .demo-body > *")
    page.wait_for_function("document.querySelector('.status').textContent.includes('wasm')", timeout=120000)
    page.evaluate("""() => { window.seen = [];
        new MutationObserver(() => window.seen.push(document.querySelector('.status').textContent))
            .observe(document.querySelector('.status'), { childList: true, characterData: true, subtree: true });
        const again = document.querySelectorAll('gd-demo .controls button')[1]; again.click(); again.click(); }""")
    page.wait_for_timeout(500)
    page.wait_for_function("document.querySelector('.status').textContent.includes('wasm')", timeout=120000)
    steps = [s for s in page.evaluate("window.seen") if s.startswith("step ")]
    assert steps == [f"step {i} of 6" for i in range(1, 7)], steps
    page.close()
    assert not problems, problems


@pytest.mark.browser
@pytest.mark.parametrize("query, expected", [
    ("demo=noising&t=5", "t = 1.00"),
    ("demo=noising&t=abc&schedule=nonsense", "t = 0.30"),
    ("demo=snr&t=-3", "t = 0.00"),
    ("demo=sampling-image&label=12&steps=0.4&eta=7", "network evaluations per image: 1"),
    ("demo=sdedit&strength=0&image=-4.5&steps=3", "steps run: 1"),
])
def test_out_of_range_options_are_clamped(browser, server, query, expected):
    page, problems = open_page(browser, f"{server}/site/embed.html?{query}", "gd-demo .demo-body > *")
    # \u00a0: some status lines use non-breaking spaces
    page.wait_for_function("(text) => document.querySelector('.status')?.textContent.replaceAll('\\u00a0', ' ').includes(text)", arg=expected, timeout=120000)
    assert "NaN" not in page.locator("gd-demo").inner_text()
    page.close()
    assert not problems, problems


@pytest.mark.browser
def test_embed_without_a_valid_demo_explains_itself(browser, server):
    page, problems = open_page(browser, f"{server}/site/embed.html?demo=nonsense&onclick=1", "body")
    assert "noising" in page.locator("body").inner_text()
    page.close()
    assert not problems, problems


@pytest.mark.browser
def test_embedded_demo_reports_a_height_that_can_shrink(browser, server):
    page, problems = open_page(browser, f"{server}/tests/fixtures/blank.html", "body", state="attached")
    height = page.evaluate("""(src) => new Promise((resolve) => {
        const frame = document.createElement('iframe');
        frame.style.cssText = 'width:900px;height:1500px;border:0';  // much taller than the demo
        frame.src = src;
        let last = null, timer = null;
        addEventListener('message', (event) => {
            if (event.data?.type !== 'gd-height') return;
            last = event.data.height; clearTimeout(timer); timer = setTimeout(() => resolve(last), 1500);
        });
        document.body.append(frame);
    })""", f"{server}/site/embed.html?demo=snr")
    assert 300 < height < 800, height
    page.close()
    assert not problems, problems


@pytest.mark.browser
def test_deep_link_opens_its_topic(browser, server):
    page, problems = open_page(browser, f"{server}/site/index.html?lang=en#text", "html[data-ready]")
    page.wait_for_timeout(1500)
    assert page.evaluate("[...document.querySelectorAll('#panel > section:not([hidden])')].map(s => s.dataset.topic)") == ["text"]
    assert -5 < page.evaluate("document.getElementById('topics').getBoundingClientRect().top") < 5
    page.close()
    assert not [p for p in problems if "in the manifest" not in p], problems
