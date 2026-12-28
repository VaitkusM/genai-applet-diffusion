"""Extract the code listings shown in the applet from the Python package.

    uv run python -m tools.build_snippets          # write site/data/snippets.json
    uv run python -m tools.build_snippets --check  # exit 1 if the file is out of date

A listing is the text between `# [snippet:name]` and `# [/snippet]` in any
file under diffusion/. The applet shows it with <gd-code snippet="name">.
Because the listings are cut from the package, the code on the page is the
code that the tests run and that trained the shipped models.
"""

import json
import re
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "site" / "data" / "snippets.json"
START, END = re.compile(r"^\s*# \[snippet:(\w+)\]\s*$"), re.compile(r"^\s*# \[/snippet\]\s*$")


def extract():
    snippets = {}
    for path in sorted((ROOT / "diffusion").rglob("*.py")):
        name, lines, first = None, [], 0
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            if match := START.match(line):
                assert name is None, f"{path}:{number}: nested snippet"
                name, lines, first = match.group(1), [], number + 1
            elif END.match(line):
                assert name is not None, f"{path}:{number}: no open snippet"
                assert name not in snippets, f"{path}:{number}: duplicate snippet {name}"
                snippets[name] = dict(file=str(path.relative_to(ROOT)), line=first,
                                      code=textwrap.dedent("\n".join(lines)).strip("\n"))  # methods are shown unindented
                name = None
            elif name is not None:
                lines.append(line)
        assert name is None, f"{path}: snippet {name} is not closed"
    return snippets


def main():
    text = json.dumps(extract(), indent=1) + "\n"
    if "--check" in sys.argv:
        if not OUT.exists() or OUT.read_text() != text:
            sys.exit("site/data/snippets.json is out of date: run python -m tools.build_snippets")
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
