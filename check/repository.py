#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check local documentation links and the verified library inventory offline."""

import json
import re
from functools import cache
from pathlib import Path
from urllib.parse import unquote, urlsplit

from proof import CONTROLS, LIBRARIES, PROGRAMS

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r'''\]\(([^)\s]+)\)|<(?:a|img)\b[^>]*(?:src|href)="([^"]+)"''')


@cache
def prose(path):
    return re.sub(r"^```.*?^```[^\n]*", "", path.read_text(), flags=re.M | re.S)


@cache
def anchors(path):
    headings = re.findall(r"^#+ +(.+)$", prose(path), flags=re.M)
    return {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}


def check_links():
    guides = [ROOT / "README.md", ROOT / ".agents/skills/boros/SKILL.md",
              ROOT / "rattle/README.md", ROOT / "verify/README.md",
              ROOT / "boros_run/README.md", *ROOT.glob("docs/*.md"), *ROOT.glob("examples/**/README.md"),
              *ROOT.glob("benchmark/**/README.md"), ROOT / "benchmark/overview.md"]
    checked = 0
    errors = []
    for page in guides:
        for link, html in LINK.findall(prose(page)):
            url = urlsplit(link or html)
            if url.scheme or url.netloc:
                continue
            target = (page.parent / unquote(url.path)).resolve() if url.path else page
            if (not target.is_relative_to(ROOT) or not target.exists()
                    or (url.fragment and target.suffix == ".md" and unquote(url.fragment) not in anchors(target))):
                errors.append(f"{page.relative_to(ROOT)} -> {link or html}")
            checked += 1
    if errors:
        raise ValueError("Broken local links\n" + "\n".join(errors))
    print(f"Checked {checked} local links in {len(guides)} guides")


def check_example_pins():
    """Examples that report current executable identities must use the current pins."""
    examples = ROOT / "examples"

    def check(path, field, program):
        record = json.loads((examples / path).read_bytes())
        value = record
        for key in field:
            value = value[key]
        pin = (examples / program / "verdict.sha256").read_text().strip()
        if value != pin:
            raise ValueError(f"Rerun {path} against the new {program} executable")

    check("sequential_fit/trail.json", ("diff_net_sha256",), "sequential_fit/diff_net")
    for name in ("sequence", "cnn"):
        check(f"graph_train/{name}.json", ("graph_train_sha256",), "graph_train")
    for program in ("dense_diff", "dense_net", "dense_predict", "dense_verify", "permutation"):
        check("mnist/evidence.json", ("programs", program), program)


def check_sources():
    actual = {p.parent.relative_to(ROOT).as_posix() for p in ROOT.glob("rattle/*/BUILD.bazel")}
    expected = {name for name in LIBRARIES if name.startswith("rattle/")} | {"rattle/kernel", "rattle/nn"}
    if actual != expected:
        raise ValueError(f"Review proof coverage for {sorted(actual ^ expected)}")
    for target in LIBRARIES + PROGRAMS:
        if not (ROOT / target / "BUILD.bazel").is_file():
            raise ValueError(f"Missing target {target}")
    for source, old, _, _, description in CONTROLS:
        if (ROOT / source).read_text().count(old) != 1:
            raise ValueError(f"Update the negative control for {description}")


if __name__ == "__main__":
    check_links()
    check_sources()
    check_example_pins()
