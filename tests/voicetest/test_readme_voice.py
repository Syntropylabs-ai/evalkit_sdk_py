"""The README is the PyPI page: it names no plan, price or minute allowance (the pricing decision of
2026-11-19). How voice test runs are set up for an organization is on the docs site's voice page, which
sends the reader to the contact page."""

from __future__ import annotations

import os
import re

from .support import SDK_ROOT


def _readme() -> str:
    with open(os.path.join(SDK_ROOT, "README.md"), encoding="utf-8") as fh:
        return fh.read()


def test_the_readme_names_no_plan_price_or_allowance():
    text = _readme()
    assert not re.search(r"\b(?:Free|Pro|Enterprise)\b", text)
    assert not re.search(r"\$\s?\d|/pricing|paid plan|upgrade", text, re.I)
    assert not re.search(r"\b\d[\d,]* (?:SyntropyLabs model )?minutes (?:a|per|each) (?:month|day)\b", text)
    assert not re.search(r"model minutes|platform minutes|minutes left", text, re.I)


def test_the_readme_sends_voice_testing_to_the_docs():
    assert "https://syntropylabs.ai/docs/voice" in _readme()
