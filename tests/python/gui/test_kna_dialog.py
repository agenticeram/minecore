"""KNA dialog helpers (offscreen Qt)."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from minecore.gui.kna import parse_triples


def test_parse_triples() -> None:
    assert parse_triples("10 10 5; 20x20x10\n1,5 2 3") == [
        [10, 10, 5], [20, 20, 10], [1.5, 2, 3],
    ]  # fmt: skip
    with pytest.raises(ValueError, match="Üç değer"):
        parse_triples("10 10")
