"""Goodman-Bray toppling: single-block criteria and per-block equilibrium."""

from __future__ import annotations

import io
import math

import pytest

from minecore.cli import main
from minecore.geotech import toppling as tp


def test_single_block_criteria() -> None:
    # one slender block, frictionless sides: topples iff dx / y < tan(psi)
    blocks, p0 = tp._solve([10.0], 1.0, 25.0, 10.0, 0.0, math.tan(math.radians(40)))
    w = 25.0 * 10
    psi = math.radians(10)
    assert p0 == pytest.approx(0.5 * w * (10 * math.sin(psi) - math.cos(psi)) / 10)
    assert blocks[0].mode == "topple"
    blocks, p0 = tp._solve([10.0], 3.0, 25.0, 10.0, 0.0, math.tan(math.radians(40)))
    assert p0 == 0.0
    assert blocks[0].mode == "stable"
    # squat block on a steep base sliding: P = -W (cos tan - sin)
    blocks, p0 = tp._solve([1.0], 5.0, 25.0, 35.0, 0.0, math.tan(math.radians(30)))
    w = 25.0 * 5
    assert p0 == pytest.approx(-w * (math.cos(math.radians(35)) * math.tan(math.radians(30))
                                     - math.sin(math.radians(35))))  # fmt: skip
    assert blocks[0].mode == "slide"


def test_equilibrium_of_every_block() -> None:
    r = tp.analyse(height=92.5, face=56.6, upper=4, base=30, dx=10, unit_weight=25,
                   side_friction=38.15, base_friction=38.15)  # fmt: skip
    td = math.tan(math.radians(38.15))
    psi = math.radians(30)
    assert len(r.blocks) > 5
    for b in r.blocks:
        # force balance along and normal to the base
        assert b.shear == pytest.approx(b.weight * math.sin(psi) + b.p_up - b.p_down)
        assert b.normal == pytest.approx(b.weight * math.cos(psi) + (b.p_up - b.p_down) * td)
        if b.mode == "topple":  # moment about the downslope toe corner
            mom = (b.p_up * (b.m - 10 * td) + 0.5 * b.weight
                   * (b.height * math.sin(psi) - 10 * math.cos(psi)) - b.p_down * b.l)  # fmt: skip
            assert mom == pytest.approx(0.0, abs=1e-6)
    assert {b.mode for b in r.blocks} >= {"topple"}
    if r.fs is not None:
        assert r.fs > 0


def test_heights_follow_the_face() -> None:
    ys = tp.heights(height=50, face=60, upper=0, base=10, dx=2, count=None)
    assert ys[0] == pytest.approx(1.0 * math.tan(math.radians(50)))
    assert max(ys) < 50


def test_cli() -> None:
    out = io.StringIO()
    main(["geotech", "toppling", "--height", "40", "--face", "70", "--upper", "5", "--base",
          "15", "--dx", "4", "--unit-weight", "26", "--side-friction", "30",
          "--base-friction", "35"], out=out)  # fmt: skip
    assert "blocks:" in out.getvalue()
    assert "toe force" in out.getvalue()


def test_fs_zeroes_toe_force() -> None:
    kw = {"height": 92.5, "face": 56.6, "upper": 4.0, "base": 30.0, "dx": 10.0,
          "unit_weight": 25.0, "side_friction": 38.15, "base_friction": 38.15}  # fmt: skip
    r = tp.analyse(**kw)  # type: ignore[arg-type]
    assert r.fs is not None
    f = r.fs
    phi = math.degrees(math.atan(math.tan(math.radians(38.15)) / f))
    r2 = tp.analyse(**{**kw, "side_friction": phi, "base_friction": phi})  # type: ignore[arg-type]
    assert r2.toe_force == pytest.approx(0.0, abs=1.0)
