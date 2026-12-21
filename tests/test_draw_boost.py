import numpy as np
import pytest

from mbtgrandaudit.config import Settings
from mbtgrandaudit.markets import markets
from mbtgrandaudit.models import boost_high_draws


def _matrix():
    rng = np.random.default_rng(1)
    m = rng.random((11, 11))
    return m / m.sum()


def test_boost_off_is_identity():
    m = _matrix()
    assert boost_high_draws(m, 1.0) is m


def test_boost_scales_only_high_draws_and_renormalises():
    m = _matrix()
    out = boost_high_draws(m, 1.25)
    assert out.sum() == pytest.approx(1)
    ratio = out / m
    other = ratio[0, 1]                      # every untouched cell shrinks by the same amount
    for i in range(11):
        for j in range(11):
            expect = other * 1.25 if (i == j and i >= 2) else other
            assert ratio[i, j] == pytest.approx(expect)
    assert m.sum() == pytest.approx(1)       # input left alone


def test_boost_raises_draw_given_gg2():
    m = _matrix()
    before, after = markets(m), markets(boost_high_draws(m, Settings().high_draw_boost))
    assert after["draw"] > before["draw"]
    assert after["gg2_yes"] > before["gg2_yes"]
    i, j = np.indices(m.shape)
    hd, g = (i == j) & (i >= 2), (i >= 2) & (j >= 2)
    b = boost_high_draws(m, 1.23)
    assert (b * hd).sum() / (b * g).sum() > (m * hd).sum() / (m * g).sum()
