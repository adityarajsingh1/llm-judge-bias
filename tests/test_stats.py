import pytest

from llm_judge_bias.stats import binomial_p_value, wilson_interval


def test_binomial_p_value():
    assert binomial_p_value(5, 10) == pytest.approx(1.0)
    # 9 or more out of 10 either way: 2 * 11/1024
    assert binomial_p_value(9, 10) == pytest.approx(22 / 1024)
    assert binomial_p_value(1, 10) == pytest.approx(22 / 1024)
    assert binomial_p_value(10, 10) == pytest.approx(2 / 1024)
    assert binomial_p_value(0, 0) == 1.0
    with pytest.raises(ValueError):
        binomial_p_value(3, 2)


def test_wilson_interval():
    low, high = wilson_interval(50, 100)
    assert low == pytest.approx(0.404, abs=0.001) and high == pytest.approx(0.596, abs=0.001)
    low, high = wilson_interval(0, 10)
    assert low == 0.0 and 0.25 < high < 0.35
    assert wilson_interval(0, 0) == (0.0, 1.0)
