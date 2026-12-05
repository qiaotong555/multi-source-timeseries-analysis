# -*- coding: utf-8 -*-
"""多重检验校正（Holm）与「证据不足」判定。

三条要锁住的行为：

1. 校正值必须与标准实现一致——自己写的 step-down 很容易在单调性或截断上出错；
2. 原始显著、校正后不显著时必须标 `abstain`，而不是悄悄改成「不显著」；
3. KPSS 这类被分辨率截断的 p 不能参与校正，否则 0.01×10 会把强证据判成证据不足。
"""
from __future__ import annotations

import pytest
from statsmodels.stats.multitest import multipletests

from mtsa import multiple_testing as mt
from mtsa.models import TestResultRow as StatTestRow
from mtsa.stats_tests import apply_holm


def _row(test_id: str, p: float | None, reject_null: bool | None,
         column: str = "x", censored: bool = False) -> StatTestRow:
    return StatTestRow(test_id=test_id, name=test_id, column=column,
                         p_value=p, reject_null=reject_null, conclusion="—",
                         p_censored=censored)


def test_holm_matches_statsmodels():
    """与 statsmodels 的 holm 逐项对齐（含并列 p 与接近 1 的值）。"""
    ps = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]
    ours = mt.holm(ps)
    _, expected, _, _ = multipletests(ps, method="holm")
    assert ours == pytest.approx(list(expected))


def test_holm_keeps_missing_and_clips_at_one():
    out = mt.holm([0.01, None, 0.04, 0.9])
    assert out[1] is None
    assert out[0] == pytest.approx(0.03)      # 0.01×3
    assert out[2] == pytest.approx(0.08)      # 0.04×2
    assert out[3] == pytest.approx(0.9)       # 最大 p 的乘数是 1，不做缩放


def test_apply_holm_marks_abstain_when_correction_crosses_alpha():
    """两列 p=0.03：原始都过线，校正后 0.06 不过线 → 证据不足，不能改写成「不显著」。"""
    rows = [_row(f"mann_kendall:c{i}", 0.03, True, column=f"c{i}") for i in range(2)]
    apply_holm(rows)
    for r in rows:
        assert r.family == "mann_kendall"
        assert r.family_size == 2
        assert r.p_adjusted == pytest.approx(0.06)
        assert r.significant is False
        assert r.reject_null is True, "原始判定要保留，不能覆盖"
        assert "Holm" in r.abstain_reason


def test_apply_holm_leaves_strong_results_significant():
    rows = [_row(f"mann_kendall:c{i}", 1e-9, True, column=f"c{i}") for i in range(5)]
    apply_holm(rows)
    assert all(r.significant for r in rows)
    assert all(r.abstain_reason == "" for r in rows)


def test_censored_p_does_not_join_the_family():
    """KPSS 的 0.01 是下限而不是点值：不校正、按原始判定，族大小只数精确 p。"""
    rows = [
        _row("kpss:a", 0.01, True, column="a", censored=True),
        _row("kpss:b", 0.20, False, column="b"),
    ]
    apply_holm(rows)
    assert rows[0].p_adjusted == pytest.approx(0.01)
    assert rows[0].significant is True
    assert rows[0].family_size == 1     # 只数 b
    assert rows[1].p_adjusted == pytest.approx(0.20)


def test_skipped_tests_are_ignored():
    rows = [_row("skip:x", None, None), _row("adf:x", 0.04, True)]
    apply_holm(rows)
    assert rows[0].family == ""
    assert rows[1].family_size == 1
    assert rows[1].p_adjusted == pytest.approx(0.04)
