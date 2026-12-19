# -*- coding: utf-8 -*-
"""财务金标准集（#71）：独立数据源 + 独立算式校验财务场景 6 个比率。

锁五件事：

1. 金标准文件自洽：`compute_ratios(quarters)` 与 `expected` 的 18 格一致；
2. 金标准原始科目与 AV 夹具逐项一致（≤0.5 百万美元），金标准确实对应当前数据；
3. 流水线输出 18 格全部在 ±0.5pp 内（实测应远小于容差）；
4. 构造「错位 TTM」数据（AAPL 季度间插入插值月，模拟 #54）后金标准判失败，
   且失败只落在 AAPL 的 TTM 比率上——证明它能抓口径错位，不是永远 PASS；
5. 容差边界与缺值：0.49pp 通过、0.51pp 不通过；缺值不得静默当通过。
"""
from __future__ import annotations

import os

import pandas as pd
import pytest

from evals import financial_golden_eval as ge

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def golden() -> dict:
    return ge.load_golden(ge.GOLDEN_PATH)


@pytest.fixture(scope="module")
def actual(tmp_path_factory, golden) -> dict:
    out = tmp_path_factory.mktemp("fin_golden")
    return ge.pipeline_metrics(ge.INPUT, str(out))


def test_golden_file_is_self_consistent(golden):
    assert len(golden["companies"]) == 3
    assert len(golden["expected"]) == 18
    for comp in golden["companies"]:
        assert len(comp["quarters"]) == 4
        calc = ge.compute_ratios(comp["quarters"])
        for mkey, val in calc.items():
            mid = golden["metrics"][mkey]["metric_id"].format(symbol=comp["symbol"])
            assert mid in golden["expected"], mid
            assert abs(float(golden["expected"][mid]) - val) < 1e-12, mid
    out = ge.golden_selfcheck(golden)
    assert out["passed"] and not out["mismatches"]


def test_golden_quarters_match_fixture_inputs(golden):
    df = pd.read_csv(ge.INPUT, encoding="utf-8-sig")
    for comp in golden["companies"]:
        sub = df[df["symbol"] == comp["symbol"]].set_index("period")
        for q in comp["quarters"]:
            assert q["period"] in sub.index, (comp["symbol"], q["period"])
            row = sub.loc[q["period"]]
            for col in ge.RAW_FIELDS:
                assert abs(float(row[col]) - float(q[col])) <= 0.5, (
                    comp["symbol"], q["period"], col, float(row[col]), q[col])


def test_pipeline_matches_golden_within_tolerance(golden, actual):
    cmp = ge.compare(golden, actual)
    assert cmp["passed"], [c for c in cmp["cells"] if not c["passed"]]
    assert len(cmp["cells"]) == 18
    assert cmp["max_abs_diff_pp"] is not None
    assert cmp["max_abs_diff_pp"] < 0.01, cmp["max_abs_diff_pp"]


def test_misaligned_ttm_data_fails_golden_check(golden, tmp_path):
    bad_csv = tmp_path / "financial_misaligned.csv"
    assert ge.build_misaligned_csv(ge.INPUT, str(bad_csv), symbol="AAPL") == 2
    bad_actual = ge.pipeline_metrics(str(bad_csv), str(tmp_path / "run"))
    cmp = ge.compare(golden, bad_actual)
    assert not cmp["passed"]
    failed = {c["metric_id"] for c in cmp["cells"] if not c["passed"]}
    for mid in ge.MISALIGNED_EXPECT_FAIL:
        assert mid in failed, (mid, sorted(failed))
    # 错位只造在 AAPL：KO / MSFT 不应被误伤；AAPL 的点值比率（latest）也不受插入月度行影响
    assert not {m for m in failed if not m.endswith("@AAPL")}
    assert "fin.current_ratio@AAPL" not in failed
    assert "fin.debt_to_assets@AAPL" not in failed


def test_compare_tolerance_boundary_and_missing_value(golden):
    base = dict(golden["expected"])
    mid = "fin.gross_margin@AAPL"
    near = dict(base)
    near[mid] = base[mid] + 0.0049          # +0.49pp：通过
    assert ge.compare(golden, near)["passed"]
    over = dict(base)
    over[mid] = base[mid] + 0.0051          # +0.51pp：失败
    cmp = ge.compare(golden, over)
    assert not cmp["passed"]
    assert [c["metric_id"] for c in cmp["cells"] if not c["passed"]] == [mid]
    missing = dict(base)
    missing.pop(mid)                        # 缺值：失败且标 missing
    cmp = ge.compare(golden, missing)
    assert not cmp["passed"]
    cell = next(c for c in cmp["cells"] if c["metric_id"] == mid)
    assert cell["status"] == "missing" and cell["actual"] is None
