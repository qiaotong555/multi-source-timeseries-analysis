# -*- coding: utf-8 -*-
"""财务面板导入期校验（#76 阶段 ③，验收 76-1 / 76-2 / 76-3 的模块部分）。

判据本身要被测住：恒等式容差、负权益、单季净利 > 收入、相邻季收入突变、未来期末。
另测「确定性」——同样的输入必须得到同样的违规清单，否则写进 meta 无法复核。
"""

from __future__ import annotations

import pandas as pd
import pytest

from mtsa.datacheck import (
    KIND_FUTURE_PERIOD,
    KIND_IDENTITY,
    KIND_NEGATIVE_EQUITY,
    KIND_PROFIT_OVER_REVENUE,
    KIND_REVENUE_JUMP,
    check_all,
    future_periods,
    identity_gap,
    negative_equity,
    profit_over_revenue,
    revenue_jump,
)

COLS = ["period", "symbol", "revenue", "net_income", "total_assets",
        "total_liabilities", "total_equity", "current_assets", "current_liabilities",
        "inventory", "receivables", "operating_cash_flow", "capex"]


def _frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=COLS)


def _row(period: str, symbol: str = "AAA", revenue: float = 100.0,
         net_income: float = 10.0, assets: float = 1000.0,
         liabilities: float = 400.0, equity: float = 600.0) -> dict:
    """默认是一行会计上自洽的干净数据。"""
    return {"period": period, "symbol": symbol, "revenue": revenue,
            "net_income": net_income, "total_assets": assets,
            "total_liabilities": liabilities, "total_equity": equity,
            "current_assets": 500.0, "current_liabilities": 200.0,
            "inventory": 50.0, "receivables": 60.0,
            "operating_cash_flow": 20.0, "capex": 5.0}


# ---------------------------------------------------------------- 76-1 四类脏数据

def test_identity_gap_flags_broken_identity_within_tolerance():
    """76-1：恒等式破 5% 被标记；破 0.5%（在 1% 容差内）不标记；符号写进 detail。"""
    df = _frame([
        _row("2026-03-31"),                                              # 自洽
        _row("2026-06-30", assets=1050.0),                                # 缺口 +50，相对 50/1050
        _row("2026-09-30", assets=1005.0),                                # 缺口 +5，相对 0.5%，容差内
        _row("2026-12-31", equity=750.0),                                 # 缺口 -150，相对 -15%
    ])
    got = identity_gap(df, tol=0.01)
    assert [v["period"] for v in got] == ["2026-06-30", "2026-12-31"]
    assert "正缺口" in got[0]["detail"] and "负缺口" in got[1]["detail"]
    # value 是相对缺口（缺口 / |资产|），不是绝对缺口
    assert got[0]["value"] == pytest.approx(50 / 1050, abs=1e-6)
    assert got[1]["value"] == pytest.approx(-150 / 1000, abs=1e-6)
    assert got[0]["threshold"] == 0.01
    # 容差是参数：放宽到 10% 后 5% 的缺口不再标记
    assert [v["period"] for v in identity_gap(df, tol=0.10)] == ["2026-12-31"]


def test_identity_gap_skips_rows_with_missing_legs():
    """缺值不是恒等式违规：三个科目任一缺失就不判（否则缺列的公司会被全量误报）。"""
    df = _frame([
        _row("2026-03-31", equity=float("nan")),
        _row("2026-06-30", assets=float("nan")),
        _row("2026-09-30"),
    ])
    assert identity_gap(df) == []


def test_profit_over_revenue_flags_impossible_quarter():
    """76-1：单季净利 > 单季收入被标记；相等或更小不标记；缺值不判。"""
    df = _frame([
        _row("2026-03-31", revenue=100.0, net_income=10.0),
        _row("2026-06-30", revenue=100.0, net_income=150.0),   # 不可能
        _row("2026-09-30", revenue=100.0, net_income=100.0),   # 相等，不算 >
        _row("2026-12-31", revenue=float("nan"), net_income=50.0),
    ])
    got = profit_over_revenue(df)
    assert [v["period"] for v in got] == ["2026-06-30"]
    assert got[0]["kind"] == KIND_PROFIT_OVER_REVENUE


def test_revenue_jump_flags_adjacent_quarter_spike_and_collapse():
    """76-1：相邻季收入 5× 与 1/5× 被标记；正常波动不标记；跨公司不比较。"""
    df = _frame([
        _row("2026-03-31", symbol="AAA", revenue=100.0),
        _row("2026-06-30", symbol="AAA", revenue=600.0),    # 6× 突增
        _row("2026-09-30", symbol="AAA", revenue=60.0),     # 0.1× 骤降
        _row("2026-12-31", symbol="AAA", revenue=66.0),     # 1.1× 正常
        _row("2026-03-31", symbol="BBB", revenue=10.0),     # 换公司不与 AAA 比
        _row("2026-06-30", symbol="BBB", revenue=12.0),
    ])
    got = revenue_jump(df, factor=5.0)
    assert [(v["symbol"], v["period"]) for v in got] == [("AAA", "2026-06-30"), ("AAA", "2026-09-30")]
    assert got[0]["value"] == pytest.approx(6.0)
    assert got[0]["threshold"] == 5.0
    # 阈值是参数：放宽到 10× 后两条都不再标记
    assert revenue_jump(df, factor=10.0) == []


def test_future_periods_flags_periods_after_fetch_date():
    """76-1：期末晚于抓取日被标记；等于或早于不标记。"""
    df = _frame([_row("2026-12-19"), _row("2026-12-20"), _row("2026-09-30")])
    got = future_periods(df, as_of="2026-12-19")
    assert [v["period"] for v in got] == ["2026-12-20"]
    assert got[0]["kind"] == KIND_FUTURE_PERIOD
    assert future_periods(df, as_of="2027-01-01") == []


def test_negative_equity_flags_negative_book_value():
    """负权益被标记并带上资产/负债，供报告 caveat 判断「杠杆效应无经济含义」。"""
    df = _frame([
        _row("2026-03-31", equity=600.0),
        _row("2026-06-30", assets=1000.0, liabilities=1200.0, equity=-200.0),
        _row("2026-09-30", equity=0.0),                      # 恰为 0 不算负
    ])
    got = negative_equity(df)
    assert [v["period"] for v in got] == ["2026-06-30"]
    assert got[0]["kind"] == KIND_NEGATIVE_EQUITY
    assert "-200" in got[0]["detail"]


def test_check_all_is_deterministic_and_sorted():
    """同样的输入两次调用结果完全相同，且按 (kind, symbol, period) 排序。"""
    df = _frame([
        _row("2026-06-30", symbol="ZZZ", assets=1200.0, net_income=500.0),
        _row("2026-03-31", symbol="AAA", equity=-50.0, liabilities=1050.0),
        _row("2026-09-30", symbol="MMM", revenue=900.0),
        _row("2026-12-31", symbol="AAA", revenue=9000.0),
    ])
    a, b = check_all(df, as_of="2026-12-31"), check_all(df, as_of="2026-12-31")
    assert a == b
    keys = [(v["kind"], v["symbol"], v["period"]) for v in a["violations"]]
    assert keys == sorted(keys)
    assert a["counts"][KIND_IDENTITY] >= 1
    assert a["params"] == {"identity_tol": 0.01, "jump_factor": 5.0, "as_of": "2026-12-31"}
    # as_of 为空时不做未来期末检查
    assert check_all(df)["counts"][KIND_FUTURE_PERIOD] == 0


def test_missing_required_columns_raises_instead_of_silently_passing():
    """缺必需列必须报错：静默跳过等于「检查通过」的假象。"""
    df = _frame([_row("2026-03-31")]).drop(columns=["total_equity"])
    with pytest.raises(KeyError):
        check_all(df)


# ---------------------------------------------------------------- 76-2 四份夹具实测一致

@pytest.mark.parametrize("fixture,expected_identity", [
    ("financial_av_v1", 181),
    ("financial_av_v2", 191),
    ("financial_edgar_v1", 246),
    ("financial_us_v1", 0),
])
def test_fixture_violation_counts_match_measured(fixture, expected_identity):
    """76-2：四份夹具的恒等式违规数与实测一致（181 / 191 / 246 / 0）。

    合成夹具必须是 0——它是「干净数据」的参照，若被标记说明判据过严。
    """
    df = pd.read_csv(f"fixtures/{fixture}.csv", encoding="utf-8-sig")
    result = check_all(df)
    assert result["counts"][KIND_IDENTITY] == expected_identity


def test_known_cases_are_caught_on_real_fixtures():
    """立项稿点名的个案必须被抓到：AV v2 的 HD/LOW 负权益 31 行、EDGAR 净利>收入 9 行。"""
    av2 = check_all(pd.read_csv("fixtures/financial_av_v2.csv", encoding="utf-8-sig"))
    neg = [v for v in av2["violations"] if v["kind"] == KIND_NEGATIVE_EQUITY]
    assert len(neg) == 31
    assert sorted({v["symbol"] for v in neg}) == ["HD", "LOW"]

    edgar = check_all(pd.read_csv("fixtures/financial_edgar_v1.csv", encoding="utf-8-sig"))
    por = [v for v in edgar["violations"] if v["kind"] == KIND_PROFIT_OVER_REVENUE]
    assert len(por) == 9
    assert {v["symbol"] for v in por} == {"APPF", "AVGO", "CDNS", "CRUS", "MPWR",
                                          "MTSI", "POWI", "RMBS"}


def test_gradual_drift_is_a_known_blind_spot():
    """把「逐季累积漂移抓不到」固化成测试，避免以后误以为门禁能抓住 MU 这类异常。

    MU 在 EDGAR 里 8 季收入涨 7.9×，但相邻季环比最大 1.75×——相邻季判据不标记它。
    这是判据的已知盲区（见模块 docstring），不是回归。
    """
    df = pd.read_csv("fixtures/financial_edgar_v1.csv", encoding="utf-8-sig")
    mu = df[df.symbol == "MU"].sort_values("period")
    rev = mu.revenue.to_numpy(float)
    assert rev[-1] / rev[-9] > 5            # 8 季累积确实超过 5×
    jumps = [v for v in revenue_jump(df, factor=5.0) if v["symbol"] == "MU"]
    assert jumps == []                      # 但相邻季判据抓不到
