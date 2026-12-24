# -*- coding: utf-8 -*-
"""财务报表场景：季度三张表摘要 → 比率、杜邦分解与红旗。

边界
----
- **季度频率**：频谱、季节分解、变化点在这个尺度上没有意义，计划里明确不选；
- **面板数据**：多家公司按 `symbol` 分组，引擎会透视成 `revenue@AAPL` 这种宽表；
- **TTM 口径**：利润表与现金流用最近 4 个季度求和，资产负债表用最近 4 季均值，
  避免单季季节性把比率拉偏；
- 领域知识只放在适配器里，数值计算复用引擎的通用指标与检验。
"""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

from .. import industry as industry_mod
from ..models import (
    AnalysisPlan,
    CleanDataset,
    Conclusion,
    DatasetProfile,
    Evidence,
    MetricRow,
    MetricTable,
    QualityReport,
)
from .base import ScenarioAdapter, ScenarioContext, register

# 字段别名：合成夹具、Alpha Vantage、SEC XBRL 常见标签都收进来。
ALIASES: dict[str, tuple[str, ...]] = {
    "revenue": ("revenue", "total_revenue", "revenues", "sales", "revenuefromcontractwithcustomer"),
    "gross_profit": ("gross_profit", "grossprofit"),
    "operating_income": ("operating_income", "operatingincome", "ebit"),
    "net_income": ("net_income", "netincome", "net_profit", "netincomeloss"),
    "total_assets": ("total_assets", "totalassets", "assets"),
    "total_liabilities": ("total_liabilities", "totalliabilities", "liabilities"),
    "total_equity": ("total_equity", "totalstockholdersequity", "shareholders_equity",
                     "stockholders_equity", "equity"),
    "current_assets": ("current_assets", "totalcurrentassets"),
    "current_liabilities": ("current_liabilities", "totalcurrentliabilities"),
    "inventory": ("inventory", "inventories"),
    "receivables": ("receivables", "currentnetreceivables", "accounts_receivable"),
    "operating_cash_flow": ("operating_cash_flow", "operatingcashflow", "cfo",
                            "netcashprovidedbyusedinoperatingactivities"),
    "capex": ("capex", "capital_expenditures", "capitalexpenditures"),
    "symbol": ("symbol", "ticker", "company", "code"),
}

REQUIRED = ("revenue", "net_income")

# 比率的优劣方向（W4）。只给会计惯例上方向明确的比率：权益乘数（杠杆高低取决于
# 行业与周期）、资本开支强度（投入不等于好坏）、各类增速（增速不是优劣本身）
# 一律不给方向——把中性指标写成「改善/恶化」比不写更糟。
# 杜邦 ROE 与 ROE 恒等（net_margin × turnover × multiplier = NI/equity），
# 只作为分解校验字段保留，不重复给方向，否则报告里同一件事会出现两行。
RATIO_DIRECTION: dict[str, str] = {
    "fin.gross_margin": "higher_better",
    "fin.operating_margin": "higher_better",
    "fin.net_margin": "higher_better",
    "fin.roe": "higher_better",
    "fin.roa": "higher_better",
    "fin.asset_turnover": "higher_better",
    "fin.ocf_to_net_income": "higher_better",
    "fin.current_ratio": "higher_better",
    "fin.debt_to_assets": "lower_better",
    "fin.accrual_ratio": "lower_better",
}



def net_income_effects(revenue, prior_revenue, margin, prior_margin):
    """按先收入、后净利率的顺序拆解净利润变化。"""
    return (revenue - prior_revenue) * prior_margin, revenue * (margin - prior_margin)


def _lower_map(frame: pd.DataFrame) -> dict[str, str]:
    return {str(c).lower().replace(" ", "_"): str(c) for c in frame.columns}


def _find(frame: pd.DataFrame) -> dict[str, str | None]:
    low = _lower_map(frame)
    out: dict[str, str | None] = {}
    for key, names in ALIASES.items():
        out[key] = next((low[n] for n in names if n in low), None)
    return out


# 命中之后给一句人话。规则本身只判真假，不解释业务含义——
# 解释放在这里，改措辞不会动判据。
_RULE_NOTE = {
    "FIN-R001": "可能放宽信用政策或提前确认收入，需核对账龄与坏账准备",
    "FIN-R002": "利润没有转成现金，需核对营运资本变动",
    "FIN-R003": "TTM 亏损，需确认是否含一次性损益",
}


# ---------------- 分析项裁剪（P2，2026-12-19） ----------------
# 财务的比率/同比/归因由 extra_metrics 恒算，与 plan.analyses 无关；analyses 只决定通用描述与检验：
#   trend        → 通用趋势斜率/强度（描述性，不再隐式触发 Mann-Kendall）
#   test         → 统计检验总开关：ADF/KPSS、Ljung-Box、Jarque-Bera、Mann-Kendall
#   stationarity → ADF + KPSS；autocorr → Ljung-Box；normality → Jarque-Bera；randomness → 游程 + 卡方
# 旧口径恒选 trend/test/stationarity/normality：纯比率问题也跑四族检验、报告多出一大节。
# 新口径按问题关键词选（白盒规则）；显式 --analyses / 请求字段由引擎层覆盖，优先级更高。

def _en(word: str) -> str:
    """英文关键词用「非字母边界」，中文紧邻（如「做adf检验」）也能命中。"""
    return r"(?<![a-z])" + re.escape(word) + r"(?![a-z])"


_TEST_FAMILY_PATTERNS: tuple[tuple[str, str], ...] = (
    ("stationarity", r"平稳|单位根|非平稳|" + _en("adf") + "|" + _en("kpss")),
    ("autocorr", r"自相关|自协方差|" + _en("ljung") + r"|白噪声|" + _en("white noise")),
    ("normality", r"正态|分布形态|" + _en("jarque") + "|偏度|峰度"),
    ("randomness", r"随机性|游程|" + _en("runs") + "|卡方|均匀分布"),
)
# 明确要求「做一整套检验」的词：即使已点名具体家族，也再加 test 总开关。
_ALL_TESTS = r"统计检验|假设检验|(?:全部|所有|全套)(?:的)?(?:统计)?检验"
# 「趋势是否显著」类问法：要的是 Mann-Kendall（test 总开关里含趋势检验）。
_TREND_SIG = (r"趋势[^。；;？?]{0,6}显著|显著[^。；;？?]{0,6}趋势|趋势检验|单调趋势"
              r"|" + _en("trend") + r"[^.;?]{0,20}significan"
              r"|significan[^.;?]{0,20}" + _en("trend"))
# 没有点名任何具体家族时，「显著 / 检验」这类泛化词按总开关 test 处理。
_GENERIC_TEST = r"显著|significan|检验"
# 常见否定先剥掉再匹配（「不用做统计检验」不应命中 test）。复杂否定不保证——用 --analyses 兜底。
_NEGATED_TEST = re.compile(
    r"(?:不用|无需|不需要|不必|不要|不做|不进行|不跑|不|别做?)"
    r"(?:做|进行|跑)?(?:任何)?(?:统计|显著性|假设)?检验"
    r"|(?:不用|无需|不需要|不必|不要|不做)(?:做|看)?(?:任何)?显著性(?:检验)?"
)
_ANALYSES_ORDER = ("trend", "test", "stationarity", "autocorr", "normality", "randomness")


def select_analyses(question: str) -> list[str]:
    """按问题关键词选财务场景的分析项（纯函数、白盒），返回顺序固定。

    规则（先剥离常见否定）：
    1. `trend` 恒选（描述性趋势/斜率；不再隐式触发 Mann-Kendall）；
    2. 点名具体检验家族 → 只选对应家族：平稳/ADF/KPSS → stationarity；自相关/Ljung-Box → autocorr；
       正态/Jarque-Bera → normality；随机性/游程/卡方 → randomness；
    3. 「趋势是否显著 / 趋势检验 / 趋势显著」→ 加 `test`（含 Mann-Kendall）；
       「统计检验 / 假设检验 / 全部检验」→ 加 `test`；
       既没有点名家族、也没提趋势，只出现「显著 / 检验」→ 按总开关 `test`；
    4. 已点名具体家族且不是趋势显著性时，「显著 / 检验」只是修饰词，不再额外打开 `test`
       （例：「平稳性检验是否显著」只跑 ADF/KPSS）。
    """
    low = (question or "").lower()
    cleaned = _NEGATED_TEST.sub("", low)
    picked = {name for name, pat in _TEST_FAMILY_PATTERNS if re.search(pat, cleaned)}
    if (re.search(_ALL_TESTS, cleaned) or re.search(_TREND_SIG, cleaned)
            or (not picked and re.search(_GENERIC_TEST, cleaned))):
        picked.add("test")
    return [a for a in _ANALYSES_ORDER if a == "trend" or a in picked]


class FinancialAdapter(ScenarioAdapter):
    scene_id = "financial"
    name = "财务报表分析"

    def detect(self, frame: pd.DataFrame, profile: DatasetProfile) -> float:
        found = _find(frame)
        matched = sum(1 for k in REQUIRED if found.get(k))
        matched += sum(1 for k in ("total_assets", "total_liabilities", "total_equity",
                                   "operating_cash_flow") if found.get(k))
        if any(not found.get(k) for k in REQUIRED):
            return 0.0
        # 股票场景同时有 close/volume，但没有 revenue/net_income，不会被误判。
        return min(1.0, 0.55 + 0.09 * matched)

    def plan(self, question: str, profile: DatasetProfile,
             quality: QualityReport, frame: pd.DataFrame) -> AnalysisPlan:
        found = _find(frame)
        targets = [found[k] for k in ("revenue", "net_income", "operating_cash_flow",
                                      "total_assets", "gross_profit")
                   if found.get(k)]
        symbol = found.get("symbol")
        symbols = sorted(frame[symbol].astype(str).unique()) if symbol else []
        params = {
            "revenue_column": found.get("revenue"),
            "gross_profit_column": found.get("gross_profit"),
            "operating_income_column": found.get("operating_income"),
            "net_income_column": found.get("net_income"),
            "assets_column": found.get("total_assets"),
            "liabilities_column": found.get("total_liabilities"),
            "equity_column": found.get("total_equity"),
            "current_assets_column": found.get("current_assets"),
            "current_liabilities_column": found.get("current_liabilities"),
            "inventory_column": found.get("inventory"),
            "receivables_column": found.get("receivables"),
            "ocf_column": found.get("operating_cash_flow"),
            "capex_column": found.get("capex"),
            "symbol_column": symbol,
            "symbols": symbols,
            "multi_entity": len(symbols) > 1,
            "rolling_window": 4,
        }
        # 季度数据只做趋势与按问题选中的检验族：频谱、季节、异常、变化点都不适用（见 not_supported）。
        # 分析项按问题关键词裁剪（P2）：纯比率问题只有 trend，tests 为空；显式 --analyses 在引擎层覆盖。
        # `anomaly_threshold` 之类只服务于已关闭通道的参数不写进计划——
        # 否则报告第 3 节会列出一个「指向未执行分析」的阈值。
        return AnalysisPlan(
            scene_id="financial",
            scene_confidence=0.0,
            question=question,
            target_columns=targets,
            group_column=symbol,
            resample_rule=None,
            # 变化点与异常点默认关闭：季度序列只有 40–81 个观测，
            # 点检器会给出上百个候选（实测 143 个），噪声远大于信息。
            # 待真实季度数据上的检出质量有独立评估后，再决定是否打开。
            analyses=select_analyses(question),
            parameters=params,
            not_supported=["spectrum", "seasonal", "anomaly", "changepoint"],
        )

    # ---------------- 比率 ----------------
    def extra_metrics(self, clean: CleanDataset, plan: AnalysisPlan) -> MetricTable:
        frame = clean.frame
        p = plan.parameters
        rows: list[MetricRow] = []

        def add(mid, name, col, value, unit, method, formula, window="TTM", group=None,
                baseline=None):
            if value is None or (isinstance(value, float) and not math.isfinite(value)):
                value = None
            else:
                value = float(value)
            if baseline is not None and not math.isfinite(float(baseline)):
                baseline = None
            # 方向由指标 ID 决定，不靠调用方逐个传：同一比率在任何调用点都该是同一方向。
            direction = RATIO_DIRECTION.get(mid.split("@", 1)[0])
            delta = None
            beats = None
            if value is not None and baseline is not None and direction:
                baseline = float(baseline)
                delta = value - baseline
                beats = delta > 0 if direction == "higher_better" else delta < 0
            rows.append(MetricRow(metric_id=mid, name=name, column=str(col or ""),
                                  group=group, value=value, unit=unit, window=window,
                                  method=method, formula=formula,
                                  baseline=baseline if value is not None else None,
                                  baseline_note=("上年同期" if (value is not None and baseline is not None) else None),
                                  direction=direction,
                                  beats_baseline=beats, baseline_delta=delta))

        def per_symbol(base_key: str) -> dict[str, str]:
            base = p.get(base_key)
            if not base:
                return {}
            prefix = f"{base}@"
            direct = {c.split("@", 1)[1]: c for c in frame.columns
                      if isinstance(c, str) and c.startswith(prefix)}
            if direct:
                return direct
            return {"": base} if base in frame.columns else {}

        symbols = per_symbol("revenue_column")
        if not symbols:
            return MetricTable(rows=[], generated_by="mtsa.scenarios.financial.extra_metrics")

        # 归因行放到所有公司的比率之后（W5）：报告第 5 节的指标表有行数上限，
        # 若把每家 9 行归因插在公司之间，会把后几家公司的普通比率挤出表外。
        attr_pending: list[tuple] = []
        for sym, rev_col in symbols.items():
            mapping = {k: per_symbol(k).get(sym) for k in (
                "revenue_column", "gross_profit_column", "operating_income_column",
                "net_income_column", "assets_column", "liabilities_column", "equity_column",
                "current_assets_column", "current_liabilities_column", "inventory_column",
                "receivables_column", "ocf_column", "capex_column")}
            if not mapping.get("net_income_column"):
                continue
            # 统一成规范列名；不能简单去掉 `_column` 后缀——`assets_column` 会变成
            # `assets`，而下游按 `total_assets` 取值，结果全是 None（第一版踩过）。
            canon = {
                "revenue_column": "revenue", "gross_profit_column": "gross_profit",
                "operating_income_column": "operating_income", "net_income_column": "net_income",
                "assets_column": "total_assets", "liabilities_column": "total_liabilities",
                "equity_column": "total_equity", "current_assets_column": "current_assets",
                "current_liabilities_column": "current_liabilities",
                "inventory_column": "inventory", "receivables_column": "receivables",
                "ocf_column": "operating_cash_flow", "capex_column": "capex",
            }
            df = pd.DataFrame({canon[k]: pd.to_numeric(frame[v], errors="coerce")
                               for k, v in mapping.items() if v}).sort_index()
            # 宽表的时间轴是各公司财季末日的**并集**（9 月 / 10 月 / 1 月…），
            # 别家公司的季末在本公司名下是整行空值。若在这条并集轴上按行号切「近 4 行 /
            # 往前 4 行」：窗口会混进空行、或用更早的季度补位——#73 实测 v1 里 AAPL
            # 的「上年同期」取到的是 2026-03-31，而不是 2025-09-30。所以先取出
            # 本公司自己的申报季度，所有窗口只在它上面取。
            # #75：判据从「收入非空」放宽为「该行任一字段非空」。两者在现有四份夹具上
            # 完全等价（0 行「收入缺、其他字段有值」），但后者不会把「已申报、只是收入
            # 缺失」的季度整行踢出时间轴——那会让「近 4 季」悄悄变成「近 5 个申报季里的 4 个」。
            own = df[df.notna().any(axis=1)]
            if len(own) < 5:
                continue

            def _tail(d: pd.DataFrame, col: str, n: int) -> np.ndarray | None:
                """本公司最近 n 个申报季度的取值；任一期缺失就返回 None。

                缺失不外推、不拿更早的季度凑数（#73：LOW 的应收有 16 个季度缺失，
                旧口径 dropna 后用残余值算「四个季度均值」，把 0.94 亿美元当成常态）。
                """
                if col not in d or len(d) < n:
                    return None
                v = d[col].to_numpy(dtype=float)[-n:]
                return None if np.isnan(v).any() else v

            def _ratios(d: pd.DataFrame) -> dict[str, float | None]:
                """一套公式算全部比率。传本公司全序列得本期，传 `own.iloc[:-4]` 得上年同期。

                `d` 必须是本公司自己的申报季度（见上的 `own`）。同比基准必须**重算公式**，
                不能拿「本期的值减 4 季前的某个分量」——TTM 是滚动窗口，只挪一个分量
                得到的不是同一口径。
                """
                def ttm(col: str) -> float | None:
                    w = _tail(d, col, 4)
                    return float(w.sum()) if w is not None else None

                def avg(col: str) -> float | None:
                    w = _tail(d, col, 4)
                    return float(w.mean()) if w is not None else None

                def latest(col: str) -> float | None:
                    w = _tail(d, col, 1)
                    return float(w[0]) if w is not None else None

                def yoy(col: str) -> float | None:
                    w = _tail(d, col, 8)
                    if w is None:
                        return None
                    before = float(w[:4].sum())
                    return float(w[4:].sum() / before - 1.0) if before else None

                rev = ttm("revenue")
                ni = ttm("net_income")
                ocf = ttm("operating_cash_flow")
                assets, equity = avg("total_assets"), avg("total_equity")
                gross, op = ttm("gross_profit"), ttm("operating_income")
                ca, cl = latest("current_assets"), latest("current_liabilities")
                recv_now = recv_prev = None
                recv_ttm_now = recv_ttm_prev = None
                if "receivables" in d:
                    s = d["receivables"].to_numpy(dtype=float)
                    # 单季应收：本期末 vs 上年同季（t-4）；两端都必须有值。
                    if len(s) >= 1 and not np.isnan(s[-1]):
                        recv_now = float(s[-1])
                    if len(s) >= 5 and not np.isnan(s[-5]):
                        recv_prev = float(s[-5])
                    # TTM 均值口径：单季末的应收受账期与季节性影响，可比性差。
                    # 最近 4 个申报季度全非空才算「近 4 季均值」，前 4 季同理。
                    w4 = _tail(d, "receivables", 4)
                    w8 = _tail(d, "receivables", 8)
                    if w4 is not None:
                        recv_ttm_now = float(w4.mean())
                    if w8 is not None:
                        recv_ttm_prev = float(w8[:4].mean())

                def ratio(num, den):
                    return num / den if num is not None and den not in (None, 0) else None

                net_margin = ratio(ni, rev)
                gross_margin = ratio(gross, rev)
                op_margin = ratio(op, rev)
                asset_turnover = ratio(rev, assets)
                equity_mult = ratio(assets, equity)
                roe = ratio(ni, equity)
                roa = ratio(ni, assets)
                current_ratio = ratio(ca, cl)
                debt_ratio = ratio(latest("total_liabilities"), latest("total_assets"))
                ocf_ni = ratio(ocf, ni)
                accrual = ratio((ni - ocf) if (ni is not None and ocf is not None) else None,
                                assets)
                rev_yoy = yoy("revenue")
                recv_yoy = (recv_now / recv_prev - 1.0) if (recv_now and recv_prev) else None
                recv_ttm_yoy = (recv_ttm_now / recv_ttm_prev - 1.0) \
                    if (recv_ttm_now is not None and recv_ttm_prev) else None
                capex_ratio = ratio(ttm("capex"), rev)
                return {
                    "revenue_ttm": rev, "revenue_yoy": rev_yoy,
                    "net_income_ttm": ni,
                    "gross_margin": gross_margin, "operating_margin": op_margin,
                    "net_margin": net_margin, "roe": roe, "roa": roa,
                    "asset_turnover": asset_turnover, "equity_multiplier": equity_mult,
                    "dupont_roe": (net_margin * asset_turnover * equity_mult
                                   if None not in (net_margin, asset_turnover, equity_mult)
                                   else None),
                    "current_ratio": current_ratio, "debt_to_assets": debt_ratio,
                    "ocf_to_net_income": ocf_ni, "accrual_ratio": accrual,
                    "receivables_yoy": recv_yoy, "receivables_ttm_yoy": recv_ttm_yoy,
                    "receivables_gap": (recv_ttm_yoy - rev_yoy
                                        if (recv_ttm_yoy is not None and rev_yoy is not None)
                                        else None),
                    "capex_to_revenue": capex_ratio,
                }

            cur = _ratios(own)
            # 上年同期：在本公司自己的序列上退 4 个季度（= 1 年）。至少要有 8 个申报季度，
            # 才能算出「截至 t−4 季」的 4 季 TTM。历史不足时不给基准，也不给 beats——
            # 不用上期值或 0 顶替。
            prev = _ratios(own.iloc[:-4]) if len(own) >= 8 else {}

            add(f"fin.revenue_ttm@{sym}", "营业收入（TTM）", rev_col, cur["revenue_ttm"], "百万美元",
                "sum_last_4q", "sum(revenue, last 4 quarters)", group=sym,
                baseline=prev.get("revenue_ttm"))
            add(f"fin.revenue_yoy@{sym}", "营业收入同比", rev_col, cur["revenue_yoy"], None,
                "ttm_yoy", "TTM_revenue / TTM_revenue(t-4) - 1", group=sym,
                baseline=prev.get("revenue_yoy"))
            add(f"fin.gross_margin@{sym}", "毛利率", rev_col, cur["gross_margin"], None,
                "ttm_ratio", "TTM_gross_profit / TTM_revenue", group=sym,
                baseline=prev.get("gross_margin"))
            add(f"fin.operating_margin@{sym}", "营业利润率", rev_col, cur["operating_margin"], None,
                "ttm_ratio", "TTM_operating_income / TTM_revenue", group=sym,
                baseline=prev.get("operating_margin"))
            add(f"fin.net_margin@{sym}", "净利率", rev_col, cur["net_margin"], None,
                "ttm_ratio", "TTM_net_income / TTM_revenue", group=sym,
                baseline=prev.get("net_margin"))
            add(f"fin.roe@{sym}", "净资产收益率 ROE", rev_col, cur["roe"], None,
                "ttm_ratio", "TTM_net_income / mean(equity, last 4q)", group=sym,
                baseline=prev.get("roe"))
            add(f"fin.roa@{sym}", "总资产收益率 ROA", rev_col, cur["roa"], None,
                "ttm_ratio", "TTM_net_income / mean(assets, last 4q)", group=sym,
                baseline=prev.get("roa"))
            add(f"fin.asset_turnover@{sym}", "总资产周转率", rev_col, cur["asset_turnover"], None,
                "ttm_ratio", "TTM_revenue / mean(assets, last 4q)", group=sym,
                baseline=prev.get("asset_turnover"))
            add(f"fin.equity_multiplier@{sym}", "权益乘数", rev_col, cur["equity_multiplier"], None,
                "ratio", "mean(assets) / mean(equity)", group=sym,
                baseline=prev.get("equity_multiplier"))
            add(f"fin.dupont_roe@{sym}", "杜邦分解 ROE", rev_col, cur["dupont_roe"],
                None, "dupont", "net_margin * asset_turnover * equity_multiplier", group=sym,
                baseline=prev.get("dupont_roe"))
            add(f"fin.current_ratio@{sym}", "流动比率", rev_col, cur["current_ratio"], None,
                "ratio", "current_assets / current_liabilities", window="latest", group=sym,
                baseline=prev.get("current_ratio"))
            add(f"fin.debt_to_assets@{sym}", "资产负债率", rev_col, cur["debt_to_assets"], None,
                "ratio", "total_liabilities / total_assets", window="latest", group=sym,
                baseline=prev.get("debt_to_assets"))
            add(f"fin.ocf_to_net_income@{sym}", "经营现金流/净利润", rev_col,
                cur["ocf_to_net_income"], None,
                "ttm_ratio", "TTM_OCF / TTM_net_income", group=sym,
                baseline=prev.get("ocf_to_net_income"))
            add(f"fin.accrual_ratio@{sym}", "应计比率", rev_col, cur["accrual_ratio"], None,
                "ttm_ratio", "(TTM_net_income - TTM_OCF) / mean(assets)", group=sym,
                baseline=prev.get("accrual_ratio"))
            add(f"fin.receivables_yoy@{sym}", "应收账款同比（单季）", rev_col,
                cur["receivables_yoy"], None,
                "yoy", "receivables / receivables(t-4) - 1", window="latest", group=sym,
                baseline=prev.get("receivables_yoy"))
            add(f"fin.receivables_ttm_yoy@{sym}", "应收账款 TTM 同比", rev_col,
                cur["receivables_ttm_yoy"], None,
                "ttm_yoy", "mean(receivables, last 4q) / mean(receivables, t-7..t-4) - 1",
                group=sym, baseline=prev.get("receivables_ttm_yoy"))
            add(f"fin.receivables_gap@{sym}", "应收 TTM 增速减收入增速", rev_col,
                cur["receivables_gap"], None, "difference",
                "receivables_ttm_yoy - revenue_yoy", group=sym,
                baseline=prev.get("receivables_gap"))
            add(f"fin.capex_to_revenue@{sym}", "资本开支/收入", rev_col,
                cur["capex_to_revenue"], None,
                "ttm_ratio", "TTM_capex / TTM_revenue", group=sym,
                baseline=prev.get("capex_to_revenue"))

            # ---- 变化归因（W5）----
            # 两个恒等式拆开，分解顺序固定并写进公式：
            #   ROE = 净利率 × 周转 × 杠杆，依次替换净利率、周转、杠杆；
            #   净利润 = 收入 × 净利率，依次替换收入、净利率。
            # 换顺序各项数值会变、合计不变；残差单独落成指标，用来证明没有漏项。
            m1, m0 = cur["net_margin"], prev.get("net_margin")
            t1, e1 = cur["asset_turnover"], cur["equity_multiplier"]
            t0, e0 = prev.get("asset_turnover"), prev.get("equity_multiplier")
            roe1, roe0 = cur["roe"], prev.get("roe")
            if all(v is not None and math.isfinite(v)
                   for v in (m1, t1, e1, m0, t0, e0, roe1, roe0)):
                d_roe = roe1 - roe0
                margin_eff = (m1 - m0) * t0 * e0
                turnover_eff = m1 * (t1 - t0) * e0
                leverage_eff = m1 * t1 * (e1 - e0)
                attr_pending += [
                    (sym, f"fin.roe_delta@{sym}", "ROE 同比变化", d_roe, None,
                     "difference", "ROE - ROE(t-4)"),
                    (sym, f"fin.roe_attr_margin@{sym}", "ROE 变化：净利率效应",
                     margin_eff, None, "dupont_attribution", "(m1-m0) * t0 * e0"),
                    (sym, f"fin.roe_attr_turnover@{sym}", "ROE 变化：周转效应",
                     turnover_eff, None, "dupont_attribution", "m1 * (t1-t0) * e0"),
                    (sym, f"fin.roe_attr_leverage@{sym}", "ROE 变化：杠杆效应",
                     leverage_eff, None, "dupont_attribution", "m1 * t1 * (e1-e0)"),
                    (sym, f"fin.roe_attr_residual@{sym}", "ROE 归因残差",
                     d_roe - (margin_eff + turnover_eff + leverage_eff), None,
                     "identity_residual", "roe_delta - (margin + turnover + leverage)"),
                ]

            R1, R0 = cur["revenue_ttm"], prev.get("revenue_ttm")
            N1, N0 = cur["net_income_ttm"], prev.get("net_income_ttm")
            if all(v is not None and math.isfinite(v)
                   for v in (R1, R0, N1, N0, m1, m0)):
                d_ni = N1 - N0
                rev_eff, ni_margin_eff = net_income_effects(R1, R0, m1, m0)
                attr_pending += [
                    (sym, f"fin.ni_delta@{sym}", "净利润同比变化（TTM）", d_ni,
                     "百万美元", "difference", "NI(TTM) - NI(TTM, t-4)"),
                    (sym, f"fin.ni_attr_revenue@{sym}", "净利润变化：收入效应",
                     rev_eff, "百万美元", "ni_attribution", "(R1-R0) * m0"),
                    (sym, f"fin.ni_attr_margin@{sym}", "净利润变化：净利率效应",
                     ni_margin_eff, "百万美元", "ni_attribution", "R1 * (m1-m0)"),
                    (sym, f"fin.ni_attr_residual@{sym}", "净利润归因残差",
                     d_ni - (rev_eff + ni_margin_eff), "百万美元",
                     "identity_residual", "ni_delta - (revenue + margin)"),
                ]

        for sym, mid, name, value, unit, method, formula in attr_pending:
            add(mid, name, symbols[sym], value, unit, method, formula, group=sym)
        # ---- 行业分组：样本内同行中位数（#75）----
        # 中位数只由上面的公司比率行汇总（industry.summarize 是纯函数，不重算公司比率）；
        # 组内公司数 ≥20 且该比率有效值 ≥20 才产出指标行，未达标的拒绝原因落在 data.industry。
        industry_map = p.get("industry_map")
        if industry_map:
            block = industry_mod.summarize(rows, industry_map)
            first_row: dict[str, MetricRow] = {}
            for r in rows:
                if r.value is not None:
                    first_row.setdefault(r.metric_id.split("@", 1)[0], r)
            for g in block["groups"]:
                for key in industry_mod.MEDIAN_RATIOS:
                    med = (g.get("medians") or {}).get(key)
                    if not med:
                        continue
                    ref = first_row.get(f"fin.{key}")
                    add(med["metric_id"], f"{med['name']}·SIC {g['sic']} 同行中位数", "",
                        med["value"], ref.unit if ref else None, "industry_median",
                        f"median(fin.{key}) over {med['n']} companies with SIC {g['sic']} "
                        f"(n>={block['min_group_size']})",
                        window=med.get("window") or (ref.window if ref else "TTM"), group=None)
        return MetricTable(rows=rows, generated_by="mtsa.scenarios.financial.extra_metrics",
                           code_ref="src/mtsa/scenarios/financial.py::FinancialAdapter.extra_metrics")

    # ---------------- 图表 ----------------
    def figure_specs(self, plan: AnalysisPlan) -> list[dict]:
        p = plan.parameters
        symbols = list(p.get("symbols") or [])
        rev = p.get("revenue_column")
        ni = p.get("net_income_column")

        specs: list[dict] = []
        multi = bool(p.get("multi_entity"))
        show = [s for s in ("AAPL", "NVDA", "MSFT") if s in symbols][:2] or symbols[:2]
        # 金额单位必须写在轴上：表里是「百万美元」，图上不写会被读成美元或十亿美元。
        unit = "百万美元"
        # 图例用中文：报告面向读者，不该让 `net_income@AAPL` 出现在图上。
        labels = {"revenue": "营业收入", "net_income": "净利润"}

        def _labels(sym: str | None) -> dict:
            out = {}
            for base, text in labels.items():
                if not p.get({"revenue": "revenue_column",
                              "net_income": "net_income_column"}[base]):
                    continue
                out[f"{base}@{sym}" if sym else base] = text
            return out

        if not multi:
            specs.append({"id": "fin_company", "kind": "series",
                          "title": "营业收入与净利润（季度）", "yaxis_title": unit,
                          "yaxis_tickformat": ",.0f",
                          "columns": [c for c in (rev, ni) if c], "label_map": _labels(None)})
        else:
            for sym in show:
                specs.append({"id": f"fin_{sym.lower()}", "kind": "series",
                              "title": f"{sym}：营业收入与净利润（季度）",
                              "yaxis_title": unit, "yaxis_tickformat": ",.0f",
                              "columns": [c for c in (f"{rev}@{sym}", f"{ni}@{sym}") if rev and ni],
                              "label_map": _labels(sym)})
        specs.append({"id": "fin_margin", "kind": "metric_bar",
                      "title": "净利率（TTM）", "metric_prefix": "fin.net_margin@"})
        specs.append({"id": "fin_roe", "kind": "metric_bar",
                      "title": "ROE（TTM）", "metric_prefix": "fin.roe@",
                      # ROE 超过 100% 不是算错：回购让净资产变小，分母小则比值大；
                      # 净资产为负（如 LOW）时 ROE 为负，同样不是算错。
                      "note": "ROE 超 100% 或为负，多因回购把净资产压低（为负时比值为负）"})
        return specs

    # ---------------- 结论 ----------------
    def conclusions(self, ctx: ScenarioContext) -> tuple[list[Conclusion], list[Evidence]]:
        conclusions: list[Conclusion] = []
        evidences: list[Evidence] = []
        nid = [0]

        def add(category, text, metric_ids, artifact_ids, code_ref, caveat="", data_refs=(),
                support="supported", support_reason=""):
            nid[0] += 1
            eid = f"ev_{nid[0]:03d}"
            evidences.append(Evidence(evidence_id=eid, claim=text, metric_ids=list(metric_ids),
                                      artifact_ids=list(artifact_ids), code_ref=code_ref,
                                      caveat=caveat, data_refs=list(data_refs)))
            conclusions.append(Conclusion(conclusion_id=f"con_{nid[0]:03d}", category=category,
                                          text=text, evidence_ids=[eid], limitations=caveat,
                                          support=support, support_reason=support_reason))

        # 判据命中由引擎在结论之前算好（`rules.evaluate`），这里只消费。
        hits = list(getattr(ctx, "rule_hits", []) or [])

        def hits_of(*rule_ids):
            return [h for h in hits if h.rule_id in rule_ids]

        def hit_refs(subset):
            keep = {id(h) for h in subset}
            return [f"data.rule_hits[{i}]" for i, h in enumerate(hits) if id(h) in keep]

        def rows(prefix):
            return [r for r in ctx.extra.rows
                    if r.metric_id.startswith(prefix) and r.value is not None]

        def fmt_pct(v):
            return f"{v:.1%}"

        multi = bool(ctx.plan.parameters.get("multi_entity"))
        margins = rows("fin.net_margin@")
        if margins:
            if multi:
                best = max(margins, key=lambda r: r.value)
                worst = min(margins, key=lambda r: r.value)
                med = float(np.median([r.value for r in margins]))
                text = (f"{len(margins)} 家公司 TTM 净利率中位数 {fmt_pct(med)}，最高 {best.group} "
                        f"{fmt_pct(best.value)}，最低 {worst.group} {fmt_pct(worst.value)}。")
            else:
                text = f"TTM 净利率 {fmt_pct(margins[0].value)}。"
            caveat = "TTM 口径；净利率受一次性损益影响，未做非经常性项目剔除"
            if ctx.plan.parameters.get("industry_map"):
                caveat += "；这是跨行业混合中位数，同行业对比见「行业对比」"
            add("盈利能力", text, [r.metric_id for r in margins], ["art_fig_fin_margin"],
                "src/mtsa/scenarios/financial.py::extra_metrics", caveat)

        growth = rows("fin.revenue_yoy@")
        if growth:
            if multi:
                top = max(growth, key=lambda r: r.value)
                med = float(np.median([r.value for r in growth]))
                text = (f"TTM 营业收入同比中位数 {fmt_pct(med)}，最快 {top.group} "
                        f"{fmt_pct(top.value)}。")
            else:
                text = f"TTM 营业收入同比 {fmt_pct(growth[0].value)}。"
            add("成长性", text,
                [r.metric_id for r in growth] + [r.metric_id for r in rows("fin.revenue_ttm@")],
                ["art_fig_fin_margin"],
                "src/mtsa/scenarios/financial.py::extra_metrics",
                "季度同比未剔除并购与汇率影响；数据来源见第 1 节")

        cash = rows("fin.ocf_to_net_income@")
        if cash:
            weak = hits_of("FIN-R002")
            med = float(np.median([r.value for r in cash]))
            if multi:
                detail = ("；".join(f"{h.entity} {h.value:.2f}" for h in weak)
                          if weak else "无")
                text = (f"经营现金流/净利润中位数 {med:.2f}；低于 0.8 的公司：{detail}"
                        f"（判据 FIN-R002）。")
            else:
                tail = "，命中 FIN-R002" if weak else "，未命中 FIN-R002"
                text = f"经营现金流/净利润 {cash[0].value:.2f}{tail}。"
            add("现金质量", text, [r.metric_id for r in cash], ["art_fig_fin_roe"],
                "src/mtsa/rules.py::FINANCIAL_RULES",
                "OCF 为 TTM 求和；季节性强的公司单季比值波动大",
                data_refs=hit_refs(weak))

        solvency = rows("fin.current_ratio@") + rows("fin.debt_to_assets@")
        if solvency:
            cur = rows("fin.current_ratio@")
            debt = rows("fin.debt_to_assets@")
            if multi:
                low = min(cur, key=lambda r: r.value) if cur else None
                high = max(debt, key=lambda r: r.value) if debt else None
                parts = []
                if low:
                    parts.append(f"流动比率最低 {low.group} {low.value:.2f}")
                if high:
                    parts.append(f"资产负债率最高 {high.group} {fmt_pct(high.value)}")
                text = "；".join(parts) + "。"
            else:
                parts = []
                if cur:
                    parts.append(f"流动比率 {cur[0].value:.2f}")
                if debt:
                    parts.append(f"资产负债率 {fmt_pct(debt[0].value)}")
                text = "；".join(parts) + "。"
            debt_hits = hits_of("FIN-R004", "FIN-R005")
            if debt_hits:
                text += "判据命中：" + "、".join(dict.fromkeys(h.rule_id for h in debt_hits)) + "。"
            add("偿债能力", text, [r.metric_id for r in solvency], [],
                "src/mtsa/rules.py::FINANCIAL_RULES",
                "比率按最新季度资产负债表计算，未做表外负债调整",
                data_refs=hit_refs(debt_hits))

        # 同比（W4）：只统计有优劣方向、且算得出上年同期基准的比率。
        # 不给方向的比率（权益乘数、资本开支强度、增速类）不参与「改善/恶化」，
        # 否则等于替读者做了行业判断。
        base_rows = [r for r in ctx.extra.rows
                     if getattr(r, "direction", None) and getattr(r, "baseline", None) is not None
                     and r.value is not None]
        if base_rows:
            improved = [r for r in base_rows if r.beats_baseline]
            worsened = [r for r in base_rows if r.beats_baseline is False]
            per: dict[str, list[bool]] = {}
            for r in base_rows:
                per.setdefault(r.group or "", []).append(bool(r.beats_baseline))
            worst_co = max(per, key=lambda g: sum(1 for ok in per[g] if not ok)) if per else ""
            best_co = max(per, key=lambda g: sum(1 for ok in per[g] if ok)) if per else ""
            text = (f"与上年同期相比，{len(base_rows)} 项「公司×比率」组合中 "
                    f"{len(improved)} 项改善、{len(worsened)} 项恶化")
            if multi and per:
                text += (f"；恶化最多的是 {worst_co}（{sum(1 for ok in per[worst_co] if not ok)}"
                         f"/{len(per[worst_co])} 项），改善最多的是 {best_co}"
                         f"（{sum(1 for ok in per[best_co] if ok)}/{len(per[best_co])} 项）")
            text += "。"
            add("同比", text, [r.metric_id for r in base_rows], [],
                "src/mtsa/scenarios/financial.py::extra_metrics",
                "基准为上年同期重算值，不是行业中位数；改善/恶化只表示方向，不表示幅度显著",
                data_refs=[])

        # 归因（W5）：只消费已落盘的归因指标，不在这里重算效应。
        # 三项效应的顺序固定为「净利率 → 周转 → 杠杆」，换顺序各项数值会变、合计不变。
        def attr_rows(prefix):
            return {r.group: r for r in ctx.extra.rows
                    if r.metric_id.startswith(prefix) and r.value is not None}

        roe_delta = attr_rows("fin.roe_delta@")
        roe_eff = {k: attr_rows(f"fin.roe_attr_{k}@") for k in ("margin", "turnover", "leverage")}
        roe_res = attr_rows("fin.roe_attr_residual@")
        if roe_delta:
            labels = {"margin": "净利率", "turnover": "周转", "leverage": "杠杆"}
            per: dict[str, dict[str, float]] = {}
            for g in roe_delta:
                if all(g in roe_eff[k] for k in labels):
                    per[g] = {k: roe_eff[k][g].value for k in labels}
            # 净资产为负（权益乘数 ≤0）时 ROE 与三项效应没有经济含义：DELL 实测 ROE −1077%、
            # 「杠杆效应 −637pp」，若参与「变化最大」选取会把最显眼的位置让给一个无意义的数。
            # 它们仍留在指标表与归因表里，只是不参与主导项分布与极值选取。
            em_rows = {r.group: r for r in ctx.extra.rows
                       if r.metric_id.startswith("fin.equity_multiplier@") and r.value is not None}
            bad_equity = [g for g in per
                          if g not in em_rows or em_rows[g].value <= 0
                          or em_rows[g].baseline is None or em_rows[g].baseline <= 0]
            if bad_equity:
                for g in bad_equity:
                    per.pop(g, None)
                    roe_delta.pop(g, None)
            if per:
                def dominant(g):
                    return max(per[g], key=lambda k: abs(per[g][k]))

                counts = {k: sum(1 for g in per if dominant(g) == k) for k in labels}
                count_text = "、".join(f"{labels[k]} {n} 家"
                                      for k, n in sorted(counts.items(), key=lambda x: -x[1])
                                      if n)
                top = max(per, key=lambda g: abs(roe_delta[g].value))
                eff_text = "、".join(f"{labels[k]} {per[top][k] * 100:+.1f} 个百分点"
                                    for k in ("margin", "turnover", "leverage"))
                if multi:
                    text = (f"ROE 同比变化可完全分解为三项效应（残差 ≤1e-9）。按绝对值，"
                            f"主导项分布：{count_text}。ROE 变化最大的是 {top}"
                            f"（{roe_delta[top].value * 100:+.1f} 个百分点），其中{eff_text}。")
                else:
                    text = (f"ROE 同比变化 {roe_delta[top].value * 100:+.1f} 个百分点，"
                            f"其中{eff_text}；主导项为{labels[dominant(top)]}。")
                if bad_equity:
                    text += (f"另有 {len(bad_equity)} 家（{'、'.join(bad_equity[:6])}）"
                             "期末或上年同期净资产为负、权益乘数非正，ROE 与归因无经济含义，"
                             "未参与上述比较（数值仍见指标表与归因表）。")
                add("归因", text,
                    [r.metric_id for r in roe_delta.values()]
                    + [roe_eff[k][g].metric_id for k in labels for g in per],
                    [], "src/mtsa/scenarios/financial.py::extra_metrics",
                    "代数分解，不是因果；顺序固定为净利率→周转→杠杆，换顺序各项数值会变、"
                    "合计不变；净资产为负时杠杆效应无经济含义",
                    data_refs=[])

        # 行业对比（#75）：只消费落盘的中位数指标（fin.industry_median.*）与同源汇总，
        # 不在这里重算中位数。门槛写死在 industry.py：组 ≥20 家且有效值 ≥20。
        industry_map = ctx.plan.parameters.get("industry_map")
        if industry_map:
            block = industry_mod.summarize(ctx.extra.rows, industry_map)
            eligible = [g for g in block["groups"] if g["eligible"]]
            refused = [g for g in block["groups"] if not g["eligible"]]
            parts, med_ids = [], []
            for g in eligible:
                nm = (g.get("medians") or {}).get("net_margin")
                if nm:
                    parts.append(f"SIC {g['sic']} {g['sic_description']}（{g['n_companies']} 家）"
                                 f"TTM 净利率中位数 {fmt_pct(nm['value'])}（n={nm['n']}）")
                    med_ids.append(nm["metric_id"])
            if parts:
                text = "按 SIC 分组的样本内同行中位数：" + "；".join(parts) + "。"
            else:
                text = "按 SIC 分组后没有达标组，未计算样本内同行中位数。"
            if refused:
                text += ("低于 20 家门槛、不计算同行中位数："
                         + "、".join(f"SIC {g['sic']}（{g['n_companies']} 家）" for g in refused) + "。")
            ratio_names = block.get("ratio_names") or {}
            thin = [f"SIC {g['sic']} {ratio_names.get(key, key)}（{(g.get('ratio_notes') or {}).get(key)}）"
                    for g in eligible for key in industry_mod.MEDIAN_RATIOS
                    if key in (g.get("ratio_notes") or {})]
            if thin:
                text += "达标组内有效样本不足 20 的比率不计算：" + "；".join(thin) + "。"
            if block["unmapped_symbols"]:
                text += (f"另有 {len(block['unmapped_symbols'])} 家公司未映射 SIC，"
                         "未参与行业分组。")
            add("行业对比", text, med_ids, [],
                "src/mtsa/industry.py::summarize",
                "样本内同行中位数：预选大公司子集，不是全行业分位；各公司取各自最新 TTM、"
                "财季末不同；组内公司数 ≥20 且该比率有效值 ≥20 才计算")

        # 红旗 = 所有高优先级判据的命中，不再单独写死「应收」一条。
        high = [h for h in hits if h.severity == "high"]
        if high:
            body = "；".join(h.describe() for h in high)
            notes = "；".join(dict.fromkeys(_RULE_NOTE[h.rule_id]
                                           for h in high if h.rule_id in _RULE_NOTE))
            text = f"命中 {len(high)} 条高优先级判据：{body}。"
            if notes:
                text += f"解读：{notes}。"
            # 证据只挂命中的那几条判据的指标：把没命中的应收指标也列上，
            # 读者会以为它们与这条结论有关。
            add("红旗", text, [h.metric_id for h in high],
                [], "src/mtsa/rules.py::FINANCIAL_RULES",
                "判据是核查线索，不是造假认定；阈值未按行业校准",
                data_refs=hit_refs(high))

        # 每家公司的实际季度数：写死「40 期」在真实数据（81 期）上就是错的；
        # 多公司财历不同时各家的季度数还可以不同（EDGAR 实测 40–77），写单一最大值也是错的。
        entities = list(ctx.plan.parameters.get("symbols") or [])
        counts: list[int] = []
        if entities:
            for sym in entities:
                n_sym = 0
                for col in ctx.plan.target_columns:
                    if str(col).endswith(f"@{sym}") and col in ctx.clean.frame:
                        n_sym = max(n_sym, int(ctx.clean.frame[col].notna().sum()))
                counts.append(n_sym)
            counts = [c for c in counts if c > 0]
        else:
            for col in ctx.plan.target_columns:
                try:
                    counts.append(int(ctx.clean.frame[col].notna().sum()))
                except (KeyError, TypeError, ValueError):
                    continue
        periods = max(counts) if counts else 0
        if not counts:
            periods_text = "季度数未知"
        elif len(counts) == 1:
            periods_text = f"{counts[0]} 个季度"
        elif min(counts) == max(counts):
            periods_text = f"每家公司 {counts[0]} 个季度（{len(counts)} 家）"
        else:
            periods_text = f"每家公司 {min(counts)}–{max(counts)} 个季度（{len(counts)} 家）"
        # 判据「未能评估」要单独说：它和「命中 0 条」在报告里长得一样，
        # 但含义相反——一个是查过没超线，一个是根本没查成。
        skipped = list(getattr(ctx, "rule_skipped", []) or [])
        if skipped:
            detail = "、".join(f"{s['rule_id']} {s['name']}" for s in skipped)
            add("判据适用性",
                f"{detail} 因缺少可比的指标值未能评估——证据不足，不能按「未命中」理解。"
                "常见原因是季度数不足 8 期，应收 TTM 同比无法计算。",
                [], [], "src/mtsa/rules.py::evaluate_detailed",
                "指标缺失时判据不参与求值；见第 9 节判据表末尾的未评估说明",
                data_refs=["data.rules.skipped"],
                support="abstain",
                support_reason=f"{len(skipped)} 条判据没有可用指标")

        add("数据口径",
            f"本场景为季度频率（{periods_text}）：频谱、季节分解、异常点与变化点"
            "均已关闭——这个长度上这些方法给不出可用结果；"
            "利润表与现金流用 TTM，资产负债表用最近 4 季均值。",
            [], [], "src/mtsa/scenarios/financial.py::plan",
            f"每家 {periods} 期，统计检验的样本量远小于日频数据；TTM 口径详见第 5 节公式列")
        return conclusions, evidences


register(FinancialAdapter())
