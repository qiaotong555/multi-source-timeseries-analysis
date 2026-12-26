# -*- coding: utf-8 -*-
"""问题需求抽取：把一句话的问题拆成可核对的需求项，并判定每项有没有被回答。

三条设计约束：

1. **纯规则，不调模型。** 需求抽取如果由模型做，「问题答没答」就会随模型漂移，
   同一份数据两次运行给出不同的覆盖判定，报告的可复现性直接破掉。
2. **只做指向，不产生新数值。** 回答列只摘录已有结论的句子，或指出章节与检验行；
   任何数字都来自结论或检验表本身。
3. **三种「没答」必须分开。** `未执行`（计划里没有这一项）、`不适用`（场景显式关闭）、
   `无对应结论`（跑了但没写文字结论）。把三者混成「未检出」，是这个项目一直在防的错误。

另外，没被映射到分析项的子句要单独列出来——否则首屏只列「已识别」的部分，
读者会以为其余部分也被核对过了。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence

# ---------------------------------------------------------------- 词表

@dataclass(frozen=True)
class _Term:
    key: str
    label: str
    patterns: tuple[str, ...]
    scenes: tuple[str, ...] = ("weather", "stock", "financial")
    categories: tuple[str, ...] = ()
    metric_prefixes: tuple[str, ...] = ()
    # 用于「没有结论时判断到底有没有算出数值」——两者都没有才是真的没产出。
    metric_hints: tuple[str, ...] = ()


# 关键词按「先具体、后笼统」排列；`相关` 用后顾断言排除「自相关」，
# `周期` 排除「下一周期/一个周期」——它们属于预测，不是频谱。
TERMS: tuple[_Term, ...] = (
    _Term("trend", "趋势", (r"趋势", r"单调", r"上升", r"下降", r"走低", r"走高"),
          categories=("趋势",), metric_hints=("trend.",)),
    _Term("seasonal", "季节性", (r"季节性", r"季节结构", r"季节", r"月份效应", r"月度模式"),
          categories=("季节性",), metric_hints=("seasonal.",)),
    _Term("spectrum", "周期与频谱",
          (r"周期性", r"频谱", r"功率谱", r"主频", r"频率成分", r"周期长度",
           r"(?<!下一)(?<!一个)周期"),
          categories=("周期",)),
    _Term("autocorr", "自相关", (r"自相关", r"序列相关")),
    _Term("corr", "相关性", (r"(?<!自)相关", r"关联性", r"关联度"), categories=("相关性",),
          metric_hints=("corr.pearson",)),
    _Term("lag", "滞后关系", (r"滞后", r"领先", r"时滞", r"lag"), categories=("滞后关系",),
          metric_hints=("corr.best_lag",)),
    _Term("anomaly", "异常", (r"异常", r"离群", r"outlier"), categories=("异常检测",)),
    # 「突变更点」是错字，实际要的是变化点；`突变` 独立命中即可。
    _Term("changepoint", "变化点", (r"变化点", r"变点", r"突变", r"断点", r"转折", r"拐点"),
          categories=("变化点",)),
    _Term("extreme", "极端值", (r"极端", r"极值", r"破纪录", r"历史新高", r"历史新低"),
          categories=("极端值",), metric_hints=("extreme",)),
    _Term("stationarity", "平稳性", (r"平稳", r"单位根")),
    _Term("normality", "正态性", (r"正态", r"分布形态")),
    _Term("forecast", "预测", (r"预测", r"未来", r"接下来", r"下一期", r"下一周期",
                               r"下个周期", r"forecast"),
          categories=("预测",)),
    _Term("quality", "数据质量", (r"缺失", r"缺测", r"空值", r"重复", r"乱序", r"脏数据",
                                  r"数据质量")),
    # `检验` 是兜底项：同一子句里已经有具体的检验类型时不再单列。
    _Term("test", "统计检验", (r"检验", r"显著性")),
    _Term("factors", "因素分析", (r"影响因素", r"受哪些因素", r"受什么影响", r"哪些因素",
                                   r"因素", r"原因", r"为什么"),
          scenes=("weather", "stock"), categories=("因素分析",)),

    # ---- 股票场景 ----
    _Term("return_risk", "收益与风险", (r"收益", r"回报", r"回撤", r"夏普", r"波动率", r"风险"),
          scenes=("stock",), categories=("收益风险",)),
    _Term("volume_price", "量价关系", (r"量价", r"成交量", r"放量", r"缩量"),
          scenes=("stock",), categories=("量价关系",)),
    _Term("backtest", "回测", (r"回测", r"策略", r"超额", r"跑赢"),
          scenes=("stock",), categories=("回测",)),
    _Term("adjust", "复权校验", (r"复权", r"除权", r"分红"),
          scenes=("stock",), categories=("复权校验",)),

    # ---- 财务报表场景 ----
    _Term("profitability", "盈利能力", (r"盈利", r"利润", r"毛利", r"净利", r"利润率",
                                        r"回报率", r"roe", r"roa"),
          scenes=("financial",), categories=("盈利能力",),
          metric_prefixes=("fin.net_margin@", "fin.gross_margin@", "fin.roe@", "fin.roa@")),
    _Term("growth", "成长性", (r"成长", r"增长", r"增速", r"同比", r"营收增", r"收入增"),
          scenes=("financial",), categories=("成长性",),
          metric_prefixes=("fin.revenue_yoy@", "fin.revenue_ttm@")),
    _Term("cash_quality", "现金质量", (r"现金", r"ocf", r"含金量", r"应计", r"收现"),
          scenes=("financial",), categories=("现金质量",),
          metric_prefixes=("fin.ocf_to_net_income@", "fin.accrual_ratio@")),
    _Term("solvency", "偿债能力", (r"偿债", r"负债", r"杠杆", r"流动比率", r"速动"),
          scenes=("financial",), categories=("偿债能力",),
          metric_prefixes=("fin.current_ratio@", "fin.debt_to_assets@")),
    _Term("red_flag", "红旗", (r"红旗", r"造假", r"粉饰", r"应收", r"存货", r"风险信号"),
          scenes=("financial",), categories=("红旗",),
          metric_prefixes=("fin.receivables_gap@", "fin.receivables_yoy@")),

    # ---- WiFi CSI 场景 ----
    _Term("csi_denoise", "去噪与信噪比", (r"去噪", r"信噪比", r"\bsnr\b", r"噪声", r"降噪"),
          scenes=("csi",), categories=("去噪与信噪比",),
          metric_prefixes=("csi.signal.", "csi.denoise.")),
    _Term("csi_packet", "丢包与采样间隔", (r"丢包", r"丢帧", r"采样间隔", r"采样率", r"链路质量"),
          scenes=("csi",), categories=("链路质量",),
          metric_prefixes=("csi.link.",)),
    _Term("csi_phase", "幅相校准", (r"相位", r"幅相", r"校准", r"卷绕", r"unwrap"),
          scenes=("csi",), categories=("相位校准",),
          metric_prefixes=("csi.phase.",)),
    _Term("csi_pca", "主成分", (r"主成分", r"\bpca\b", r"降维"),
          scenes=("csi",), categories=("主成分",),
          metric_prefixes=("csi.pca.",)),
    _Term("csi_activity", "活动片段", (r"活动", r"动作", r"片段", r"事件", r"时间线"),
          scenes=("csi",), categories=("活动片段",),
          metric_prefixes=("csi.activity.",)),

    # ---- 彩票场景 ----
    _Term("lot_predict", "可预测性", (r"预测", r"中奖号码", r"规律", r"推荐号码", r"能买吗", r"下一期"),
          scenes=("lottery",), categories=("免责声明",)),
    _Term("lot_freq", "号码频率", (r"频率", r"冷热", r"冷号", r"热号", r"出现次数", r"频次", r"频数"),
          scenes=("lottery",), categories=("号码频率",),
          metric_prefixes=("lot.freq.",)),
    _Term("lot_dist", "位置与区间分布",
          (r"位置", r"分布", r"区间", r"奇偶", r"大小", r"号段", r"均匀"),
          scenes=("lottery",), categories=("位置分布", "奇偶与区间"),
          metric_prefixes=("lot.position.", "lot.zone.", "lot.oddeven.")),
    _Term("lot_random", "随机性检验", (r"随机", r"游程", r"卡方", r"自相关", r"独立"),
          scenes=("lottery",), categories=("随机性检验", "自相关"),
          metric_prefixes=("lot.autocorr.", "lot.run.")),
    _Term("lot_window", "时间窗口稳定性", (r"窗口", r"稳定", r"前后", r"变化趋势", r"随时间"),
          scenes=("lottery",), categories=("时间窗口稳定性",),
          metric_prefixes=("lot.window.",)),
)

# 场景通用的词表（趋势/频谱/异常等）里追加 csi / lottery 适用的项：
# - csi 支持频谱、相关、异常、变化点、极值与统计检验；
# - lottery 只适用数据质量与随机性；趋势/季节/预测等写进 not_supported，首屏标「不适用」。
_CSI_COMMON = {"quality", "corr", "anomaly", "changepoint", "extreme", "spectrum",
               "test", "stationarity", "normality", "autocorr", "seasonal", "forecast", "trend"}
_LOTTERY_COMMON = {"quality", "trend", "seasonal", "forecast", "spectrum", "anomaly",
                   "changepoint", "extreme", "corr", "lag", "test", "stationarity",
                   "normality", "autocorr"}
TERMS = tuple(
    _Term(t.key, t.label, t.patterns,
          scenes=tuple(dict.fromkeys(
              t.scenes + (("csi",) if t.key in _CSI_COMMON else ())
              + (("lottery",) if t.key in _LOTTERY_COMMON else ()))),
          categories=t.categories, metric_prefixes=t.metric_prefixes,
          metric_hints=t.metric_hints)
    if t.key in (_CSI_COMMON | _LOTTERY_COMMON) else t
    for t in TERMS
)

# 子句里点了名的列，优先引用它对应的结论。
# 没有这张表时，「气压有什么季节性」会摘到第一条（temperature）的句子——
# 子句问气压、回答讲气温，首屏就成了新的误导源。
_COLUMN_ALIASES = {
    "气温": ("temperature", "temp"), "温度": ("temperature", "temp"),
    "气压": ("pressure",), "湿度": ("humidity",),
    "风速": ("wind",), "阵风": ("gust",), "降水": ("rain", "precip"), "降雨": ("rain",),
    "收入": ("revenue",), "净利润": ("net_income",), "毛利": ("gross_profit",),
    "现金流": ("cash_flow", "ocf"), "应收": ("receiv",),
    "成交量": ("volume",), "收盘": ("close",), "收益": ("return",),
}

_BY_KEY = {t.key: t for t in TERMS}

_COMPILED: dict[str, re.Pattern[str]] = {
    # IGNORECASE 只影响拉丁缩写（ROE/OCF/lag），中文不受影响。
    t.key: re.compile("|".join(t.patterns), re.IGNORECASE) for t in TERMS
}

# 需求没被回答时的原因。`不适用` 只用于场景显式关闭的项。
# 旧表里的文字按财务季度数据写；新场景（csi / lottery）按场景单独给原因，
# 避免彩票问「异常」时被解释成「季度序列上点检器候选过多」。
_UNSUPPORTED_REASON = {
    "spectrum": "季度频率（约 40 个点）估不出有意义的频谱",
    "seasonal": "该场景不做季节分解",
    "anomaly": "该场景不做通用离群点检测",
    "changepoint": "该场景不做均值变化点检测",
}
_SCENE_UNSUPPORTED_REASON = {
    "csi": {
        "seasonal": "CSI 为秒级短序列，不做季节分解",
        "forecast": "CSI 场景不做未来走势预测",
        "factors": "CSI 场景不做因果/因素归因",
        "trend": "CSI 幅度不做长期趋势外推",
    },
    "lottery": {
        "trend": "彩票号码不构成时间趋势：本场景只做频率、分布与随机性检验",
        "seasonal": "彩票不做季节分解",
        "spectrum": "彩票号码序列不做频谱/周期分析",
        "changepoint": "彩票不做均值变化点检测",
        "anomaly": "彩票不做通用离群点检测",
        "extreme": "彩票不做极值外推",
        "corr": "彩票不做号码间相关分析",
        "lag": "彩票不做领先滞后分析",
        "test": "彩票只做频率/分布/随机性检验（见卡方、游程与 Ljung-Box）",
        "stationarity": "彩票号码序列不做平稳性检验",
        "normality": "彩票号码离散取值，不做正态性检验",
        "autocorr": "自相关以 Ljung-Box 形式在随机性检验中给出",
        "forecast": "不预测中奖号码：彩票各期独立随机，历史频率不能提高下一期中奖概率",
    },
}

_NULL_NAME = {"adf": "单位根", "kpss": "平稳", "ljungbox": "无自相关",
              "jarque_bera": "正态", "mann_kendall": "无趋势"}
_TEST_LABEL = {"adf": "ADF", "kpss": "KPSS", "ljungbox": "Ljung-Box",
               "jarque_bera": "Jarque-Bera", "mann_kendall": "Mann-Kendall",
               "lot_freq": "号码频率卡方", "lot_odd_even": "奇偶卡方",
               "lot_zone": "区间卡方", "lot_window": "窗口同质性卡方",
               "lot_run": "每期奇数个数游程", "lot_ljungbox": "Ljung-Box"}
_NULL_NAME.update({"lot_freq": "号码均匀分布", "lot_odd_even": "奇偶各半",
                   "lot_zone": "各区间占比相等", "lot_window": "各窗口分布相同",
                   "lot_run": "随机", "lot_ljungbox": "无自相关"})
# 需求项依赖的工具。agent 模式下「计划里有、但工具没被调用」与「数据不足」
# 是两回事——前者要写「未执行」，不能拿「样本长度不足」搪塞过去。
_NEED_TOOL = {
    "anomaly": "detect_anomalies",
    "changepoint": "detect_change_points",
    "spectrum": "analyze_spectrum",
    "stationarity": "run_stat_tests",
    "normality": "run_stat_tests",
    "autocorr": "run_stat_tests",
    "test": "run_stat_tests",
}
_DEFAULT_TOOL = "compute_metrics"

_TEST_KEYS = {
    "stationarity": ("adf", "kpss"),
    "normality": ("jarque_bera",),
    "autocorr": ("ljungbox",),
}

# 子句切分：标点 + 顺承/并列连接词。
# **不切 `和` / `与`**：它们连接的是并列主语（「气温与气压有什么季节性」），
# 切开后「气温」会变成一个孤立的未识别子句，而「气压」带走谓语——
# 首屏于是报「另有『柏林 2024 年的气温』没有映射」，这是假问题。
_SPLIT = re.compile(r"[，,。；;？?！!\n、]|以及|并且|同时|还有|另外")

# 纯元话语：去掉之后剩不下实词，就不算「一个没被识别的问题」。
_META = re.compile(
    r"请|说明|给出|告诉|帮我|看看|看一下|如果|依据|理由|为什么|怎么样|如何|什么|是否|"
    r"多少|有没有|没有|有|分析|检查|判断|找出|统计|评估|计算|原因|哪些|最后|先看|再看|先|再|"
    r"的|了|吗|呢|吧|一下|这个|那个|这些|那些")
_PUNCT = re.compile(r"[\s，,。；;？?！!、：:（）()\[\]“”\"'`]+")


@dataclass
class Need:
    need_id: str
    clause: str          # 问题里的原始子句，供读者核对
    key: str
    label: str
    match: str           # 命中的关键词，用于解释「为什么识别成这一项」

    def as_dict(self) -> dict[str, Any]:
        return {"need_id": self.need_id, "clause": self.clause, "analysis": self.key,
                "label": self.label, "match": self.match}


@dataclass
class NeedAnswer:
    need: Need
    status: str                      # answered / table / no_conclusion / not_run / unsupported
    summary: str
    conclusion_ids: list[str] = field(default_factory=list)
    metric_ids: list[str] = field(default_factory=list)
    section: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {**self.need.as_dict(), "status": self.status, "summary": self.summary,
                "conclusion_ids": list(self.conclusion_ids),
                "metric_ids": list(self.metric_ids), "section": self.section}


STATUS_TEXT = {
    "answered": "已回答",
    "table": "见表格",
    "no_conclusion": "无对应结论",
    "not_run": "未执行",
    "unsupported": "不适用",
}


# ---------------------------------------------------------------- 抽取

def _scenes(term: _Term, scene_id: str) -> bool:
    return scene_id in term.scenes


def _match_clause(clause: str, scene_id: str) -> list[tuple[int, str, str]]:
    """返回 [(位置, key, 命中词)]，按位置升序。"""
    hits: list[tuple[int, str, str]] = []
    for term in TERMS:
        if not _scenes(term, scene_id):
            continue
        m = _COMPILED[term.key].search(clause)
        if m:
            hits.append((m.start(), term.key, m.group(0)))
    if not hits:
        return []
    # 有具体检验类型时，抑制兜底的 `检验`
    if any(k != "test" for _, k, _ in hits):
        hits = [h for h in hits if h[1] != "test"]
    return sorted(hits)


def _substantive(clause: str) -> bool:
    if len(clause) < 4:
        return False
    # 阈值 3：`分析温度` 去掉元话语只剩「温度」，那是主语不是需求；
    # `跳空多不多` 剩 5 个字，是真需求。2 会把主语也当成未识别项报出来。
    return len(_PUNCT.sub("", _META.sub("", clause))) >= 3


def extract(question: str, scene_id: str) -> tuple[list[Need], list[str]]:
    """把问题拆成需求项；第二个返回值是没被识别、但看起来有内容的子句。"""
    needs: list[Need] = []
    unmatched: list[str] = []
    if not question or not question.strip():
        return needs, unmatched

    seen: set[str] = set()
    for raw in _SPLIT.split(question):
        clause = (raw or "").strip(" \t　")
        if not clause:
            continue
        hits = _match_clause(clause, scene_id)
        if hits:
            for _, key, word in hits:
                if key in seen:
                    continue
                seen.add(key)
                term = _BY_KEY[key]
                needs.append(Need(need_id=f"need_{len(needs) + 1:02d}", clause=clause,
                                  key=key, label=term.label, match=word))
        elif _substantive(clause):
            unmatched.append(clause)
    return needs, unmatched


# ---------------------------------------------------------------- 判定

# 结论尾部的「（方法：…）」是口径说明，不是发现本身；截断前先去掉，
# 否则 110 字会把一句话砍在 `robust_seasonal_trend_residual_robust_` 中间。
_TAIL_NOTE = re.compile(r"（(?:方法|口径|注|说明)[：:][^（）]*）[。]?\s*$")


def _leading_column(text: str) -> str:
    """结论文本的前缀列名（`temperature：月均振幅…` → `temperature`）。"""
    head = (text or "").split("：", 1)[0]
    return head if 0 < len(head) <= 24 and " " not in head else ""


def _preferred_columns(clause: str) -> tuple[str, ...]:
    hit: list[str] = []
    for word, cols in _COLUMN_ALIASES.items():
        if word in clause:
            hit.extend(cols)
    return tuple(dict.fromkeys(hit))


def _order_hits(clause: str, hits: Sequence[Any]) -> list[Any]:
    """把子句点到名的那一列排到前面；没点名时保持原顺序。"""
    prefer = _preferred_columns(clause)
    if not prefer:
        return list(hits)

    def rank(c: Any) -> int:
        col = _leading_column(getattr(c, "text", ""))
        return 0 if col and any(col.startswith(p) for p in prefer) else 1

    return sorted(hits, key=rank)


def _columns_of(hits: Sequence[Any]) -> list[str]:
    cols: list[str] = []
    for c in hits:
        col = _leading_column(getattr(c, "text", ""))
        if col and col not in cols:
            cols.append(col)
    return cols


def _first_sentence(text: str, limit: int = 110) -> str:
    body = (text or "").strip()
    # 只按句号断句：按分号断会把「…中位数 1.09；低于 0.8 的公司：XOM 0.38」的
    # 后半句（真正的问题答案）切掉。超长再按标点回退。
    cut = re.split(r"(?<=。)", body, maxsplit=1)[0].strip()
    cut = _TAIL_NOTE.sub("", cut).strip()
    if len(cut) <= limit:
        return cut
    head = cut[:limit]
    # 截断落在词中间（`方法：robust_seasonal_trend_residual_robust_`）非常难读，
    # 能退到最近的标点就退，退不动再硬截。
    for sep in ("，", "、", "；", "："):
        i = head.rfind(sep)
        if i >= limit - 30:
            return head[:i + 1] + "…"
    return head.rstrip() + "…"


def _test_summary(rows: Sequence[Any]) -> str:
    fams: dict[str, list[Any]] = {}
    for t in rows:
        fam = str(getattr(t, "test_id", "")).split(":")[0]
        fams.setdefault(fam, []).append(t)
    parts = []
    for fam, items in fams.items():
        # 优先读校正后的判定：原始 p 过线但 Holm 不成立的行，不能算「拒绝原假设」。
        rejected = sum(1 for t in items
                       if (getattr(t, "significant", None)
                           if getattr(t, "significant", None) is not None
                           else getattr(t, "reject_null", None)))
        label = _TEST_LABEL.get(fam, fam)
        null = _NULL_NAME.get(fam)
        piece = f"{label} {len(items)} 行、{rejected} 列拒绝原假设"
        if null:
            piece += f"（原假设：{null}）"
        parts.append(piece)
    if not parts:
        return ""
    first = rows[0]
    p = getattr(first, "p_value", None)
    example = (f"；例 {getattr(first, 'column', '—')} p={p:.4g}" if isinstance(p, (int, float))
               else "")
    return "第 7 节：" + "；".join(parts) + example


def _pick_tests(key: str, tests: Sequence[Any]) -> list[Any]:
    if key == "test":
        return list(tests)
    fams = _TEST_KEYS.get(key)
    if not fams:
        return []
    return [t for t in tests if str(getattr(t, "test_id", "")).split(":")[0] in fams]


def _quality_summary(quality: Any) -> str:
    issues = list(getattr(quality, "issues", None) or [])
    if issues:
        codes = sorted({i.code for i in issues})
        return f"第 2 节：检出 {len(issues)} 项质量问题（{ '、'.join(codes[:4]) }）"
    n_cols = len(getattr(quality, "missing_ratio", None) or {})
    return f"第 2 节：未检出质量问题（已检查 {n_cols} 个数值列）"


def resolve(needs: Iterable[Need],
            *,
            conclusions: Sequence[Any],
            tests: Sequence[Any],
            analyses: Sequence[str],
            not_supported: Sequence[str] = (),
            quality: Any = None,
            metrics: Sequence[Any] = (),
            scenario_metrics: Sequence[Any] = (),
            executed_tools: Optional[set[str]] = None,
            scene_id: Optional[str] = None,
            ) -> list[NeedAnswer]:
    """逐项判定「有没有回答」。

    顺序：**结论 → 场景关闭 → 质量节 → 检验表 → 场景指标 → 计划与工具 → 未执行**。

    结论优先于声明：场景可能把某项写进 `not_supported`，但如果报告里确实有这条结论，
    以实际产出为准——否则会出现「有结论却标不适用」的自相矛盾。
    反过来，计划里有不算执行过：agent 模式要看 `executed_tools`。
    """
    unsupported = set(not_supported or ())
    planned = set(analyses or ())
    out: list[NeedAnswer] = []

    for need in needs:
        term = _BY_KEY[need.key]
        hits = [c for c in conclusions if getattr(c, "category", "") in term.categories]
        if hits:
            ordered = _order_hits(need.clause, hits)
            first = ordered[0]
            ids = [c.conclusion_id for c in ordered]
            summary = _first_sentence(first.text)
            cols = _columns_of(ordered)
            # 多列各一条时要写明覆盖面：只摘第一列会让人以为「只查了 temperature」。
            if len(cols) >= 2:
                shown = "、".join(cols[:4]) + ("等" if len(cols) > 4 else "")
                summary = f"共 {len(ordered)} 条（{shown}）：{summary}"
            out.append(NeedAnswer(
                need=need, status="answered", summary=summary,
                conclusion_ids=ids, section="第 9 节"))
            continue

        if need.key in unsupported:
            reason = (_SCENE_UNSUPPORTED_REASON.get(scene_id or "", {}).get(need.key)
                      or _UNSUPPORTED_REASON.get(need.key, "该场景显式关闭此项"))
            # 状态列已经写了「不适用」，正文再重复一遍是噪音；这里只给原因与出处。
            out.append(NeedAnswer(need=need, status="unsupported",
                                  summary=f"{reason}（第 3 节 not_supported）",
                                  section="第 3 节"))
            continue

        # 数据质量节永远存在，不依赖计划：没传 quality 对象时也不能说「未执行」。
        if need.key == "quality":
            summary = (_quality_summary(quality) if quality is not None
                       else "第 2 节：数据质量报告")
            out.append(NeedAnswer(need=need, status="table", summary=summary,
                                  section="第 2 节"))
            continue

        rows = _pick_tests(need.key, tests)
        if rows:
            out.append(NeedAnswer(need=need, status="table",
                                  summary=_test_summary(rows), section="第 7 节"))
            continue

        # 场景自有指标（财务比率等）：这类项不在 plan.analyses 里，
        # 但只要有数值，就说明该项被算过，状态是「见表格」而不是「未执行」。
        if term.metric_prefixes:
            hit = [m for m in scenario_metrics
                   if str(getattr(m, "metric_id", "")).startswith(term.metric_prefixes)]
            if hit:
                out.append(NeedAnswer(
                    need=need, status="table",
                    summary=f"第 5 节场景指标表中有 {len(hit)} 项，正文无对应结论",
                    metric_ids=[m.metric_id for m in hit], section="第 5 节"))
                continue

        if need.key not in planned:
            out.append(NeedAnswer(
                need=need, status="not_run",
                summary=f"第 3 节：计划未包含 `{need.key}`，本次没有执行",
                section="第 3 节"))
            continue

        # 计划里有这一项，但 agent 模式可能根本没调用对应工具。
        # 这时写「样本不足」是错诊断——真实的理由是「没跑」。
        tool = _NEED_TOOL.get(need.key, _DEFAULT_TOOL)
        if executed_tools is not None and tool not in executed_tools:
            out.append(NeedAnswer(
                need=need, status="not_run",
                summary=f"第 3.1 节：计划有该项，但本次没有执行 `{tool}`",
                section="第 3.1 节"))
            continue

        hint = [m for m in metrics
                if any(h in str(getattr(m, "metric_id", "")) for h in term.metric_hints)]
        if hint:
            summary = f"已列入计划，但没有对应文字结论；{len(hint)} 项数值见第 5 节"
        else:
            summary = ("已列入计划，但既没有文字结论也没有可引用的数值——"
                       "样本长度或字段不足时会发生，见第 3 节")
        out.append(NeedAnswer(need=need, status="no_conclusion", summary=summary,
                              metric_ids=[m.metric_id for m in hint], section="第 5 节"))

    return out


def analyze(question: str, scene_id: str, **kwargs: Any) -> tuple[list[NeedAnswer], list[str]]:
    needs, unmatched = extract(question, scene_id)
    return resolve(needs, scene_id=scene_id, **kwargs), unmatched
