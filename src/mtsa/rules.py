# -*- coding: utf-8 -*-
"""判据注册表：把散在场景代码里的阈值变成带编号、可审计、可关闭的规则。

三条约束：

1. **规则只读指标，不自己算数。** 每条规则的 `metric` 指向一个已经写进
   `scenario_metrics` 的 `metric_id`；命中时给出的数值就是那个指标的值。
   规则里出现新的派生量，说明该量应该先成为一个指标，而不是在规则里现算。
2. **编号与版本是接口。** 报告引用 `FIN-R001`，评估按编号统计命中率。改阈值要同时
   改 `version`，否则历史报告的编号会指向另一套判据。
3. **关掉的规则也要留档。** `enabled=False` 必须写 `disabled_reason`。这张表的价值
   一半在「现在查什么」，另一半在「查过、为什么不查」——避免下一个人把死路再走一遍。

单指标、无复合条件是有意的限制：复合条件一旦放进规则，就很难回答「这个结论是怎么来的」。
需要复合判断时，先合成一个指标（如 `fin.receivables_gap` = 应收同比 − 收入同比）。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Sequence

# 注册表版本：任何规则的增删或阈值变更都要动这里，并写进 CHANGELOG。
REGISTRY_VERSION = "1.0"

_OPS = {
    "gt": lambda v, t: v > t,
    "ge": lambda v, t: v >= t,
    "lt": lambda v, t: v < t,
    "le": lambda v, t: v <= t,
    "abs_gt": lambda v, t: abs(v) > t,
}

_SEVERITY_RANK = {"high": 0, "medium": 1, "info": 2}
SEVERITY_TEXT = {"high": "高", "medium": "中", "info": "提示"}


@dataclass(frozen=True)
class Rule:
    rule_id: str
    name: str
    scene: str
    category: str
    severity: str                 # high / medium / info
    metric: str                   # 指标 ID，尾部 `*` 表示按实体展开
    op: str                       # gt / ge / lt / le / abs_gt
    threshold: float
    unit: str = "ratio"           # ratio / pct / money
    version: str = "1.0"
    enabled: bool = True
    rationale: str = ""           # 阈值为什么是这个数
    reference: str = ""           # 出处或依据
    disabled_reason: str = ""     # enabled=False 时必填

    def __post_init__(self) -> None:
        if self.op not in _OPS:
            raise ValueError(f"{self.rule_id}: 未知比较符 {self.op}")
        if self.severity not in _SEVERITY_RANK:
            raise ValueError(f"{self.rule_id}: 未知级别 {self.severity}")
        if not self.enabled and not self.disabled_reason:
            raise ValueError(f"{self.rule_id}: 关闭的规则必须写 disabled_reason")

    @property
    def fingerprint(self) -> str:
        """判据内容的指纹：改阈值、改比较符、改级别都会变。

        人工 `version` 靠人记得改——这个项目在计划缓存上已经吃过一次亏
        （`PLANNER_VERSION` 是常量，改提示词忘了改版本就静默复用旧计划）。
        指纹是自动的，用来判断「这份报告用的是不是同一套判据」。
        """
        raw = "|".join([self.rule_id, self.metric, self.op, repr(self.threshold),
                        self.severity, str(self.enabled)])
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]

    def as_dict(self) -> dict[str, Any]:
        return {"rule_id": self.rule_id, "name": self.name, "scene": self.scene,
                "category": self.category, "severity": self.severity,
                "metric": self.metric, "op": self.op, "threshold": self.threshold,
                "unit": self.unit, "version": self.version, "enabled": self.enabled,
                "fingerprint": self.fingerprint,
                "rationale": self.rationale, "reference": self.reference,
                "disabled_reason": self.disabled_reason}


@dataclass
class RuleHit:
    rule: Rule
    metric_id: str
    entity: str
    value: float

    @property
    def rule_id(self) -> str:
        return self.rule.rule_id

    @property
    def severity(self) -> str:
        return self.rule.severity

    def describe(self) -> str:
        op_text = {"gt": "高于", "ge": "不低于", "lt": "低于",
                   "le": "不高于", "abs_gt": "绝对值超过"}[self.rule.op]
        who = f"{self.entity} " if self.entity else ""
        return (f"{who}{self.rule.name}：{fmt_value(self.value, self.rule.unit)}，"
                f"{op_text}阈值 {fmt_value(self.rule.threshold, self.rule.unit)}"
                f"（{self.rule.rule_id}）")

    def as_dict(self) -> dict[str, Any]:
        return {"rule_id": self.rule_id, "name": self.rule.name,
                "category": self.rule.category, "severity": self.severity,
                "metric_id": self.metric_id, "entity": self.entity,
                "value": self.value, "threshold": self.rule.threshold,
                "op": self.rule.op, "unit": self.rule.unit,
                "version": self.rule.version, "fingerprint": self.rule.fingerprint,
                "message": self.describe()}


def fmt_value(v: Optional[float], unit: str) -> str:
    if v is None:
        return "—"
    if unit == "pct":
        return f"{v:.1%}"
    if unit == "money":
        return f"{v:,.0f}"
    return f"{v:.2f}"


# ---------------------------------------------------------------- 财务场景
# 阈值全部是经验线，不是行业校准值。每条都在 `rationale` 里写清来路，
# 避免读者把「0.80」当成会计准则。

FINANCIAL_RULES: tuple[Rule, ...] = (
    Rule("FIN-R001", "应收 TTM 增速显著高于收入增速", "financial", "红旗", "high",
         "fin.receivables_gap@*", "gt", 0.20, "pct", "1.1",
         rationale="TTM 平均应收对比 TTM 收入，避开单季末账期的抖动。阈值取 444 个"
                   "历史观测（6 家 × 74 个季度末）的 95 分位 20.4pp 并取整；"
                   "15pp 会命中 7.9% 的季度，过密。未按行业校准",
         reference="doc/改进记录.md #56"),
    Rule("FIN-R002", "经营现金流对净利润的覆盖偏弱", "financial", "红旗", "high",
         "fin.ocf_to_net_income@*", "lt", 0.80, "ratio", "1.0",
         rationale="OCF/净利润长期低于 0.8，说明利润没有转成现金；"
                   "单季波动大，本项用 TTM 口径",
         reference="doc/改进记录.md #51"),
    Rule("FIN-R003", "净利润为负", "financial", "红旗", "high",
         "fin.net_margin@*", "lt", 0.0, "pct", "1.0",
         rationale="TTM 净利率为负即亏损，不需要阈值",
         reference="—"),
    Rule("FIN-R004", "资产负债率偏高", "financial", "偿债能力", "medium",
         "fin.debt_to_assets@*", "gt", 0.80, "pct", "1.0",
         rationale="80% 是常见预警线；本场景已排除银行与保险，"
                   "否则该阈值不适用",
         reference="—"),
    Rule("FIN-R005", "流动比率低于 1", "financial", "偿债能力", "medium",
         "fin.current_ratio@*", "lt", 1.0, "ratio", "1.0",
         rationale="流动比率小于 1 表示流动资产不足以覆盖流动负债；"
                   "零售等行业常态偏低，需结合行业看",
         reference="—"),
    Rule("FIN-R006", "应计比率偏高", "financial", "盈利质量", "medium",
         "fin.accrual_ratio@*", "gt", 0.10, "pct", "1.0",
         rationale="应计利润占比高说明利润更多来自会计估计而非现金；"
                   "0.10 取自应计异象文献的量级，非本数据校准",
         reference="Sloan (1996) 应计异象的常用分档"),
    Rule("FIN-R007", "营业收入显著收缩", "financial", "成长性", "medium",
         "fin.revenue_yoy@*", "lt", -0.10, "pct", "1.0",
         rationale="TTM 收入同比下滑超过 10%，视为显著收缩；"
                   "未剔除并购与汇率",
         reference="—"),
    Rule("FIN-R008", "资本开支强度高", "financial", "提示", "info",
         "fin.capex_to_revenue@*", "gt", 0.15, "pct", "1.0",
         rationale="资本开支超过收入 15% 只说明重资产投入，不是好坏判断，"
                   "因此定为提示级",
         reference="—"),
)

DISABLED_RULES: tuple[Rule, ...] = (
    Rule("FIN-X001", "存货周转天数上升", "financial", "红旗", "medium",
         "fin.inventory_days@*", "gt", 90.0, "ratio", "1.0", enabled=False,
         disabled_reason="需要连续 8 季的营业成本与平均存货，且行业差异极大；"
                         "本场景未做行业分组，阈值无法设定",
         reference="doc/GitHub对标调研.md §3.1"),
    Rule("FIN-X002", "应收账款周转天数超过 90 天", "financial", "红旗", "medium",
         "fin.receivable_days@*", "gt", 90.0, "ratio", "1.0", enabled=False,
         disabled_reason="与 X001 同因：行业账期差异大；且应收含票据与关联方时口径不一",
         reference="doc/GitHub对标调研.md §3.1"),
    Rule("FIN-X003", "审计意见为非标", "financial", "红旗", "high",
         "fin.audit_opinion@*", "gt", 0.0, "ratio", "1.0", enabled=False,
         disabled_reason="Alpha Vantage 的三张表不含审计意见字段；接 XBRL 原文前无法判定",
         reference="—"),
    Rule("FIN-X004", "商誉占净资产比例过高", "financial", "红旗", "medium",
         "fin.goodwill_to_equity@*", "gt", 0.30, "pct", "1.0", enabled=False,
         disabled_reason="数据源不单独提供商誉；合成夹具也没有该字段",
         reference="—"),
)

REGISTRY: tuple[Rule, ...] = FINANCIAL_RULES + DISABLED_RULES

_BY_ID = {r.rule_id: r for r in REGISTRY}


def rules_for(scene: str, include_disabled: bool = False) -> list[Rule]:
    return [r for r in REGISTRY
            if r.scene == scene and (include_disabled or r.enabled)]


def get(rule_id: str) -> Rule:
    return _BY_ID[rule_id]


def evaluate_detailed(scene: str,
                      metrics: Sequence[Any],
                      rules: Optional[Iterable[Rule]] = None
                      ) -> tuple[list[RuleHit], list[dict[str, str]]]:
    """返回（命中列表, 未能评估的规则）。

    「未能评估」与「没命中」是两回事：前者是这条判据连指标都没有（实体季度不足、
    字段缺失），后者是算出来没超过阈值。报告若把两者都写成「已执行」，读者会以为
    这条线查过了——实际是没查成。
    """
    if rules is None:
        rules = rules_for(scene)
    hits: list[RuleHit] = []
    skipped: list[dict[str, str]] = []
    for rule in rules:
        if not rule.enabled or rule.scene != scene:
            continue
        probe = _OPS[rule.op]
        matched = 0
        for row in metrics:
            mid = str(getattr(row, "metric_id", ""))
            if not _match(mid, rule.metric):
                continue
            value = getattr(row, "value", None)
            if value is None:
                continue
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
            matched += 1
            if probe(value, rule.threshold):
                # 实体优先取 group；没有 group 时退回指标名里 `@` 后面的部分，
                # 否则报告表格的「对象」列会空着，读者不知道是哪个公司命中。
                entity = str(getattr(row, "group", "") or "")
                if not entity and "@" in mid:
                    entity = mid.rsplit("@", 1)[-1]
                hits.append(RuleHit(rule=rule, metric_id=mid, entity=entity, value=value))
        if matched == 0:
            skipped.append({"rule_id": rule.rule_id, "name": rule.name,
                            "metric": rule.metric,
                            "reason": "本次结果里没有匹配该判据的指标（实体期数不足或字段缺失）"})
    hits.sort(key=lambda h: (_SEVERITY_RANK.get(h.severity, 9), h.rule_id, h.entity))
    return hits, skipped


def evaluate(scene: str,
             metrics: Sequence[Any],
             rules: Optional[Iterable[Rule]] = None) -> list[RuleHit]:
    """只要命中列表的旧接口；需要知道「哪些判据没评估成」时用 `evaluate_detailed`。"""
    return evaluate_detailed(scene, metrics, rules)[0]


def _match(metric_id: str, pattern: str) -> bool:
    if pattern.endswith("*"):
        return metric_id.startswith(pattern[:-1])
    return metric_id == pattern


def snapshot(scene: Optional[str] = None) -> dict[str, Any]:
    """注册表快照：给文档、测试与 `result.json` 用。"""
    rows = [r.as_dict() for r in REGISTRY if scene is None or r.scene == scene]
    return {"version": REGISTRY_VERSION,
            "enabled": sum(1 for r in rows if r["enabled"]),
            "disabled": sum(1 for r in rows if not r["enabled"]),
            "rules": rows}
