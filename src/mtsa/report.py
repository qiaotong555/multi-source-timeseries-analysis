# -*- coding: utf-8 -*-
"""报告生成：把质量、计划、指标、检验、异常、图表与结论汇总为可复现报告。

每条结论必须绑定 evidence；未绑定证据的结论计数返回给调用方用于校验。
"""
from __future__ import annotations

import csv
import math
import os
from typing import Optional

import pandas as pd

from .models import Artifact, Conclusion, Evidence
from .anomaly import (EXTREME_MIN_POINTS, EXTREME_QUANTILE, MIN_ANOMALY_POINTS,
                      anomaly_window_len, change_point_min_len, examined_series,
                      extreme_examined)
from .quality import LEVEL_SHIFT_MIN_POINTS, ROBUST_Z_THRESHOLD
from . import rules as rules_mod
from .needs import STATUS_TEXT
from .scenarios.base import ScenarioContext
from .verify import evidence_coverage

MAX_TABLE_ROWS = 120
# 质量表逐段列出区间（最多与 runs 的上限一致）；结论里只取前 3 段。
MAX_RUNS_IN_TABLE = 20

# 财务核心比率（P1）：8 条启用规则直接消费的 8 个指标 + 毛利率、营业利润率、ROE、ROA、周转率。
# 场景指标明细表按行截断时，用「比率 × 公司」矩阵把这 13 个比率对全部公司列全。
_FIN_CORE_RATIOS = (
    "fin.gross_margin", "fin.operating_margin", "fin.net_margin", "fin.roe", "fin.roa",
    "fin.asset_turnover", "fin.current_ratio", "fin.debt_to_assets",
    "fin.ocf_to_net_income", "fin.accrual_ratio", "fin.receivables_gap",
    "fin.capex_to_revenue", "fin.revenue_yoy",
)


def _append_ratio_matrix(lines: list[str], scenario) -> None:
    """场景指标超过 MAX_TABLE_ROWS 时，补一张「核心比率 × 公司」矩阵。

    明细表按 `scenario_metrics` 行序（公司在前）截断，12 家公司 324 行只能列出前 4 家；
    核心比率对每家都重要，单独列全。数值与 `scenario_metrics.csv` 同源，不重算。
    """
    rows = [r for r in scenario if "@" in str(r.metric_id)]
    entities: list[str] = []
    for r in rows:
        if (r.group or "—") not in entities:
            entities.append(r.group or "—")
    if len(entities) < 2:
        return
    by_base: dict[str, dict[str, object]] = {}
    name: dict[str, str] = {}
    for r in rows:
        base = str(r.metric_id).split("@", 1)[0]
        if base in _FIN_CORE_RATIOS and r.value is not None:
            by_base.setdefault(base, {})[r.group or "—"] = r
            name[base] = r.name
    picked = [b for b in _FIN_CORE_RATIOS if b in by_base]
    if not picked:
        return
    body = [[f"{name[b]}（{b}）"] + [_fmt(by_base[b][e].value) if e in by_base[b] else "—"
                                    for e in entities] for b in picked]
    lines.append("### 核心比率一览（全部公司）")
    lines.append("")
    lines.append(_md_table(["比率"] + entities, body))
    lines.append("")
    lines.append(f"> 上表明细按行序截断，覆盖不到全部 {len(entities)} 家公司；本表把规则直接消费的"
                 f" 8 个比率与毛利率、营业利润率、ROE、ROA、周转率共 {len(picked)} 项按公司全部列出，"
                 "数值与 `scenario_metrics.csv` 一致。金额类指标（营业收入、净利润等）见该 CSV。")
    lines.append("")


def _fmt(v, nd: int = 6) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        # Agent 工具会跑完整检验集，个别列样本不足时统计量为 NaN/inf。
        # 这里必须显式落成「—」，否则 int(nan) 会让整张报告在收尾层崩掉。
        if not math.isfinite(v):
            return "—"
        if v == int(v) and abs(v) < 1e12:
            return f"{v:.0f}"
        return f"{v:.{nd}g}"
    return str(v)


_STATE_CN = {"ok": "已执行", "skipped": "跳过", "failed": "失败", "not_run": "未执行"}


def _budget_label(budget: dict) -> str:
    """报告里的 token 预算一行：几种状态必须能一眼区分。"""
    if not budget or not budget.get("enforced"):
        used = budget.get("used")
        return "未设限" + (f"（已用 {used}）" if used else "")
    limit = budget.get("limit")
    if budget.get("unavailable"):
        return f"上限 {limit}；服务端未返回 usage，未生效"
    text = f"{budget.get('used') or 0} / {limit}"
    if not budget.get("exhausted"):
        return text
    pre = budget.get("precheck") or {}
    if pre.get("blocked"):
        return text + f"（调用前拦截：下次约需 {pre.get('reserve')}）"
    return text + "（已用尽）"


def _cost_label(cost: dict) -> str:
    """报告里的成本一行。金额一律标「估算」，并写出 token 分项依据。"""
    total = cost.get("total")
    if total is None:
        return "—"
    tokens = cost.get("tokens") or {}
    price = cost.get("price") or {}
    text = (f"{cost.get('currency') or ''} {total:.6f}（估算；输入 {tokens.get('prompt', 0)} / "
            f"缓存 {tokens.get('cached', 0)} / 输出 {tokens.get('completion', 0)} token）")
    text += f"；价目表 {price.get('model') or '未标注模型'} / {price.get('tier') or '未标注档位'}"
    if cost.get("model_match") is False:
        text += "；注意：价目表模型与实际调用模型不一致，金额可能有偏差"
    budget = cost.get("budget") or {}
    if budget.get("exceeded"):
        text += (f"；超出预算：上限 {budget.get('limit')} {cost.get('currency') or ''}，"
                 f"超出 {budget.get('over_by')}（只标记，未中止）")
    return text


def _issue_range_cell(issue: object) -> str:
    """质量表「区间」列：有 runs 时给前几段，否则退回 start~end。"""
    runs = getattr(issue, "runs", None) or []
    if runs:
        parts = []
        for r in runs[:MAX_RUNS_IN_TABLE]:
            a = r.get("start") or "—"
            b = r.get("end") or "—"
            who = f" [分组 {r['group']}]" if r.get("group") else ""
            body = a if a == b else f"{a}~{b}"
            parts.append(f"{body}（{r.get('count')} 点）{who}")
        total = getattr(issue, "run_count", 0) or len(runs)
        if total > len(runs[:MAX_RUNS_IN_TABLE]):
            parts.append(f"共 {total} 段")
        return "；".join(parts)
    start = getattr(issue, "start", None)
    if start:
        end = getattr(issue, "end", None)
        return f"{start}~{end}" if end and end != start else str(start)
    return "—"


def _extreme_longest(item: dict) -> str:
    runs = item.get("runs") or []
    if not runs:
        return "—"
    r = max(runs, key=lambda x: x.get("count") or 0)
    a, b = r.get("start"), r.get("end")
    body = a if a == b else f"{a}~{b}"
    return f"{body}（{r.get('count')} 点）"


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    # 单元格里的竖线会被当成列分隔符，把整张表冲成多一列（实测：
    # `稳健 |Z| > 5.0` 让数据质量表从 7 列变 9 列）。统一转义，别指望调用方记得。
    def _cell(v: object) -> str:
        # 竖线变列分隔符、换行把一行拆成两行——两者都会让表结构崩掉。
        # 统一在出口处理，调用方不必记得转义（数据说明是自由文本，尤其容易带这两样）。
        return str(v).replace("|", "\\|").replace("\r", "").replace("\n", " ")

    out = ["| " + " | ".join(_cell(h) for h in headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(_cell(c) for c in r) + " |")
    return "\n".join(out)


class _Sources:
    """正文内联来源编号：同一目标只发一个 `S#`，多条结论文中复用。

    为什么不逐句解析数字再匹配指标：派生值（差值、占比、倍数）在指标表里没有同名记录，
    自动匹配会把它们标到错误的来源上。按「一条结论 = 一组来源」标注，是可核对的下界。
    """

    def __init__(self) -> None:
        self._map: dict[tuple, str] = {}
        self.rows: list[list[str]] = []

    def add(self, kind: str, key: tuple, label: str) -> str:
        if key in self._map:
            return self._map[key]
        sid = f"S{len(self.rows) + 1}"
        self._map[key] = sid
        self.rows.append([sid, kind, label])
        return sid


def _brief(ids: list[str], limit: int = 3) -> str:
    head = "、".join(f"`{i}`" for i in ids[:limit])
    return f"{head} 等 {len(ids)} 项" if len(ids) > limit else head


def _op_value(v):
    """清洗操作里的长列表压成一行：`target_columns` 有 30 项，原样铺开没人读。"""
    if isinstance(v, (list, tuple)):
        head = ", ".join(str(x) for x in v[:3])
        return f"[{head} 等 {len(v)} 项]" if len(v) > 3 else f"[{head}]"
    text = str(v)
    return text if len(text) <= 120 else text[:117] + "…"


def _clean_rows_label(ctx: ScenarioContext, frame) -> str:
    """多实体透视后 `len(frame)` 是时间点并集，不是行数——直接写「清洗后行数」
    会让人以为丢了数据（486 → 162，而丢弃行数是 0）。"""
    n = len(frame)
    if not ctx.plan.group_column:
        return str(n)
    per = 0
    for col in frame.columns:
        try:
            per = max(per, int(frame[col].notna().sum()))
        except (TypeError, ValueError):
            continue
    if per and per != n:
        return f"{n} 个时间点（每家实体约 {per} 期，时间轴取并集）"
    return f"{n} 个时间点"


def render_needs_section(answers: list, unmatched: list[str]) -> list[str]:
    """首屏「直接回答」：逐条列出问题里的需求项、状态与结论出处。

    这一节不产生任何新数值——回答列只摘录第 9 节已有结论的句子，或指出第 2/5/7 节的位置。
    没有需求项时也不空着：明确说明「本问题没有可识别的分析项」，避免读者以为漏了。
    """
    lines: list[str] = ["## 直接回答", ""]
    if not answers:
        lines.append("本问题没有可识别的具体分析项（属于开放式提问），已按场景默认计划执行。"
                     "实际执行了什么见第 3 节，全部结论见第 9 节。")
        lines.append("")
        return lines

    rows: list[list[str]] = []
    for i, a in enumerate(answers, 1):
        need = a.need
        answer = a.summary
        if a.status == "answered" and a.conclusion_ids:
            # 多列各一条结论时，把「共几条」写出来；只给首个编号会让人以为只有一条。
            ids = a.conclusion_ids
            ref = ids[0] if len(ids) == 1 else f"{ids[0]} 等 {len(ids)} 条"
            answer = f"{answer}（{ref}）"
        rows.append([str(i), need.clause, need.label, STATUS_TEXT[a.status], answer])
    lines.append(_md_table(["#", "问题中的子句", "需求", "状态", "回答"], rows))
    lines.append("")
    lines.append("> `状态` 只说明「问题有没有被回答」，不代表「有没有发现问题」——"
                 "`已回答` 的结论也可能是「未检出异常」。`见表格` = 结论在指标/检验表里，"
                 "正文没有对应段落；`未执行` = 计划里没有这一项；`不适用` = 该场景显式关闭此项。"
                 "逐项数值与出处见第 5、7、9 节。")
    lines.append("")
    lines.append("> 需求项由问题中的关键词按固定词表抽取（`src/mtsa/needs.py`），不经过模型；"
                 "同一个问题每次得到同一份清单。")
    lines.append("")

    if unmatched:
        shown = "、".join(f"`{c}`" for c in unmatched[:5])
        more = f"等 {len(unmatched)} 处" if len(unmatched) > 5 else ""
        lines.append(f"> 另有 {shown}{more}没有映射到分析项，上面的表不覆盖这些子句。"
                     "相关线索见第 9 节；需要单独分析时可用 `--explore`。")
        lines.append("")
    return lines


def _append_review(lines: list[str], review: dict) -> None:
    """复核清单：五项检查逐项给「查了几条、发现几条」。

    error 级问题必须逐条列出（它们意味着结论与证据矛盾），warn 只给计数——
    否则报告会被一堆「重复措辞」的提示淹掉，真正要看的错误反而看不见。
    """
    checks = review.get("checks") or []
    if not checks:
        return
    lines.append("### 结论复核")
    lines.append("")
    lines.append(_md_table(
        ["检查", "级别", "范围", "发现"],
        [[c.get("title", c.get("id")), c.get("severity"),
          str(c.get("checked", "—")), str(len(c.get("findings") or []))] for c in checks],
    ))
    lines.append("")
    errors = [f for c in checks for f in (c.get("findings") or [])
              if f.get("severity") == "error"]
    warns = sum(len(c.get("findings") or []) for c in checks) - len(errors)
    if errors:
        lines.append("**复核发现的错误**（结论与证据矛盾）：")
        lines.append("")
        for f in errors[:10]:
            lines.append(f"- `{f.get('conclusion_id')}` {f.get('detail')}")
        if len(errors) > 10:
            lines.append(f"- 另有 {len(errors) - 10} 条，见 `result.data.review.checks`")
        lines.append("")
    state = "通过" if review.get("passed") else "未通过"
    lines.append(f"> **复核{state}**：错误 {review.get('errors', 0)} 条、提示 {warns} 条。"
                 "本清单只读：不改结论、不改数值；错误意味着结论与它引用的证据不一致。")
    lines.append("")


def _append_rule_hits(lines: list[str], ctx: ScenarioContext) -> None:
    """判据表：把「跑了哪些规则、命中什么」摆在结论前面。

    零命中时也要写「已执行 N 条」——否则读者无法区分「查过、没命中」与「没查」。
    """
    active = rules_mod.rules_for(ctx.plan.scene_id)
    if not active:
        return
    all_rules = rules_mod.rules_for(ctx.plan.scene_id, include_disabled=True)
    off = len(all_rules) - len(active)
    hits = list(getattr(ctx, "rule_hits", []) or [])
    lines.append(f"### 判据命中（注册表 v{rules_mod.REGISTRY_VERSION}）")
    lines.append("")
    if hits:
        rows = [[h.rule_id, rules_mod.SEVERITY_TEXT.get(h.severity, h.severity),
                 h.entity or "—", rules_mod.fmt_value(h.value, h.rule.unit),
                 rules_mod.fmt_value(h.rule.threshold, h.rule.unit), h.rule.name]
                for h in hits]
        lines.append(_md_table(["规则", "级别", "对象", "命中值", "阈值", "判据"], rows))
        lines.append("")
    skipped = list(getattr(ctx, "rule_skipped", []) or [])
    evaluated = len(active) - len(skipped)
    lines.append(f"已执行 {evaluated} 条启用的判据，命中 {len(hits)} 条"
                 + (f"；另有 {off} 条显式关闭（原因见 `doc/判据注册表.md`）。" if off else "。"))
    if skipped:
        detail = "、".join(f"{s['rule_id']}（{s['metric']}）" for s in skipped)
        lines.append("")
        lines.append(f"> **{len(skipped)} 条判据未能评估**：{detail}——本次结果里没有可比的指标值，"
                     "不等于未命中。")
    lines.append("")
    lines.append("> 判据只根据已落盘指标判断真假，不自己算数；阈值是经验线，未按行业校准，"
                 "命中只作核查线索。")
    lines.append("")


def _append_ratio_baseline(lines: list[str], scenario, has_industry: bool = False) -> None:
    """比率同比表（W4）：指标为行、公司为列，只列有优劣方向的比率。

    单元格写「改善 +0.0121」而不是只写数字：资产负债率与应计比率是低者优，
    只给正负号会被读反。基准与 `scenario_metrics` 行里的 `baseline` 同源，
    不在这里重算。
    """
    rows = [r for r in scenario if getattr(r, "direction", None)
            and getattr(r, "baseline", None) is not None]
    if not rows:
        return
    # 指标顺序按 `scenario_metrics` 的原始顺序，读起来与上一张表一致。
    order: list[str] = []
    for r in rows:
        base = r.metric_id.split("@", 1)[0]
        if base not in order:
            order.append(base)
    entities: list[str] = []
    for r in rows:
        if (r.group or "") not in entities:
            entities.append(r.group or "—")
    name_of = {r.metric_id.split("@", 1)[0]: r.name for r in rows}
    improved = sum(1 for r in rows if r.beats_baseline)
    lines.append("### 比率同比（基准＝上年同期）")
    lines.append("")
    if len(entities) > 12:
        # 公司数多时（EDGAR 47 家）逐公司矩阵每行是一百多列，Markdown 里读不了；
        # 改给按比率的汇总，逐公司明细在 scenario_metrics.csv（value / baseline /
        # beats_baseline / baseline_delta 四列与指标行同源）。
        per: dict[str, list[bool]] = {}
        for r in rows:
            per.setdefault(r.metric_id.split("@", 1)[0], []).append(bool(r.beats_baseline))
        body = [[f"{name_of[b]}（{b}）", str(len(per[b])), str(sum(per[b])),
                 str(len(per[b]) - sum(per[b]))] for b in order]
        lines.append(f"公司数 {len(entities)} > 12：不逐公司展开矩阵，按比率汇总如下；"
                     "逐公司的取值、基准与改善/恶化见 `scenario_metrics.csv`。")
        lines.append("")
        lines.append(_md_table(["指标", "有基准公司数", "改善", "恶化"], body))
        lines.append("")
    else:
        cell: dict[tuple[str, str], str] = {}
        for r in rows:
            base = r.metric_id.split("@", 1)[0]
            verdict = "改善" if r.beats_baseline else "恶化"
            delta = r.baseline_delta
            cell[(base, r.group or "—")] = f"{verdict} {delta:+.4f}" if delta is not None else verdict
        body = [[f"{name_of[b]}（{b}）"] + [cell.get((b, e), "—") for e in entities]
                for b in order]
        lines.append(_md_table(["指标"] + entities, body))
        lines.append("")
    lines.append(f"有方向的 {len(rows)} 项比率中，{improved} 项较上年同期改善、"
                 f"{len(rows) - improved} 项恶化。")
    lines.append("")
    if has_industry:
        lines.append("> 基准是**同一公式用截至上年同期的数据重算**，衡量的是公司自身的变化，"
                     "不是行业对比（样本内同行中位数见「行业对比（同行中位数）」一节）。改善/恶化只表示方向（利润率、"
                     "ROE、周转、现金覆盖高者优；资产负债率、应计比率低者优），**不表示幅度显著**；"
                     "未给方向的比率（权益乘数、资本开支强度、增速类）不参与判定，"
                     "其基准值见 `scenario_metrics.csv` 的 `baseline` 列。")
    else:
        lines.append("> 基准是**同一公式用截至上年同期的数据重算**，不是行业中位数——"
                     "本项目没有同业数据。改善/恶化只表示方向（利润率、ROE、周转、现金覆盖"
                     "高者优；资产负债率、应计比率低者优），**不表示幅度显著**；"
                     "未给方向的比率（权益乘数、资本开支强度、增速类）不参与判定，"
                     "其基准值见 `scenario_metrics.csv` 的 `baseline` 列。")
    lines.append("")


def _append_industry(lines: list[str], scenario, industry) -> None:
    """行业对比（#75）：样本内同行中位数。

    只读已落盘的 `fin.industry_median.*` 指标行与 `data.industry`（拒绝原因、组规模），
    不在报告里重算中位数。未达标组不出现数字：低于 20 家时给「中位数」本身就是误导。
    """
    if not industry:
        return
    med = [r for r in scenario
           if str(r.metric_id).startswith("fin.industry_median.") and r.value is not None]
    groups = list(industry.get("groups") or [])
    eligible = [g for g in groups if g.get("eligible")]
    refused = [g for g in groups if not g.get("eligible")]
    lines.append("### 行业对比（同行中位数）")
    lines.append("")
    caveats = [(g["sic"], c) for g in groups for c in (g.get("data_caveats") or [])]
    if not med:
        lines.append("未计算同行中位数：没有任何 SIC 组同时满足「组内公司数 ≥20 且该比率有效值 ≥20」。"
                     + ("样本不足：" + "；".join(
                         f"SIC {g['sic']}（{g['n_companies']} 家）" for g in refused) + "。" if refused else ""))
        lines.append("")
        # 未计算中位数也要列数据 caveat：样本构成是事实，与够不够格算中位数无关。
        if caveats:
            lines.append("> **数据可信度**：")
            for sic, text in caveats:
                lines.append(f"> - SIC {sic}：{text}。")
            lines.append("")
        return
    by_ratio: dict[str, dict[str, object]] = {}
    names: dict[str, str] = {}
    order: list[str] = []
    for r in med:
        base = str(r.metric_id).split("@", 1)[0]                 # fin.industry_median.<ratio>
        key = base.split(".", 2)[-1]
        sic = str(r.metric_id).rsplit("@", 1)[-1]
        if key not in names:
            names[key] = str(r.name).split("·SIC", 1)[0]
            order.append(key)
        by_ratio.setdefault(key, {})[sic] = r
    headers = ["指标"] + [f"SIC {g['sic']}（{g['n_companies']} 家）" for g in eligible]
    body = []
    for key in order:
        cells = [names[key]]
        for g in eligible:
            r = by_ratio.get(key, {}).get(g["sic"])
            if r is None:
                cells.append("—（有效样本 <20）")
            else:
                n_valid = ((g.get("medians") or {}).get(key) or {}).get("n")
                cells.append(f"{_fmt(r.value)}（n={n_valid}）")
        body.append(cells)
    lines.append(_md_table(headers, body))
    lines.append("")
    if refused:
        lines.append("低于 20 家门槛、**不计算**同行中位数：" + "；".join(
            f"SIC {g['sic']} {g.get('sic_description') or ''}（{g['n_companies']} 家）"
            for g in refused) + "。")
        lines.append("")
    ratio_names = industry.get("ratio_names") or {}
    thin = [f"SIC {g['sic']} {ratio_names.get(key, key)}（{(g.get('ratio_notes') or {}).get(key)}）"
            for g in eligible for key in (g.get("ratio_notes") or {})]
    if thin:
        lines.append("达标组内有效样本不足 20 的比率不计算：" + "；".join(thin) + "。")
        lines.append("")
    if industry.get("unmapped_symbols"):
        lines.append(f"> {len(industry['unmapped_symbols'])} 家公司未映射 SIC、未参与分组："
                     + "、".join(industry["unmapped_symbols"][:12])
                     + ("…" if len(industry["unmapped_symbols"]) > 12 else "") + "。")
        lines.append("")
    lines.append("> **样本内同行中位数**：样本是预选的大公司子集，**不是全行业分位**；"
                 "每家公司取各自最新 TTM、财季末不同（不是同一时点截面）；"
                 "组内公司数 ≥20 且该比率有效值 ≥20 才计算，未达标组不给数字。"
                 "比率为小数（`0.2760` = 27.60%）。")
    lines.append("")
    # 数据可信度 caveat（#76 ③）：负权益公司仍计入中位数，必须让读者看到。
    if caveats:
        lines.append("> **数据可信度**：")
        for sic, text in caveats:
            lines.append(f"> - SIC {sic}：{text}。")
        lines.append("")


def _append_attribution(lines: list[str], scenario) -> None:
    """ROE 与净利润的变化归因（W5）。只读已落盘指标，不在报告里重算效应。

    两张表分开是因为单位不同：ROE 的效应是小数，净利润的效应是百万美元。
    残差列单独给出，读者不必相信「合计等于变化」，可以自己看它是不是 0。
    """
    def by_suffix(prefix):
        return {r.group: r for r in scenario
                if str(r.metric_id).startswith(prefix) and r.value is not None}

    roe_delta = by_suffix("fin.roe_delta@")
    roe = {k: by_suffix(f"fin.roe_attr_{k}@") for k in ("margin", "turnover", "leverage")}
    roe_res = by_suffix("fin.roe_attr_residual@")
    ni_delta = by_suffix("fin.ni_delta@")
    ni = {k: by_suffix(f"fin.ni_attr_{k}@") for k in ("revenue", "margin")}
    ni_res = by_suffix("fin.ni_attr_residual@")
    if not roe_delta and not ni_delta:
        return

    labels = {"margin": "净利率", "turnover": "周转", "leverage": "杠杆"}
    lines.append("### 变化归因（同比）")
    lines.append("")

    roe_ents = [g for g in roe_delta if all(g in roe[k] for k in labels)]
    if roe_ents:
        body = []
        for g in roe_ents:
            eff = {k: roe[k][g].value for k in labels}
            dom = max(eff, key=lambda k: abs(eff[k]))
            body.append([g or "—", f"{roe_delta[g].value:+.4f}",
                         f"{eff['margin']:+.4f}", f"{eff['turnover']:+.4f}",
                         f"{eff['leverage']:+.4f}",
                         f"{roe_res[g].value:.1e}" if g in roe_res else "—",
                         labels[dom]])
        lines.append(_md_table(["公司", "ROE 变化", "净利率效应", "周转效应",
                                "杠杆效应", "残差", "主导项"], body))
        lines.append("")

    ni_ents = [g for g in ni_delta if all(g in ni[k] for k in ("revenue", "margin"))]
    if ni_ents:
        body = []
        for g in ni_ents:
            body.append([g or "—", f"{ni_delta[g].value:+,.0f}",
                         f"{ni['revenue'][g].value:+,.0f}",
                         f"{ni['margin'][g].value:+,.0f}",
                         f"{ni_res[g].value:.1e}" if g in ni_res else "—"])
        lines.append(_md_table(["公司", "净利润变化", "收入效应", "净利率效应",
                                "残差"], body))
        lines.append("")

    if roe_ents or ni_ents:
        lines.append("> 归因是**恒等分解，不是因果**：它回答「变化由哪几项算术上组成」，"
                     "不回答「为什么」。顺序固定为 ROE 的「净利率→周转→杠杆」与净利润的"
                     "「收入→净利率」；换顺序各项数值会变、合计不变。残差为 0 说明分解没有漏项。"
                     "ROE 效应为小数，净利润效应单位为百万美元；净资产为负时杠杆效应无经济含义。")
        lines.append("")


def render_report(
    ctx: ScenarioContext,
    artifacts: list[Artifact],
    conclusions: list[Conclusion],
    evidences: list[Evidence],
    quality: object,
    profile: object,
    dataset_info: dict,
    outdir: str,
    warnings: Optional[list[str]] = None,
    agent: Optional[dict] = None,
    explore: Optional[dict] = None,
    need_answers: Optional[list] = None,
    need_unmatched: Optional[list[str]] = None,
    review: Optional[dict] = None,
) -> Artifact:
    if ctx.plan.parameters.get("question_focus") and not ctx.forecast:
        from .focused_report import render_focused_report
        return render_focused_report(ctx, artifacts, conclusions, evidences, quality,
                                     dataset_info, outdir, warnings, agent,
                                     need_answers=need_answers, need_unmatched=need_unmatched,
                                     review=review)
    os.makedirs(outdir, exist_ok=True)
    lines: list[str] = []
    frame = ctx.clean.frame

    lines.append("# 多源时序数据量化分析报告")
    lines.append("")
    lines.append(f"- `task_id`: `{dataset_info.get('task_id')}`")
    lines.append(f"- `run_id`: `{dataset_info.get('run_id')}`")
    lines.append(f"- 场景：`{ctx.plan.scene_id}`（置信度 {ctx.plan.scene_confidence:.3f}）")
    lines.append(f"- 分析问题：{ctx.plan.question}")
    lines.append(f"- 生成时间：{dataset_info.get('created_at')}")
    lines.append("")

    # 0) 首屏：按问题子句逐条回答。放在数据与计划之前——读者先要知道「问的答了没有」。
    if need_answers is not None:
        lines.extend(render_needs_section(need_answers, need_unmatched or []))

    # 1) 数据集
    lines.append("## 1. 数据集")
    lines.append("")
    info_rows = [["输入路径", dataset_info.get("input_path", "—")],
                 ["文件 SHA1", dataset_info.get("file_hash", "—")],
                 ["原始行数", str(dataset_info.get("row_count", "—"))],
                 ["清洗后行数", _clean_rows_label(ctx, frame)],
                 ["时间范围", f"{frame.index.min()} ~ {frame.index.max()}" if len(frame) else "—"],
                 ["目标列", "、".join(ctx.plan.target_columns)],
                 ["分组列", ctx.plan.group_column or "—"],
                 ["运行模式", dataset_info.get("mode", "pipeline")]]
    # 数据说明只原样转述，不做解读——它不是分析结论，是调用方的交代。
    if dataset_info.get("dataset_note"):
        info_rows.append(["数据说明", dataset_info["dataset_note"]])
    lines.append(_md_table(["项目", "取值"], info_rows))
    lines.append("")
    if dataset_info.get("weather_web"):
        from .weather_web import render_markdown
        lines += render_markdown(dataset_info["weather_web"])

    # 2) 数据质量
    lines.append("## 2. 数据质量报告")
    lines.append("")
    issues = getattr(quality, "issues", [])
    if issues:
        rows = [[i.code, i.severity, i.column or "—", i.group or "—",
                 str(i.count), _issue_range_cell(i), i.detail] for i in issues]
        lines.append(_md_table(["问题代码", "级别", "列", "分组", "数量", "区间", "说明"],
                               rows[:MAX_TABLE_ROWS]))
        if len(rows) > MAX_TABLE_ROWS:
            lines.append("")
            lines.append(f"> 仅列出前 {MAX_TABLE_ROWS} 条，完整清单见 `result.json`。")
    else:
        # 参与了逐列检查的数值列数：`check_quality` 对每列都写了 missing_ratio，
        # 比 profile.numeric_columns 更贴近「实际查了几列」。
        n_cols = len(getattr(quality, "missing_ratio", None)
                     or getattr(profile, "numeric_columns", None) or {})
        lines.append(
            f"未检出数据质量问题（已检查 {n_cols} 个数值列的缺失率与连续缺失段、空列、"
            f"时间轴重复/乱序/解析率、采样缺口、稳健 |Z| > {ROBUST_Z_THRESHOLD:g} 的异常候选、"
            f"分组内水平跳变与疑似单位变化）。")
        lines.append("")
        lines.append(f"> 检查范围之外仍需业务确认：非数值列只查时间轴；有效点少于 "
                     f"{LEVEL_SHIFT_MIN_POINTS} 的序列不做水平跳变/单位变化检测；"
                     f"传感器漂移、量程越界、跨列一致性不在检查项内。")
    lines.append("")

    # 财务数据上的「水平跳变 / 疑似单位变化」多为真实增长，必须说明，
    # 否则读者会把 NVDA 的 6 倍增长当成单位错误。
    if ctx.plan.scene_id == "financial" and issues:
        codes = {getattr(i, "code", "") for i in issues}
        if codes & {"LEVEL_SHIFT", "POSSIBLE_UNIT_CHANGE"}:
            lines.append("> 财务数据上的 `LEVEL_SHIFT` / `POSSIBLE_UNIT_CHANGE` 多为**真实增长**："
                         "NVDA 2023–2024 年收入放大 6 倍，会被判成「疑似单位变化」。"
                         "这些提示不参与比率计算，也不进入结论。")
            lines.append("")

    # 3) 分析计划
    lines.append("## 3. 分析计划")
    lines.append("")
    lines.append(_md_table(
        ["项目", "取值"],
        [["计划分析项（基底）" if agent else "分析项", "、".join(ctx.plan.analyses)],
         ["重采样规则", ctx.plan.resample_rule or "不做重采样"],
         ["关键参数", "、".join(f"{k}={v}" for k, v in ctx.plan.parameters.items()
                                if k not in ("unit_conversions",))],
         ["不支持项", "、".join(ctx.plan.not_supported) or "—"]],
    ))
    lines.append("")

    # 3.1) Agent 执行轨迹（仅 agent 模式）
    if agent:
        executed = list(agent.get("tools_run") or [])
        allowed = list(agent.get("allowed_tools") or [])
        states = agent.get("tool_states") or {}
        not_run = [x for x in allowed if states.get(x, "not_run") == "not_run"]
        failed = [x for x in allowed if states.get(x) == "failed"]
        skipped = [x for x in allowed if states.get(x) == "skipped"]
        cov = agent.get("coverage") or {}
        scope = agent.get("scope") or {}
        lines.append("### 3.1 Agent 执行轨迹")
        lines.append("")
        lines.append(_md_table(
            ["项目", "取值"],
            [["运行模式", "agent"],
             ["模型", agent.get("model") or "—"],
             ["终止原因", agent.get("terminate_reason") or "—"],
             ["范围策略", agent.get("scope_mode") or "—"],
             ["范围下限", (("、".join(scope.get("tools") or []) or "—")
                          + ("（已覆盖）" if scope.get("met")
                             else "（未覆盖：" + "、".join(scope.get("missing") or []) + "）"))
                         if scope.get("enforced") else "—（free：范围由模型决定）"],
             ["下限外追加步数", (f"{scope.get('extra_used', 0)}/{scope.get('max_extra_steps', 0)}"
                               if scope.get("enforced") else "—")],
             ["token 预算", _budget_label(agent.get("budget") or {})],
             *([["成本（估算）", _cost_label(agent.get("cost") or {})]]
               if agent.get("cost") else []),
             ["步数", str(agent.get("step_count", 0))],
             ["已执行工具", "、".join(executed) or "—"],
             ["未执行工具", "、".join(not_run) or "—"],
             ["失败工具", "、".join(failed) or "—"],
             ["跳过工具", "、".join(skipped) or "—"],
             ["工具覆盖率", f"{cov.get('tool_coverage', 0):.2f}（{len(cov.get('executed_tools') or [])}/{len(allowed)}）" if cov else "—"],
             ["计划分析项覆盖率", f"{cov.get('analysis_coverage', 0):.2f}（{len(cov.get('covered_analyses') or [])}/{len(cov.get('planned_analyses') or [])}）" if cov else "—"],
             ["被拒动作", str(len(agent.get("rejects") or []))]],
        ))
        if agent.get("cost"):
            lines.append("")
            lines.append("> 金额按给定价目表与 token 用量估算，**不等于供应商账单**；"
                         "它只用于成本展示与预算提示，不参与任何统计计算或结论。")
        lines.append("")
        cov_tools = cov.get("tools") or []
        if cov_tools:
            matrix_note = ("**覆盖矩阵**：每个工具的状态、它负责的分析项、以及未执行的原因。"
                           "「引擎」一行不属于任何工具——极值由引擎统一计算，"
                           "只要计划里有 `extreme` 就一定算过。")
            if ctx.plan.scene_id == "stock":
                matrix_note += ("股票场景另有两类不经工具门控的产物：场景指标"
                                "（复权/收益/回撤/回测/量价）随 `compute_metrics` 一次产出；"
                                "未来数据泄漏检查是引擎第 10 步的硬门，命中即整单失败，"
                                "不因模型没选它而跳过。")
            lines.append(matrix_note)
            lines.append("")
            cov_rows = [[t.get("tool", ""), _STATE_CN.get(t.get("state", ""), t.get("state", "")),
                         "、".join(t.get("covers") or []) or "—",
                         t.get("reason") or "—"] for t in cov_tools]
            if cov.get("engine_covers"):
                cov_rows.append(["（引擎）", "已执行", "、".join(cov["engine_covers"]),
                                 "由引擎统一计算，与执行了哪些工具无关"])
            lines.append(_md_table(["工具", "状态", "覆盖分析项", "原因"], cov_rows))
            lines.append("")
        steps = list(agent.get("steps") or [])
        if steps:
            rows = []
            for s in steps:
                reason = str(s.get("reason") or "")
                if len(reason) > 80:
                    reason = reason[:80] + "…"
                rows.append([str(int(s.get("index", 0)) + 1), str(s.get("action")),
                             str(s.get("outcome")), f"{s.get('elapsed_ms', 0)} ms", reason])
            lines.append(_md_table(["步序", "工具", "结果", "耗时", "理由"], rows))
            lines.append("")
        lines.append("> Agent 只负责选择工具；数值由工具内的确定性代码计算。"
                     "未执行的分析在报告与 `result.json` 中保留为空，不能解读为「未发现问题」。")
        lines.append("")

    # 4) 清洗过程
    lines.append("## 4. 清洗过程")
    lines.append("")
    ops = ctx.clean.operations
    if ops:
        lines.append(_md_table(["步骤", "操作", "影响"],
                               [[str(i + 1), o.get("op"),
                                 ", ".join(f"{k}={_op_value(v)}" for k, v in o.items()
                                           if k != "op")]
                                for i, o in enumerate(ops)]))
    else:
        lines.append("未执行清洗操作（输入未触发任何清洗规则）；这不等于数据无问题，见第 2 节。")
    lines.append("")
    lines.append(f"- 丢弃行数：{ctx.clean.dropped_rows}")
    lines.append(f"- 插补单元格：{ctx.clean.imputed_cells}")
    lines.append("")

    # 5) 量化指标
    lines.append("## 5. 量化指标表")
    lines.append("")
    generic = list(ctx.metrics.rows)
    scenario = list(ctx.extra.rows)
    if generic or scenario:
        budget = MAX_TABLE_ROWS
        header = ["指标 ID", "名称", "列", "分组", "取值", "单位", "窗口", "方法"]

        def _rows(items):
            return [[r.metric_id, r.name, r.column, r.group or "—", _fmt(r.value),
                     r.unit or "—", r.window or "—", r.method] for r in items]

        # **场景指标先列。** 财务比率、股票风险指标才是这份报告要回答的东西；
        # 通用统计量是底稿。原来把通用量放前面，前 120 行全是均值/标准差，
        # 比率一行都看不到。
        if scenario:
            lines.append("### 场景指标")
            lines.append("")
            shown = scenario[:budget]
            lines.append(_md_table(header, _rows(shown)))
            lines.append("")
            if len(shown) < len(scenario):
                lines.append(f"> 仅列出前 {len(shown)} 行；完整 {len(scenario)} 行见 "
                             f"`scenario_metrics.csv`。")
                lines.append("")
                _append_ratio_matrix(lines, scenario)
            # 比率在数据里是小数（0.2760），报告里不换算会让人读成 0.28%。
            # 只加说明、不改数值：规则与 CSV 都按小数比对，换算会破坏可比性。
            if any(str(m.metric_id).startswith("fin.") for m in scenario):
                lines.append("> 财务比率为小数（`0.2760` = 27.60%）；金额单位为百万美元。"
                             "比率不做展示换算，以保证与 `scenario_metrics.csv` 一致。")
                lines.append("")
                _append_ratio_baseline(lines, scenario,
                                       has_industry=bool(dataset_info.get("industry")))
                _append_attribution(lines, scenario)
                _append_industry(lines, scenario, dataset_info.get("industry"))
            budget -= len(shown)
        # 只剩不到 30 行就不放通用指标了：只列某家公司前 11 行均值/标准差，
        # 既不成体系，又会让人以为「通用指标只有这些」。
        if generic and budget >= 30:
            lines.append("### 通用指标")
            lines.append("")
            shown = generic[:budget]
            lines.append(_md_table(header, _rows(shown)))
            lines.append("")
            if len(shown) < len(generic):
                lines.append(f"> 仅列出前 {len(shown)} 行；完整 {len(generic)} 行见 `metrics.csv`。")
                lines.append("")
        elif generic:
            lines.append(f"> 通用指标 {len(generic)} 行未在报告展开（场景指标已占满版面），"
                         f"完整内容见 `metrics.csv`。")
            lines.append("")
        lines.append(f"> 共 {len(generic) + len(scenario)} 行：`metrics.csv` {len(generic)} 行 + "
                     f"`scenario_metrics.csv` {len(scenario)} 行，两份 CSV 的列与 "
                     f"`result.json` 里的行逐字段一致，可直接用于复算。")
    else:
        lines.append("未产出指标（`compute_metrics` 未返回任何行：输入可能无可用数值列，"
                     "或全部列有效样本不足；这是异常状态，不代表指标取值为 0）。")
    lines.append("")

    # 5b) 场景专属章节（可选钩子）：CSI 信号质量/活动片段、彩票号码频率分布等。
    # 天气/股票/财务不返回内容，章节与改动前逐字一致。
    try:
        from .scenarios.base import get_adapter
        _adapter = get_adapter(ctx.plan.scene_id)
    except KeyError:
        _adapter = None
    if _adapter is not None:
        for _title, _sec_lines in _adapter.report_sections(ctx):
            lines.append(_title)
            lines.append("")
            lines.extend(_sec_lines)
            lines.append("")

    # 6) 频域（始终输出，保证章节编号连续；未执行要写明）
    lines.append("## 6. 频域分析")
    lines.append("")
    if not ctx.spectrum:
        lines.append("未执行：本次计划未包含 `spectrum`（该场景不适用或未选），"
                     "不能解读为「没有周期成分」。")
        lines.append("")
    else:
        lines.append(_md_table(
            ["列", "采样率(Hz)", "主频(Hz)", "主周期", "低频占比", "中频占比", "高频占比", "方法"],
            [[s.column, _fmt(s.sampling_rate_hz), _fmt(s.dominant_freq), s.dominant_period or "—",
              f"{s.band_power.get('低频', 0):.2%}", f"{s.band_power.get('中频', 0):.2%}",
              f"{s.band_power.get('高频', 0):.2%}", s.method] for s in ctx.spectrum],
        ))
        lines.append("")

    # 7) 统计检验
    if ctx.tests:
        lines.append("## 7. 统计检验结果")
        lines.append("")
        tested = [t for t in ctx.tests if t.p_value is not None]
        lines.append(f"共 {len(ctx.tests)} 行检验（其中 {len(tested)} 行有 p 值）；"
                     "下表按列展开，同一列的多种检验相邻排列。")
        lines.append("")
        lines.append(_md_table(
            ["检验", "列", "统计量", "p 值", "校正 p", "族大小", "校正后拒绝原假设",
             "结论", "假设前提"],
            [[t.name, t.column, _fmt(t.statistic), _fmt(t.p_value),
              ("—（截断）" if t.p_censored else _fmt(t.p_adjusted)),
              ("—" if t.p_censored else str(t.family_size or "—")),
              "是" if t.significant else ("否" if t.significant is False else "—"),
              t.conclusion,
              t.assumptions] for t in ctx.tests],
        ))
        lines.append("")
        # 校正口径必须写在表前或表后，否则「校正 p」这一列读者不知道族是什么。
        fam_runs: dict[str, list] = {}
        for t in tested:
            if t.family:
                fam_runs.setdefault(t.family, []).append(t)
        if fam_runs:
            # 「执行几项」与「校正几项」要分开写：KPSS 的截断 p 不进族，
            # 只写校正数会让读者以为其中两条没跑。
            desc = "、".join(
                f"{name}（执行 {len(items)} 项，校正 {sum(1 for x in items if not x.p_censored)} 项）"
                for name, items in sorted(fam_runs.items()))
            abstained = sum(1 for t in tested if t.abstain_reason)
            lines.append(f"> **多重检验校正**：Holm step-down，族 = 同一次运行里同一种检验、"
                         f"跨目标列；本次各族为 {desc}。校正后仍显著才写入结论；"
                         + (f"原始 p 显著、校正后不显著的 {abstained} 项已标为「证据不足」，"
                            "不宣称发现。"
                            if abstained else "本次没有出现「原始显著、校正后不显著」的情形。"))
            censored = [t for t in tested if t.p_censored]
            if censored:
                names = "、".join(sorted({t.name for t in censored}))
                lines.append(f"> {names} 的 p 值被检验分辨率截断（只输出 0.01–0.10），"
                             f"是区间而非点值，**不参与 Holm 校正**，按统计量与临界值判定；"
                             f"表中「校正 p」列为空正是这个原因。")
            lines.append("")
    else:
        # 章节编号必须连续：此前没有检验时整节消失，报告从 6 跳到 8，
        # 读者会以为「第 7 节被删了」而不是「这次没跑检验」。
        lines.append("## 7. 统计检验结果")
        lines.append("")
        wanted = [a for a in ("test", "stationarity", "normality", "autocorr")
                  if a in (ctx.plan.analyses or [])]
        if wanted:
            lines.append("**未执行**：计划里包含统计检验（"
                         + "、".join(wanted) + "），但本次没有执行 `run_stat_tests`"
                         "（Agent 模式下由模型选择工具）。空表不代表「没有问题」，"
                         "也不代表序列平稳或无趋势。")
        else:
            lines.append("**未执行**：本次计划未选统计检验。空表不代表「没有问题」。")
        lines.append("")

    # 8) 异常与变化点
    lines.append("## 8. 异常点与变化点")
    lines.append("")
    if ctx.anomalies:
        # 报告只列「结论级」的（每列前 k），全量候选留给交互图与 result.json。
        shown = getattr(ctx, "conclusion_anomalies", None)
        shown = ctx.anomalies if shown is None else shown
        if len(shown) < len(ctx.anomalies):
            lines.append(f"### 异常点（检出 {len(ctx.anomalies)} 个候选，报告列出 {len(shown)} 个）")
        else:
            lines.append(f"### 异常点（共 {len(ctx.anomalies)} 个）")
        lines.append("")
        lines.append(_md_table(
            ["时间", "序号", "列", "取值", "稳健 Z", "方法"],
            [[a.timestamp, str(a.index), a.column, _fmt(a.value), _fmt(a.score), a.method]
             for a in shown[:MAX_TABLE_ROWS]],
        ))
        if len(shown) < len(ctx.anomalies):
            k = ctx.plan.parameters.get("conclusion_top_k", 8)
            lines.append("")
            lines.append(
                f"> 收敛规则：每列按稳健 |Z| 取前 {k} 个作为结论级异常；"
                f"其余 {len(ctx.anomalies) - len(shown)} 个候选保留在 `data.anomalies`，"
                f"可在第 8 张交互图与 `result.json` 中查看。候选不等于结论——"
                f"列出全部会让报告里的「异常」形同虚设（精确率实测 0.13）。"
            )
    elif ctx.tool_ran("detect_anomalies"):
        # 「未检出」必须带出实际执行范围：目标列数不等于实检列数（列缺失、点太少会被跳过），
        # 窗口也必须报 anomaly_window（不是指标模块的 rolling_window）。
        n_total = len(ctx.plan.target_columns or [])
        n_run = examined_series(frame, ctx.plan.target_columns, MIN_ANOMALY_POINTS)
        thr = float(ctx.plan.parameters.get("anomaly_threshold", 5.0))
        win = anomaly_window_len(len(frame), ctx.plan.parameters)
        lines.append(f"异常点：未检出（已对 {n_run}/{n_total} 条目标序列执行；"
                     f"判据「去趋势/季节残差的稳健 |Z| > {thr:g}」，滚动窗口 {win} 点；"
                     f"插补点不计入，有效点少于 {MIN_ANOMALY_POINTS} 的列不参与）。")
    else:
        lines.append("异常点：**未执行**（本次计划未选 `anomaly`），"
                     "不能解读为「未发现问题」。")
    lines.append("")
    if ctx.change_points:
        lines.append(f"### 变化点（共 {len(ctx.change_points)} 个）")
        lines.append("")
        lines.append(_md_table(
            ["时间", "序号", "列", "类型", "统计量", "前中位数", "后中位数", "置信度"],
            [[c.timestamp, str(c.index), c.column, c.kind, _fmt(c.statistic),
              _fmt(c.before), _fmt(c.after), c.confidence] for c in ctx.change_points],
        ))
        lines.append("")
        lines.append("> 变化点的接受判据是「**局部水平差 / 局部去季节散布 ≥ 3**」："
                     "统计量即这个信噪比，前/后中位数取切点两侧紧邻窗口（不是整段前后缀）。"
                     "`未检出` 表示没有超过噪声的突变，**不等于**没有缓慢漂移。")
        wins = sorted({c.window for c in ctx.change_points if c.window})
        if wins:
            w = wins[-1]
            lines.append(">")
            lines.append(f"> **时间戳不是精确时刻**：切点在 {w} 点滑动窗口上判定，"
                         f"定位不确定度约为 ±{w // 2} 个采样间隔。"
                         f"表中时间只表示「突变落在这一带」，不要当作准确到该时刻的事件时间。")
    elif not ctx.tool_ran("detect_change_points"):
        lines.append("变化点：**未执行**（本次计划未选 `changepoint`），"
                     "不能解读为「没有结构变化」。")
        lines.append("")
    else:
        min_len = change_point_min_len(len(frame))
        n_total = len(ctx.plan.target_columns or [])
        n_run = examined_series(frame, ctx.plan.target_columns, 4 * min_len)
        lines.append(f"变化点：未检出（已对 {n_run}/{n_total} 条目标序列执行；"
                     f"最小段长 {min_len} 点，序列有效点须 ≥ {4 * min_len} 点才纳入）。")
        lines.append("")
        lines.append("> 判据要求「局部水平差 / 局部去季节散布 ≥ 3」。`未检出` 的含义是"
                     "**没有超过噪声的突变**，不等于没有缓慢漂移或渐变；"
                     "一年期数据里 5–12 °C 的台阶与年周期不可分离，也会被漏掉"
                     "（见 `doc/A2变化点候选生成.md`）。")
    lines.append("")

    # 8b) 绝对极端
    # 与引擎同一判据：pipeline 计划里有 extreme 或 anomaly；agent 分支总归算。
    # 不这么判，模型只选 trend/seasonal 时这里会照印整张极值表。
    extreme_ran = (getattr(ctx, "executed_tools", None) is not None
                   or "extreme" in (ctx.plan.analyses or [])
                   or ctx.tool_ran("detect_anomalies"))
    exts = getattr(ctx, "extremes", None) or []
    lines.append("## 8b. 极端值（绝对阈值）")
    lines.append("")
    if exts:
        rows = [[e.get("column"), "高" if e.get("tail") == "high" else "低",
                 f"p{e.get('quantile')}", _fmt(e.get("threshold")),
                 str(e.get("count")), str(e.get("run_count")), _extreme_longest(e)]
                for e in exts[:MAX_TABLE_ROWS]]
        lines.append(_md_table(["列", "方向", "分位", "阈值", "点数", "段数", "最长段"], rows))
        if len(exts) > MAX_TABLE_ROWS:
            lines.append("")
            lines.append(f"> 仅列出前 {MAX_TABLE_ROWS} 项，完整清单见 `result.json` 的 `data.extremes`。")
        lines.append("")
        lines.append("> 极端值按「本列经验分位」判定，回答「有没有超过自身分布的两端」；"
                     "与第 8 节的统计异常不是同一判据，不能互相替代。")
    elif not extreme_ran:
        lines.append("极端值：**未执行**（本次计划未选 `extreme` / `anomaly`），"
                     "不能解读为「没有极端值」。")
    else:
        n_run, n_total = extreme_examined(ctx.clean, ctx.plan)
        q = float(ctx.plan.parameters.get("extreme_quantile") or EXTREME_QUANTILE)
        if not (0.5 < q < 1.0):
            q = EXTREME_QUANTILE
        lines.append(f"极端值：未检出（已检查 {n_run}/{n_total} 条目标序列；"
                     f"按本列经验 p{q * 100:g} 判定，观测点少于 {EXTREME_MIN_POINTS} 的列不参与）。")
    lines.append("")

    # 8c) 预测（仅 --forecast 时存在）
    fc = getattr(ctx, "forecast", None)
    if fc:
        fc_cols = list(fc.get("columns") or [])
        ok_cols = [c for c in fc_cols if c.get("status") == "ok"]
        used = {}
        for c in ok_cols:
            used[c.get("selected")] = used.get(c.get("selected"), 0) + 1
        beats = [c for c in ok_cols if c.get("beats_baseline")]
        covs = [c.get("interval_coverage") for c in ok_cols
                if c.get("interval_coverage") is not None]
        lines.append("## 8c. 预测（回测口径）")
        lines.append("")
        lines.append(_md_table(
            ["项目", "取值"],
            [["预测步数（horizon）", f"{fc.get('horizon')} 步"],
             ["季节周期", f"{fc.get('period')}"],
             ["区间水平", f"{float(fc.get('interval_level') or 0):.0%}"],
             ["回测设置", f"最后 30% 内等距 {fc.get('origins')} 个 origin；"
                         f"区间标定取最近 {fc.get('calib_window')} 个，"
                         f"按 horizon 分 {fc.get('calib_bins') or '—'} 箱取 conformal 分位"],
             ["基线方法", "seasonal_naive（候选须把 MASE 压低 ≥5% 才替换）"],
             ["选中方法分布", "、".join(f"{k} {v} 列" for k, v in sorted(used.items())) or "—"],
             ["优于基线的列", f"{len(beats)}/{len(ok_cols)}" if ok_cols else "—"],
             ["区间覆盖率区间", (f"{min(covs):.1%} ~ {max(covs):.1%}" if covs else "—")],
             ["未预测的列", "、".join(c.get("column") for c in fc_cols
                                  if c.get("status") != "ok") or "—"]],
        ))
        lines.append("")
        rows = []
        for c in fc_cols:
            if c.get("status") != "ok":
                rows.append([c.get("column"), "未预测", "—", "—", "—", "—",
                             c.get("note") or "样本不足"])
                continue
            cov_txt = _fmt(c.get("interval_coverage"), 4)
            if c.get("zero_inflated"):
                cond = c.get("conditional") or {}
                cond_txt = _fmt(cond.get("coverage"), 4) if cond.get("coverage") is not None else "—"
                cov_txt = f"{cov_txt}（零膨胀；有雨时 {cond_txt}）"
            rows.append([c.get("column"), c.get("selected"),
                         _fmt(c.get("selected_mase"), 4), _fmt(c.get("baseline_mase"), 4),
                         "是" if c.get("beats_baseline") else "否",
                         cov_txt, c.get("selected_reason") or "—"])
        if rows:
            lines.append(_md_table(
                ["列", "选中方法", "MASE", "基线 MASE", "优于基线", "区间覆盖率", "选型说明"],
                rows[:MAX_TABLE_ROWS]))
            lines.append("")
        for c in ok_cols[:3]:
            pts = list(c.get("forecast") or [])
            lines.append(f"### {c['column']}：未来 {len(pts)} 步")
            lines.append("")
            shown = pts[:8] + ([pts[-1]] if len(pts) > 8 else [])
            lines.append(_md_table(
                ["时间", "预测值", "90% 下界", "90% 上界"],
                [[p.get("timestamp") or "—", _fmt(p.get("value"), 4),
                  _fmt(p.get("lo"), 4), _fmt(p.get("hi"), 4)] for p in shown]))
            lines.append("")
            if len(pts) > 8:
                lines.append(f"> 另有 {len(pts) - 9} 步未列出，完整未来点见 `result.json` 的 "
                             f"`data.forecast.columns[].forecast`。")
                lines.append("")
        lines.append("> 预测是回测口径下的条件推断，**不是事实**。假设是「未来 p 阶季节形态与"
                     "回测窗口内一致」；horizon 越长误差越大，90% 区间由历史回测误差标定，"
                     "覆盖率见上表。与第 8 节的异常、第 8b 节的绝对极端不是同一口径。")
        lines.append("")
        if any(c.get("lower_bound") is not None for c in ok_cols):
            lines.append("> 降水、风速、湿度这类非负量的区间下界已按物理下界 **0** 截断"
                         "（原始分位数可能为负）；温度等可正可负的变量不截断。"
                         "截断只影响展示值，覆盖率仍按未截断的误差区间计算。")
            lines.append("")

        if any((c.get("conditional") or {}).get("coverage") is not None for c in ok_cols):
            lines.append("")
            lines.append("> 零膨胀列（降水为主）不看整体区间覆盖率：79%%–99%% 的时刻观测为 0，"
                         "整体值衡量的是「猜没下雨猜对了」。这类列看「有雨时」覆盖率，"
                         "用只按非零观测标定的区间（标定窗口 %s 个 origin）。"
                         "逐列的区间上下界见 `data.forecast.columns[].conditional`。"
                         % (fc.get("cond_calib_window") or "—"))
            lines.append("")

        # 8d) 事件概率预报（零膨胀列才有）
        ev = fc.get("events") or {}
        if ev.get("applicable") and ev.get("columns"):
            lines.append("## 8d. 事件概率预报（零膨胀列）")
            lines.append("")
            rows = []
            skill_txt = {"insufficient_events": "样本不足（不评级）", "none": "无技能",
                         "very_weak": "极弱", "weak": "弱", "moderate": "中等",
                         "unknown": "—"}
            for e in ev["columns"]:
                if e.get("status") != "ok":
                    rows.append([e.get("column"), "未评估", "—", "—", "—",
                                 e.get("note") or "—"])
                    continue
                rows.append([e.get("column"), str(e.get("event_points")),
                             _fmt(e.get("observed_rate"), 4), _fmt(e.get("bss"), 4),
                             skill_txt.get(e.get("skill"), e.get("skill") or "—"),
                             "ECE " + _fmt(e.get("ece"), 4)])
            lines.append(_md_table(
                ["列", "事件点数", "实测发生率", "BSS", "技能等级", "可靠性"],
                rows[:MAX_TABLE_ROWS]))
            lines.append("")
            lines.append("> 阈值 %.3g（超过即算一次事件）；主模型是 climatology 与 "
                         "persistence_short 的等权平均，BSS 相对 climatology。"
                         "**事件点数太少时 BSS 不可解释**——测试期几乎没发生事件时，"
                         "「基本不报」就能赢过基线。这类列整体区间覆盖率也不判："
                         "零值占多数时它衡量的是「猜没下雨猜对了吗」。"
                         % float(ev.get("threshold") or 0))
            lines.append("")
        lines.append("")

    # 9) 结论
    lines.append("## 9. 结论与限制")
    lines.append("")
    # 判据清单放在结论之前：先看「查了哪些线、哪几条命中」，再看逐条结论。
    _append_rule_hits(lines, ctx)
    ev_map = {e.evidence_id: e for e in evidences}
    sources = _Sources()
    for c in conclusions:
        for e in (ev_map[i] for i in c.evidence_ids if i in ev_map):
            mids = sorted(set(e.metric_ids))
            if mids:
                sources.add("指标", ("m", tuple(mids)), _brief(mids))
            aids = sorted(set(e.artifact_ids))
            if aids:
                sources.add("产物", ("a", tuple(aids)), _brief(aids))
            refs = sorted(set(getattr(e, "data_refs", None) or []))
            if refs:
                sources.add("数据位置", ("d", tuple(refs)),
                            "、".join(f"`{r}`" for r in refs))
            if e.code_ref:
                sources.add("计算位置", ("c", e.code_ref), f"`{e.code_ref}`")

    for c in conclusions:
        evs = [ev_map[i] for i in c.evidence_ids if i in ev_map]
        metric_ids = sorted({m for e in evs for m in e.metric_ids})
        art_ids = sorted({a for e in evs for a in e.artifact_ids})
        data_refs = sorted({r for e in evs for r in (getattr(e, "data_refs", None) or [])})
        code_refs = sorted({e.code_ref for e in evs if e.code_ref})

        marks, parts = [], []
        if metric_ids:
            sid = sources.add("指标", ("m", tuple(metric_ids)), _brief(metric_ids))
            marks.append(f"[{sid}]")
            parts.append(f"{sid} 指标（{len(metric_ids)} 项）")
        if art_ids:
            sid = sources.add("产物", ("a", tuple(art_ids)), _brief(art_ids))
            marks.append(f"[{sid}]")
            parts.append(f"{sid} 产物（{len(art_ids)} 项）")
        if data_refs:
            sid = sources.add("数据位置", ("d", tuple(data_refs)),
                              "、".join(f"`{r}`" for r in data_refs))
            marks.append(f"[{sid}]")
            parts.append(f"{sid} 数据位置")
        if code_refs:
            sid = sources.add("计算位置", ("c", code_refs[0]), f"`{code_refs[0]}`")
            parts.append(f"{sid} 计算位置")

        # 带结论编号：首屏「直接回答」用 `con_003` 指向这里，没有编号就跳不过来。
        # 「证据不足」必须写在类别里：它和「未发现」是两回事，不能混在正文里让读者自己猜。
        label = c.category + ("·证据不足" if c.support == "abstain" else "")
        suffix = "".join(marks)
        lines.append(f"**[{label}]** `{c.conclusion_id}` {c.text}{suffix}")
        lines.append("")
        lines.append(f"  - 来源：{'、'.join(parts) if parts else '（无）'}")
        if c.support == "abstain":
            reason = c.support_reason or "校正后不显著"
            lines.append(f"  - 判定：证据不足（{reason}）；这只表示「不能下结论」，"
                         "不等于「没有效应」。")
        if c.limitations:
            lines.append(f"  - 限制：{c.limitations}")
        lines.append("")

    if sources.rows:
        lines.append("### 来源表")
        lines.append("")
        lines.append(_md_table(["编号", "类型", "目标"], sources.rows))
        lines.append("")
        lines.append("> 正文里的 `[S#]` 指向这张表。同一来源在多条结论中复用同一编号；"
                     "编号按首次出现的顺序分配，不随阅读顺序变化。")
        lines.append("")

    cov = evidence_coverage(conclusions, evidences)
    if cov.get("numeric_conclusions"):
        lines.append(f"> **证据可定位率 {cov['numeric_locatable']}/{cov['numeric_conclusions']}"
                     f"（{cov['numeric_locatable_rate']:.0%}）**：含小数的结论里，能指到具体指标"
                     f"（`metric_ids`）或 `result.data` 节点（`data_refs`）的比例。"
                     f"免责声明、方法说明这类不带数字的结论不计入分母。")
        lines.append("")

    # 9a) 结论复核：告诉读者「这些结论和证据对得上吗」。
    if review:
        _append_review(lines, review)

    # 9b) 探索性分析（可选，非默认路径）
    if explore:
        lines.append("## 9b. 探索性分析（非默认路径）")
        lines.append("")
        lines.append(f"- 问题：{explore.get('question', '—')}")
        status = explore.get("status")
        if status == "ok":
            lines.append(f"- 复算一致性：{'通过（同一脚本执行两次，数值一致）' if explore.get('replay_match') else '未通过'}")
            lines.append(f"- 脚本：`{explore.get('script', '')}`（sha1 `{str(explore.get('script_sha1', ''))[:12]}`）")
            lines.append(f"- 输入指纹：`{str(explore.get('input_sha1', ''))[:12]}`")
            lines.append("")
            if explore.get("summary"):
                lines.append(str(explore["summary"]))
                lines.append("")
            metrics = explore.get("metrics") or {}
            if metrics:
                lines.append(_md_table(["指标", "数值"],
                                       [[k, _fmt(v)] for k, v in metrics.items()]))
                lines.append("")
            for name, rows in (explore.get("tables") or {}).items():
                if not rows:
                    continue
                cols = list(rows[0].keys())
                lines.append(f"**{name}**")
                lines.append("")
                lines.append(_md_table(cols, [[_fmt(r.get(c)) for c in cols]
                                              for r in rows[:10]]))
                lines.append("")
        else:
            err = explore.get("error") or {}
            lines.append(f"- 状态：未产出（`{err.get('code', 'UNKNOWN')}`）")
            lines.append(f"- 原因：{err.get('message', '—')}")
            lines.append("")
        lines.append("> 本节由模型生成的代码产出，脚本已落盘、隔离执行并做二次复算；"
                     "**不参与 22 项指标，也不与其他运行横向比较**。"
                     "`reproduce.py` 不含探索通道——模型每次生成的代码可能不同，"
                     "要复现请直接运行 `explore/explore_001.py`。")
        lines.append("")

    # 10) 图表与产物
    lines.append("## 10. 图表与产物清单")
    lines.append("")
    lines.append(_md_table(
        ["产物 ID", "类型", "标题", "相对路径"],
        [[a.artifact_id, a.kind, a.title, os.path.basename(a.path)] for a in artifacts],
    ))
    lines.append("")

    if warnings:
        lines.append("## 11. 运行告警")
        lines.append("")
        for w in warnings:
            lines.append(f"- {w}")
        lines.append("")

    lines.append("## 12. 复现方式")
    lines.append("")
    lines.append("```bash")
    lines.append(f"python -m mtsa.cli run --scene {ctx.plan.scene_id} \\")
    lines.append(f"    --input {dataset_info.get('input_path')} \\")
    lines.append(f"    --question \"{ctx.plan.question}\" --seed {dataset_info.get('seed')}")
    lines.append("```")
    lines.append("")

    path = os.path.join(outdir, "report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return Artifact(artifact_id="art_report_md", kind="report_md", path=path,
                    title="分析报告（Markdown）", fields=["all"])


def write_clean_csv(ctx: ScenarioContext, outdir: str) -> Artifact:
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "clean_data.csv")
    ctx.clean.frame.to_csv(path, encoding="utf-8-sig")
    return Artifact(artifact_id="art_clean_csv", kind="table_csv", path=path,
                    title="清洗后数据", fields=list(ctx.clean.frame.columns))


METRIC_CSV_FIELDS = ["metric_id", "name", "column", "group", "value", "unit",
                      "window", "method", "formula",
                      # W4：同比基准五个字段。追加在末尾，旧列顺序不变；
                      # 非财务场景这几列为空。
                      "baseline", "baseline_note", "direction", "beats_baseline",
                      "baseline_delta"]


def _write_metric_table(rows, outdir: str, filename: str, artifact_id: str,
                        title: str) -> Optional[Artifact]:
    """把一张指标表写成 CSV。空表不落盘——空文件会被当成「有产物但内容缺失」。"""
    if not rows:
        return None
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, filename)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METRIC_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: getattr(r, k, "") if getattr(r, k, None) is not None else ""
                             for k in METRIC_CSV_FIELDS})
    return Artifact(artifact_id=artifact_id, kind="table_csv", path=path,
                    title=title, fields=list(METRIC_CSV_FIELDS))


def write_metrics_csv(metrics, scenario_metrics, outdir: str) -> list[Artifact]:
    """把指标表单独导出成 CSV，供人工复算（A4）。

    `data.metrics` 与 `data.scenario_metrics` 各写一份，列名与 `MetricRow` 一一对应，
    不新增派生列——导出的东西必须和 `result.json` 里的行**逐字段一致**，否则它不是证据。
    """
    out: list[Artifact] = []
    for rows, name, aid, title in (
            (metrics, "metrics.csv", "art_metrics_csv", "指标表"),
            (scenario_metrics, "scenario_metrics.csv", "art_scenario_metrics_csv", "场景指标表")):
        art = _write_metric_table(rows, outdir, name, aid, title)
        if art is not None:
            out.append(art)
    return out


def write_repro_script(dataset_info: dict, outdir: str,
                       planner: Optional[str] = None) -> Artifact:
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "reproduce.py")
    # 开启预测时把参数写进脚本，否则「复现」复现出来的是一份没有预测的报告
    forecast_args = ""
    if dataset_info.get("forecast"):
        forecast_args = ('\n        "--forecast",\n'
                         '        "--forecast-horizon", "%s",' % dataset_info.get("forecast_horizon"))
    # 计划器与模式必须写进脚本（A2 之后补，#41 才发现）：不带 --planner 时
    # 服务端会按 MTSA_PLANNER 走 auto，有模型就换成模型出的计划——实测 9 项变 4 项，
    # 「复现」复现出来的是另一份报告。
    planner_args = ('\n        "--planner", "%s",' % planner) if planner else ""
    mode_args = ""
    if dataset_info.get("mode"):
        mode_args = '\n        "--mode", "%s",' % dataset_info["mode"]
    # 数据说明也要进脚本：否则复现出来的报告少了这一段，两份产物对不上。
    note_args = ""
    if dataset_info.get("dataset_note"):
        # 说明是自由文本，转义反斜杠/引号/换行，保证生成的脚本仍是合法 Python
        note = (str(dataset_info["dataset_note"]).replace("\\", "\\\\")
                .replace('"', '\\"').replace("\n", "\\n").replace("\r", " "))
        note_args = '\n        "--dataset-note", "%s",' % note
    # 显式覆盖的分析项也要写进脚本（P2）：否则复现时关键词裁剪/模型计划可能给出另一组分析项。
    analyses_args = ""
    if dataset_info.get("analyses_override"):
        analyses_args = ('\n        "--analyses", "%s",'
                         % ",".join(dataset_info["analyses_override"]))
    # 行业映射也要进脚本，否则复现出来的报告少了行业对比一节（#75）
    industry_args = ""
    if dataset_info.get("industry_map_path"):
        imp = (str(dataset_info["industry_map_path"]).replace("\\", "\\\\")
               .replace('"', '\\"'))
        industry_args = '\n        "--industry-map", r"%s",' % imp
    web_args = '\n        "--web-search",' if dataset_info.get("weather_web") else ""
    content = f'''# -*- coding: utf-8 -*-
"""复现脚本：与本次运行完全相同的参数。"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src")))

from mtsa.cli import main

if __name__ == "__main__":
    sys.argv = [
        "mtsa.cli", "run",
        "--scene", "{dataset_info.get("scene_id")}",
        "--input", r"{dataset_info.get("input_path")}",
        "--question", "{dataset_info.get("question")}",
        "--seed", "{dataset_info.get("seed")}",{planner_args}{mode_args}{forecast_args}{note_args}{analyses_args}{industry_args}{web_args}
    ]
    raise SystemExit(main())
'''
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return Artifact(artifact_id="art_script", kind="script", path=path,
                    title="可复现脚本", fields=[])
