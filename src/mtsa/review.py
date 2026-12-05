# -*- coding: utf-8 -*-
"""结论复核清单：结论和它引用的证据对不对得上。

要解决的是「数字都对，但话讲反了」这一类错误——它们不会被 `verify` 抓到，
因为 `verify` 只查证据存不存在、数字能不能找到。这里查的是**方向与判定的一致性**：

| 检查 | 判据 | 级别 |
| --- | --- | --- |
| `direction` | 正文写「方向上升/下降」，引用的 `mann_kendall_tau` 符号相反 | error |
| `significance` | 正文写「存在显著」但引用的 p 都 ≥ 0.05；或写「未发现显著」却有 p < 0.05 | error |
| `abstain` | `support=abstain` 的结论里仍在宣称发现；或反过来，`supported` 的结论自称证据不足 | error / warn |
| `dangling` | 结论引用的 `metric_id` / `artifact_id` 在本次结果里不存在 | error |
| `duplicate` | 同一类别下出现完全相同的正文 | warn |

**为什么只做这几条**：每条都能用已落盘的结构化数据判定真假，不依赖语义理解。
「结论是否回答了用户的问题」属于 `needs` 的职责，「数字有没有出处」属于 `verify`；
三者分工不同，不互相替代。
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Optional, Sequence

REVIEW_VERSION = "1.0"
ALPHA = 0.05

# 「存在显著」与「未发现显著」必须分开判：前者是宣称发现，后者是否定宣称。
# `未发现显著单调趋势` 里也含「显著单调趋势」，必须用后视排除，否则阴性结论会被判成
# 「宣称显著」。`无显著相关` 同理。
_CLAIM_SIG = re.compile(r"存在显著|(?<!未发现)显著单调趋势|(?<!无)显著相关|显著偏离")
_DENY_SIG = re.compile(r"未发现显著|不能拒绝|不足以判定")
_UP = re.compile(r"方向上升|趋势向上|上升趋势")
_DOWN = re.compile(r"方向下降|趋势向下|下降趋势")


def _metric_index(metrics: Iterable[Any]) -> dict[str, Any]:
    return {str(getattr(m, "metric_id", "")): m for m in metrics}


def _values(ids: Sequence[str], index: dict[str, Any], needle: str) -> list[float]:
    out: list[float] = []
    for mid in ids:
        if needle not in mid:
            continue
        row = index.get(mid)
        value = getattr(row, "value", None) if row is not None else None
        if isinstance(value, (int, float)):
            out.append(float(value))
    return out


def _finding(check: str, severity: str, cid: str, detail: str) -> dict[str, Any]:
    return {"check": check, "severity": severity, "conclusion_id": cid, "detail": detail}


def run_review(conclusions: Sequence[Any], evidences: Sequence[Any],
               metrics: Sequence[Any], artifacts: Sequence[Any],
               known_future_artifacts: Iterable[str] = ()) -> dict[str, Any]:
    """逐条复核，返回可直接落盘的清单。空清单也返回，`passed=True`。

    `known_future_artifacts`：复核发生在报告渲染之前，而 `art_report_md` / `art_script`
    要到之后才创建。这两类引用是合法的，不能判成悬空——否则只要结论提到报告本身，
    复核就会误报。只接受「本次运行必然产出」的固定 ID，不接受任意占位。
    """
    ev_map = {str(getattr(e, "evidence_id", "")): e for e in evidences}
    index = _metric_index(metrics)
    art_ids = {str(getattr(a, "artifact_id", "")) for a in artifacts}
    art_ids |= {str(x) for x in known_future_artifacts}

    findings: list[dict[str, Any]] = []
    seen: dict[tuple[str, str], str] = {}

    for c in conclusions:
        cid = str(getattr(c, "conclusion_id", ""))
        text = str(getattr(c, "text", ""))
        category = str(getattr(c, "category", ""))
        support = str(getattr(c, "support", "supported"))
        evs = [ev_map[i] for i in (getattr(c, "evidence_ids", None) or []) if i in ev_map]
        mids = [str(m) for e in evs for m in (getattr(e, "metric_ids", None) or [])]
        aids = [str(a) for e in evs for a in (getattr(e, "artifact_ids", None) or [])]

        # 1) 方向一致性：只在趋势结论上判，其它类别里的「上升」未必指斜率符号。
        if category == "趋势" and ("上升" in text or "下降" in text):
            taus = _values(mids, index, "mann_kendall_tau")
            if taus:
                tau = taus[0]
                if _UP.search(text) and tau < 0:
                    findings.append(_finding(
                        "direction", "error", cid,
                        f"正文写「上升」，但引用的 tau={tau:+.4f} 为负"))
                elif _DOWN.search(text) and tau > 0:
                    findings.append(_finding(
                        "direction", "error", cid,
                        f"正文写「下降」，但引用的 tau={tau:+.4f} 为正"))

        # 2) 显著性一致性：p 优先取校正后的值。
        ps = _values(mids, index, "mann_kendall_p_holm") or _values(mids, index, "mann_kendall_p")
        if ps:
            sig = min(ps) < ALPHA
            if _CLAIM_SIG.search(text) and not sig:
                findings.append(_finding(
                    "significance", "error", cid,
                    f"正文宣称显著，但引用的最小 p={min(ps):.4g} ≥ {ALPHA}"))
            elif _DENY_SIG.search(text) and sig:
                findings.append(_finding(
                    "significance", "error", cid,
                    f"正文写「未发现/不足以判定」，但引用的最小 p={min(ps):.4g} < {ALPHA}"))

        # 3) abstain 自洽：不能一边说证据不足、一边下结论。
        if support == "abstain":
            if _CLAIM_SIG.search(text):
                findings.append(_finding(
                    "abstain", "error", cid, "标为证据不足，正文仍在宣称发现"))
            elif "证据不足" not in text and "暂不判定" not in text:
                findings.append(_finding(
                    "abstain", "warn", cid, "标为证据不足，但正文没有说明"))
        elif "证据不足" in text:
            findings.append(_finding(
                "abstain", "warn", cid, "正文写证据不足，但 support=supported"))

        # 4) 悬空引用：结论指向了不存在的东西。
        missing_m = [m for m in mids if m not in index]
        if missing_m:
            findings.append(_finding(
                "dangling", "error", cid, f"引用了不存在的指标：{missing_m[:3]}"))
        missing_a = [a for a in aids if a and a not in art_ids]
        if missing_a:
            findings.append(_finding(
                "dangling", "error", cid, f"引用了不存在的产物：{missing_a[:3]}"))

        # 5) 重复：同类别同正文出现多次，多半是模板或循环写重了。
        key = (category, re.sub(r"\s+", "", text))
        if key in seen:
            findings.append(_finding(
                "duplicate", "warn", cid, f"与 {seen[key]} 正文完全相同"))
        else:
            seen[key] = cid

    def _check(check_id: str, title: str, severity: str, unit: str) -> dict[str, Any]:
        items = [f for f in findings if f["check"] == check_id]
        return {"id": check_id, "title": title, "severity": severity,
                "checked": unit, "findings": items}

    checks = [
        _check("direction", "趋势方向与 tau 符号一致", "error", f"{len(conclusions)} 条结论"),
        _check("significance", "显著性表述与 p 值一致", "error", f"{len(conclusions)} 条结论"),
        _check("abstain", "「证据不足」不自相矛盾", "error", f"{len(conclusions)} 条结论"),
        _check("dangling", "引用的指标/产物都存在", "error", f"{len(evidences)} 条证据"),
        _check("duplicate", "没有重复结论", "warn", f"{len(conclusions)} 条结论"),
    ]
    errors = sum(1 for f in findings if f["severity"] == "error")
    warns = sum(1 for f in findings if f["severity"] == "warn")
    return {
        "version": REVIEW_VERSION,
        "checks": checks,
        "errors": errors,
        "warnings": warns,
        "passed": errors == 0,
        "policy": "只读复核：不改结论、不改数值；发现问题写入报告与 result.json",
    }
