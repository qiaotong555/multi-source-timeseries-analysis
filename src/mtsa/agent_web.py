"""代码分析 Agent 的按需联网检索工具。

搜索由模型在分析过程中发起，系统负责执行、过滤、快照留痕与报告展示；
检索结果只作候选知识、方法或背景参考，不能作为数据证据。
"""
from __future__ import annotations

import html
import os
import re
import time
from datetime import datetime
from typing import Any

from . import weather_web

# 五个场景均开放联网检索；各场景通过 scene_note 与检索规则声明用途与边界。
SUPPORTED_SCENES = ("weather", "stock", "financial", "csi", "lottery")
SCENE_NOTES = {
    "weather": "天气场景：外部资料只作气象背景与方法参考，不能替代站点观测数据。",
    "stock": "股票场景：外部资料只作交易规则、复权口径、行业与公司背景参考；不引入未来信息，不构成投资建议或价格预测。",
    "financial": "财务报表场景：外部资料只作会计准则、指标口径与行业背景参考，不能替代上传报表或样本内同行数据；不构成投资建议。",
    "csi": "WiFi CSI 场景：外部资料只作信号处理方法、术语与口径参考，不能替代 CSI 观测数据，也不能把活动标签当成模型识别结果。",
    "lottery": "彩票场景：外部资料只作玩法规则与统计方法定义参考；不补充外部开奖号码，不预测、不推荐选号；缺失的号码池元数据不能由检索结果代替。",
}
_LOTTERY_QUERY_BLOCK = re.compile(r"(?<!不)(?:预测.{0,6}(?:中奖|号码)|推荐号码|号码推荐|选号|杀号|必中|投注建议|中奖预测)")
_LOTTERY_RESULT_BLOCK = re.compile(r"(?<!不)(?:预测.{0,6}(?:中奖|号码)|推荐号码|号码推荐|选号技巧|杀号|必中|投注建议|中奖预测|下期.{0,4}号码)")
DEFAULT_MAX_SEARCHES = 4


def is_enabled(scene: str) -> bool:
    return scene in SUPPORTED_SCENES


def scene_note(scene: str) -> str:
    return SCENE_NOTES.get(str(scene), "")


def max_searches() -> int:
    raw = os.environ.get("MTSA_CODE_AGENT_MAX_SEARCHES", "").strip()
    try:
        value = int(raw) if raw else DEFAULT_MAX_SEARCHES
    except ValueError:
        value = DEFAULT_MAX_SEARCHES
    return max(1, min(value, 10))


def normalize_query(query: str) -> str:
    q = re.sub(r"\s+", " ", str(query or "")).strip()[:200]
    if len(q) < 2:
        raise ValueError("检索词至少需要 2 个字符")
    return q


def search(query: str, max_results: int = 6, timeout: float | None = None,
           scene: str | None = None) -> dict[str, Any]:
    """执行一次模型发起的检索，返回可落盘的摘要块。"""
    started = time.monotonic()
    q = normalize_query(query)
    if scene == "lottery" and _LOTTERY_QUERY_BLOCK.search(q):
        return {"query": q, "status": "blocked", "provider": "",
                "retrieved_at": datetime.now().isoformat(timespec="seconds"),
                "elapsed_ms": round((time.monotonic() - started) * 1000),
                "results": [], "attempts": [],
                "notes": ["彩票场景禁止检索预测、选号或推荐号码类内容；检索只可用于玩法规则与统计方法定义。"]}
    try:
        results, meta = weather_web._search_web(q, timeout=timeout)
    except Exception as exc:  # 网络异常不拖垮分析，把原因返回给模型
        results, meta = [], {"provider": "", "attempts": [
            {"provider": "search", "error": f"{type(exc).__name__}: {exc}"[:200]}]}
    kept: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in results or []:
        title = str(item.get("title", "")).strip()
        url = str(item.get("url", "")).strip()
        snippet = str(item.get("snippet", "")).strip()
        if not title or not url:
            continue
        if "image.so.com" in url or "图片" in title or "视频" in title:
            continue
        if scene == "lottery" and _LOTTERY_RESULT_BLOCK.search(title + " " + snippet):
            continue
        key = (title, url)
        if key in seen:
            continue
        seen.add(key)
        kept.append({"title": title[:200], "url": url[:500], "snippet": snippet[:400]})
        if len(kept) >= max_results:
            break
    errors = [a.get("error") for a in (meta.get("attempts") or []) if a.get("error")]
    status = "ok" if kept else ("error" if errors else "no_results")
    notes = ["检索结果只作候选知识、方法或背景参考，不能作为数据证据；数值结论必须由本地代码计算与检验。"]
    if not kept:
        notes.append("未获得可用检索结果：" + ("；".join(errors)[:200] if errors else "搜索源返回为空"))
    return {
        "query": q,
        "status": status,
        "provider": meta.get("provider") or "",
        "retrieved_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_ms": round((time.monotonic() - started) * 1000),
        "results": kept,
        "attempts": meta.get("attempts") or [],
        "notes": notes,
    }


def _esc(value: Any) -> str:
    return html.escape(str(value or ""), quote=True)


def render_html(block: dict[str, Any]) -> str:
    """把模型发起的检索记录渲染成报告章节；来源可点击，并与其他证据章节区分。"""
    searches = block.get("searches") or []
    if not searches:
        return ""
    parts = ['<section class="section"><h2>外部检索资料（模型按需检索）</h2>',
             '<p class="muted">以下检索由模型在执行过程中按需发起，系统负责搜索、过滤与快照留痕。'
             '外部资料只作候选知识、方法或背景参考，不作为数据证据；报告中的数值与结论均来自本地计算。</p>']
    if block.get("scene_note"):
        parts.append('<p class="limit">' + _esc(block["scene_note"]) + '</p>')
    for index, item in enumerate(searches, 1):
        provider = _esc(item.get("provider") or "未获取到搜索结果")
        when = _esc(item.get("retrieved_at", ""))
        parts.append(f'<h3>检索 {index}：{_esc(item.get("query", ""))}</h3>')
        parts.append(f'<p class="muted">目的：{_esc(item.get("purpose", ""))} · 来源：{provider} · 获取时间：{when}</p>')
        rows = item.get("results") or []
        if rows:
            parts.append('<div class="table-wrap"><table><thead><tr><th>来源（可点击）</th><th>摘要</th></tr></thead><tbody>')
            for source_index, row in enumerate(rows, 1):
                link = ('<a href="' + _esc(row.get("url")) + '" target="_blank" rel="noopener noreferrer">'
                        + _esc(row.get("title")) + '</a>')
                parts.append('<tr><td>[' + _esc(item.get('id', f'w{index}')) + ':' + str(source_index) + '] ' + link + '</td><td>' + _esc(row.get("snippet")) + '</td></tr>')
            parts.append('</tbody></table></div>')
        else:
            parts.append('<p class="limit">本次未获得可用检索结果；模型应改用已有知识或说明资料缺口，不能编造来源。</p>')
        for note in item.get("notes") or []:
            parts.append('<p class="limit">' + _esc(note) + '</p>')
    parts.append('</section>')
    return ''.join(parts)
