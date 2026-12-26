"""天气场景联网检索：搜索外部资料、抽取候选因素，并与上传数据的字段对齐。

只服务天气场景，显式开启（CLI ``--web-search`` / 请求字段 ``web_search=True``）：

1. 按问题生成检索词并联网搜索（默认 360 搜索，失败回退 Bing RSS；都不可用则回退内置天气知识库）；
2. 若问题是“某要素受哪些因素影响”，从检索结果中抽取候选因素（目前内置气温因素词典）；
3. 把候选因素映射到上传数据里的真实列：已对齐、数据未覆盖、时间派生分开列出；
4. 报告只把外部检索当成“候选假设/背景参考”，数值结论仍由本地数据计算，且保存检索快照。

外部检索不是数据证据：检索结果可能过时、错误或与本地样本无关；未对齐到的因素不能写成结论。
"""
from __future__ import annotations

import html as html_lib
import json
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from .scenarios.weather import CANON, _canon_map

SEARCH_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
             "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
DEFAULT_TIMEOUT = 10.0

TARGET_CN = {"temperature": "气温", "humidity": "湿度", "pressure": "气压",
             "wind": "风速", "rainfall": "降水"}

_FACTOR_PATTERN = re.compile(
    r"(影响因素|哪些因素|因素有哪些|受[^。？?]{0,10}影响|影响[^。？?]{0,14}的?因素"
    r"|为什么|原因|受什么影响|归因)"
)

# 气温影响因素知识库：既用于从检索文本里识别因素，也在断网时作为内置候选。
# 排序有意义：抽取等频时保持本表顺序。column_aliases 用于匹配上传数据里的列名。
FACTOR_KB: list[dict[str, Any]] = [
    {"key": "solar", "name": "太阳辐射", "aliases": ["太阳辐射", "太阳高度角", "太阳高度", "日照", "辐射", "solar radiation"],
     "column_aliases": ["radiation", "solar", "sunshine", "ghi", "日照", "辐射"],
     "mechanism": "太阳辐射是大气和地表的主要热源，决定地表获得的能量。"},
    {"key": "humidity", "name": "湿度 / 水汽", "aliases": ["湿度", "水汽", "相对湿度", "humidity", "water vapor"],
     "column_aliases": ["humidity", "relative_humidity", "rh", "湿度"],
     "mechanism": "水汽吸收长波辐射，并通过蒸发影响地表能量分配。"},
    {"key": "pressure", "name": "气压", "aliases": ["气压", "大气压", "气压场", "pressure"],
     "column_aliases": ["pressure", "pres", "air_pressure", "气压"],
     "mechanism": "气压场与气团活动、垂直运动相关，影响气温的水平与垂直分布。"},
    {"key": "wind", "name": "风速 / 风", "aliases": ["风速", "风力", "风场", "大风", "wind speed", "wind"],
     "column_aliases": ["wind_speed", "wind", "ws", "风速"],
     "mechanism": "风带来平流与湍流混合，调节近地面热量交换与体感温度。"},
    {"key": "rainfall", "name": "降水 / 降雨", "aliases": ["降水", "降雨", "雨量", "降水量", "rainfall", "precipitation"],
     "column_aliases": ["rainfall", "rain", "precip", "precipitation", "降雨", "降水"],
     "mechanism": "降水伴随云层与蒸发冷却，影响地表热量收支。"},
    {"key": "cloud", "name": "云量", "aliases": ["云量", "云层", "云覆盖", "多云", "少云", "cloud cover", "cloud"],
     "column_aliases": ["cloud", "cloud_cover", "云量"],
     "mechanism": "云反射太阳辐射并削弱夜间地面辐射冷却。"},
    {"key": "altitude", "name": "海拔 / 地形", "aliases": ["海拔", "地形", "地势", "高度", "altitude", "elevation"],
     "column_aliases": ["altitude", "elevation", "alt", "海拔", "地形"],
     "mechanism": "海拔升高气温总体下降；地形通过谷地、坡向影响局地气温。"},
    {"key": "latitude", "name": "纬度", "aliases": ["纬度", "latitude"],
     "column_aliases": ["latitude", "lat", "纬度"],
     "mechanism": "纬度决定太阳高度角与昼长，影响年内辐射总量。"},
    {"key": "landsea", "name": "海陆位置 / 水体", "aliases": ["海陆", "水体", "海洋", "下垫面", "距海", "湖泊", "land sea"],
     "column_aliases": ["land_cover", "distance_to_sea", "landsea", "水体"],
     "mechanism": "水体热容量大，海陆分布与距海远近调节气温日较差和季节变化。"},
    {"key": "urban", "name": "城市化 / 人类活动", "aliases": ["城市化", "城市热岛", "热岛", "人类活动", "建设用地", "urban heat"],
     "column_aliases": ["urban", "city", "城市"],
     "mechanism": "城市下垫面、人为热排放与建筑形态共同形成热岛效应。"},
    {"key": "vegetation", "name": "植被 / 地表覆盖", "aliases": ["植被", "绿化", "森林", "林地", "地表覆盖", "vegetation"],
     "column_aliases": ["vegetation", "ndvi", "veg", "植被"],
     "mechanism": "植被通过遮阴、蒸腾与反照率影响地表升温和湿度。"},
    {"key": "circulation", "name": "大气环流 / 季风", "aliases": ["大气环流", "季风", "气团", "环流", "洋流", "monsoon", "circulation"],
     "column_aliases": ["circulation", "monsoon", "current", "环流"],
     "mechanism": "大尺度环流与季风决定气团来源、云雨分布和冷暖空气路径。"},
    {"key": "aerosol", "name": "气溶胶 / 颗粒物", "aliases": ["气溶胶", "雾霾", "颗粒物", "沙尘", "aerosol"],
     "column_aliases": ["aerosol", "pm25", "pm2_5", "aod", "沙尘"],
     "mechanism": "气溶胶散射和吸收辐射，改变大气加热与地表到达的太阳辐射。"},
    {"key": "albedo", "name": "地表反照率", "aliases": ["反照率", "地表反射", "albedo"],
     "column_aliases": ["albedo", "反照率"],
     "mechanism": "反照率决定地表吸收的太阳辐射比例；积雪、冰面反照率高。"},
]

_DERIVED_NOTE = "日变化与季节（年周期）由时间戳派生，因素模型已作为时间背景控制，不单独作为候选列。"


# ---------------------------------------------------------------- 问题解析

def _mentions(text: str, word: str) -> bool:
    if word.isascii():
        return re.search(r"(?<![a-z0-9_])" + re.escape(word) + r"(?![a-z0-9_])",
                         text, re.I) is not None
    return word in text


def is_factor_question(question: str) -> bool:
    """是否是“某要素受哪些因素影响/为什么”这类归因问题。"""
    return bool(_FACTOR_PATTERN.search(question or ""))


def _canon_of_column(column: str | None) -> str | None:
    if not column:
        return None
    low = str(column).split("@", 1)[0].lower()
    for canon, aliases in CANON.items():
        for alias in aliases:
            a = alias.lower()
            if a.isascii():
                if low == a or low.startswith(a + "_") or low.startswith(a + "@"):
                    if canon == "wind" and ("gust" in low or "阵风" in low):
                        continue
                    return canon
            elif alias in low:
                return canon
    return None


def detect_target(question: str, columns) -> tuple[str | None, str | None]:
    """从问题中找目标要素（如“温度”→temperature），返回 (数据列名, 规范名)。"""
    mapping = _canon_map(list(columns))
    q = (question or "").lower()
    for canon, aliases in CANON.items():
        if any(_mentions(q, a.lower()) for a in aliases):
            col = mapping.get(canon)
            if col:
                return col, canon
    return None, None


def build_queries(question: str, target_cn: str, intent: str) -> list[str]:
    if intent == "factors":
        base = target_cn or "气温"
        # 多条检索词互补：单条摘要通常只提到一个因素，覆盖不全；泛化问法 + 地形类因素 + 气象要素类因素。
        return [f"影响{base}的因素 气象学",
                f"影响{base}的主要因素 地形 海陆 洋流 植被 人类活动 太阳辐射",
                f"影响{base}的因素 湿度 气压 风速 降水"]
    q = re.sub(r"[？?。！!]+", " ", question or "").strip()
    q = re.sub(r"\s+", " ", q)
    return [q[:80]] if q else []


# ---------------------------------------------------------------- 联网搜索

def _decode(raw: bytes) -> str:
    for enc in ("utf-8", "gbk", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def _clean_text(text: str) -> str:
    text = re.sub(r"<script.*?</script>|<style.*?</style>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", html_lib.unescape(text)).strip()


def _http_get(url: str, timeout: float) -> bytes:
    req = urllib.request.Request(url, headers={
        "User-Agent": SEARCH_UA,
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.6",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    })
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _parse_so(html_text: str, limit: int = 8) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for block in re.findall(r'<li class="res-list.*?</li>', html_text, flags=re.S):
        m = re.search(r'<h3[^>]*>.*?<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?</h3>',
                      block, flags=re.S)
        if not m:
            continue
        url = html_lib.unescape(m.group(1))
        title = _clean_text(m.group(2))
        desc = (re.search(r'class="res-desc"[^>]*>(.*?)</(?:p|div)>', block, flags=re.S)
                or re.search(r'<p[^>]*>(.*?)</p>', block, flags=re.S))
        snippet = _clean_text(desc.group(1)) if desc else ''
        if not title or url in seen:
            continue
        seen.add(url)
        out.append({"title": title[:200], "url": url, "snippet": snippet[:500],
                    "provider": "360搜索"})
        if len(out) >= limit:
            break
    return out


def _parse_so_m(html_text: str, limit: int = 10) -> list[dict[str, str]]:
    """解析移动版 360 搜索结果（m.so.com）。其结构比桌面版宽松，按标题节点向后找摘要。"""
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    titles = list(re.finditer(r'<h3 class="res-title[^"]*">(.*?)</h3>', html_text, flags=re.S))
    for index, match in enumerate(titles):
        title = _clean_text(match.group(1))
        before = html_text[max(0, match.start() - 700):match.start()]
        hrefs = re.findall(r'href="(https://m\.so\.com/jump\?[^"]+)"', before)
        url = html_lib.unescape(hrefs[-1]) if hrefs else ''
        if 'u=' in url:
            try:
                u = urllib.parse.parse_qs(urllib.parse.urlparse(url).query).get('u', [''])[0]
                if u:
                    url = u
            except ValueError:
                pass
        end = titles[index + 1].start() if index + 1 < len(titles) else min(len(html_text), match.end() + 1500)
        chunk = html_text[match.end():end]
        desc = (re.search(r'<div class="summary[^"]*">(.*?)</div>', chunk, flags=re.S)
                or re.search(r'<p class="[^"]*summary[^"]*">(.*?)</p>', chunk, flags=re.S))
        snippet = _clean_text(desc.group(1)) if desc else ''
        if not title or not snippet or not url or url in seen:
            continue
        seen.add(url)
        out.append({"title": title[:200], "url": url, "snippet": snippet[:500],
                    "provider": "360搜索"})
        if len(out) >= limit:
            break
    return out


def _parse_bing_rss(raw: bytes, limit: int = 8) -> list[dict[str, str]]:
    root = ET.fromstring(raw)
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in root.findall('./channel/item'):
        title = _clean_text(item.findtext('title') or '')
        link = (item.findtext('link') or '').strip()
        snippet = _clean_text(item.findtext('description') or '')
        if not title or link in seen:
            continue
        seen.add(link)
        out.append({"title": title[:200], "url": link, "snippet": snippet[:500],
                    "provider": "Bing RSS"})
        if len(out) >= limit:
            break
    return out


def _search_web(query: str, timeout: float | None = None,
                provider: str | None = None) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """执行一次联网搜索，返回 (结果列表, 元信息)。"""
    timeout = float(timeout or os.environ.get("MTSA_SEARCH_TIMEOUT", DEFAULT_TIMEOUT))
    provider = (provider or os.environ.get("MTSA_SEARCH_PROVIDER") or "auto").strip().lower()
    if provider in ("off", "none", "offline"):
        return [], {"provider": "", "attempts": [{"provider": provider, "skipped": True}]}
    chain = ["so_m", "so", "bing_rss"] if provider == "auto" else [provider]
    attempts: list[dict[str, Any]] = []
    for name in chain:
        try:
            if name == "so_m":
                url = "https://m.so.com/s?q=" + urllib.parse.quote_plus(query)
                results = _parse_so_m(_decode(_http_get(url, timeout)))
            elif name == "so":
                url = "https://www.so.com/s?q=" + urllib.parse.quote_plus(query)
                results = _parse_so(_decode(_http_get(url, timeout)))
            elif name == "bing_rss":
                url = ("https://cn.bing.com/search?format=rss&setmkt=zh-CN&q="
                       + urllib.parse.quote_plus(query))
                results = _parse_bing_rss(_http_get(url, timeout))
            else:
                raise ValueError(f"未知搜索源：{name}")
            attempts.append({"provider": name, "results": len(results)})
            if results:
                return results, {"provider": name, "attempts": attempts}
        except Exception as exc:  # 网络异常不拖垮分析，留给离线回退
            attempts.append({"provider": name, "error": f"{type(exc).__name__}: {exc}"[:200]})
    return [], {"provider": "", "attempts": attempts}


def _relevance(result: dict[str, str], tokens: set[str], intent: str) -> int:
    text = f"{result.get('title', '')} {result.get('snippet', '')}".lower()
    token_hits = sum(1 for tok in tokens if tok.lower() in text)
    domain = any(w in text for w in (
        "气温", "温度", "气候", "气象", "天气", "辐射", "湿度", "风速", "气压", "降水",
        "云量", "地形", "海拔", "纬度", "海陆", "环流", "热岛", "地温", "日照"))
    if intent == "factors":
        # 只靠“影响/因素”字面命中的词典、翻译、影视等结果不算相关，必须命中目标或气象领域词。
        if token_hits == 0 and not domain:
            return -10
    score = token_hits * 2 + (2 if domain else 0)
    if any(w in text for w in ("因素", "影响", "原因", "形成", "机制")):
        score += 1
    if "天气预报" in text or "天预报" in text:
        score -= 4
    return score


def _filter_results(results: list[dict[str, str]], target_cn: str,
                    intent: str, limit: int = 12) -> list[dict[str, str]]:
    tokens = {target_cn} if target_cn else set()
    if target_cn == "气温":
        tokens |= {"温度", "气温", "temperature"}
    unique: dict[str, dict[str, str]] = {}
    for item in results:
        key = (item.get("title", "") + "|" + item.get("url", ""))
        if key not in unique:
            unique[key] = item
    items = []
    for it in unique.values():
        title = it.get("title", "")
        url = it.get("url", "")
        # 图片、纯视频、无摘要的资源对知识抽取/报告帮助有限，直接剔除。
        if "image.so.com" in url or "图片" in title or "短视频" in title or "视频大全" in title:
            continue
        if intent == "factors" and not str(it.get("snippet", "")).strip():
            continue
        items.append(it)
    if intent == "factors":
        scored = [( _relevance(it, tokens, intent), i, it) for i, it in enumerate(items)]
        good = [it for score, _, it in sorted(scored, key=lambda x: (-x[0], x[1])) if score > 0]
    else:
        good = items
    return good[:limit]


# ---------------------------------------------------------------- 因素抽取

def _term_count(text: str, term: str) -> int:
    if not term:
        return 0
    if term.isascii():
        return len(re.findall(r"(?<![a-z0-9])" + re.escape(term.lower()) + r"(?![a-z0-9])", text))
    return text.count(term)


def _sentence_with(text: str, terms: list[str]) -> str:
    parts = [p.strip() for p in re.split(r"(?<=[。；;！!？?])|\n+", text) if p.strip()]
    for part in parts:
        low = part.lower()
        if any(t.lower() in low for t in terms):
            return part
    return ""


def _extract_factors(results: list[dict[str, str]]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for entry in FACTOR_KB:
        mentions = 0
        evidence: list[dict[str, str]] = []
        for result in results:
            text = f"{result.get('title', '')}。{result.get('snippet', '')}"
            hits = sum(_term_count(text.lower(), alias.lower()) for alias in entry["aliases"])
            if hits:
                mentions += hits
                sentence = _sentence_with(text, entry["aliases"]) or text[:160]
                evidence.append({"snippet": sentence[:200], "title": result.get("title", ""),
                                 "url": result.get("url", "")})
        if mentions:
            found.append({**entry, "mentions": mentions, "evidence": evidence[:3],
                          "source_kind": "web"})
    found.sort(key=lambda item: (-item["mentions"], [e["key"] for e in FACTOR_KB].index(item["key"])))
    return found


def _builtin_factors() -> list[dict[str, Any]]:
    return [{**entry, "mentions": 0, "evidence": [], "source_kind": "builtin"}
            for entry in FACTOR_KB]


# ---------------------------------------------------------------- 字段对齐

def match_factors(factors: list[dict[str, Any]], columns, target_col: str | None
                  ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """把候选因素映射到上传数据里的真实列；返回 (已对齐, 未覆盖)。"""
    cols = [str(c) for c in columns]
    suffix = target_col.split("@", 1)[1] if target_col and "@" in str(target_col) else None
    matched: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    used: set[str] = set()
    for factor in factors:
        found = None
        for alias in factor.get("column_aliases", []):
            a = alias.lower()
            for col in cols:
                if col == target_col or col in used:
                    continue
                if suffix and "@" in col and col.split("@", 1)[1] != suffix:
                    continue
                low = col.lower()
                base = low.split("@", 1)[0]
                is_match = (base == a or base.startswith(a + "_") or a in base) if a.isascii() else (a in low)
                if factor["key"] == "wind" and ("gust" in low or "阵风" in col):
                    is_match = False
                if is_match:
                    found = col
                    break
            if found:
                break
        if found:
            used.add(found)
            matched.append({"key": factor["key"], "factor": factor["name"], "column": found,
                            "mentions": factor.get("mentions", 0),
                            "source_kind": factor.get("source_kind", "web"),
                            "mechanism": factor.get("mechanism", "")})
        else:
            missing.append({"key": factor["key"], "factor": factor["name"],
                            "mentions": factor.get("mentions", 0),
                            "source_kind": factor.get("source_kind", "web"),
                            "mechanism": factor.get("mechanism", ""),
                            "reason": "数据中没有对应字段或可派生列"})
    return matched, missing


# ---------------------------------------------------------------- 主入口

def build_weather_web(question: str, frame: pd.DataFrame, target_col: str | None = None,
                      outdir: str | None = None, timeout: float | None = None,
                      provider: str | None = None,
                      search_fn: Callable[..., tuple[list[dict[str, str]], dict[str, Any]]] | None = None
                      ) -> dict[str, Any]:
    """天气场景检索主入口：搜索 -> 抽取候选因素 -> 对齐数据字段 -> 返回可落盘结构。"""
    started = time.monotonic()
    col_names = [str(c) for c in frame.columns]
    target = target_col if target_col in col_names else None
    target_canon = _canon_of_column(target) if target else None
    if target is None:
        target, target_canon = detect_target(question, col_names)
    target_cn = TARGET_CN.get(target_canon or "", "") or (target or "")
    intent = "factors" if is_factor_question(question) else "general"
    queries = build_queries(question, target_cn, intent)

    search = search_fn or _search_web
    raw_results: list[dict[str, str]] = []
    attempts: list[dict[str, Any]] = []
    provider_used = ""
    search_error = ""
    for query in queries:
        try:
            results, meta = search(query, timeout=timeout, provider=provider)
        except Exception as exc:
            results, meta = [], {"provider": "", "attempts": [
                {"provider": "search", "error": f"{type(exc).__name__}: {exc}"[:200]}]}
        attempts.extend(meta.get("attempts") or [])
        if results and not provider_used:
            provider_used = meta.get("provider", "")
        raw_results.extend(results)
    filtered = _filter_results(raw_results, target_cn, intent)

    notes: list[str] = []
    if filtered:
        status = "ok"
        results_out = filtered
        if target_canon == "temperature":
            factors = _extract_factors(filtered)
            if not factors and intent == "factors":
                factors = _builtin_factors()
                notes.append("检索结果未命中已知气温因素词，候选因素改用内置天气知识库，来源仍见检索结果表。")
        else:
            factors = []
        if intent == "factors" and target_canon != "temperature":
            notes.append("当前天气知识词典仅覆盖气温的影响因素；其他要素只展示检索资料，不自动抽取候选因素。")
        if not intent == "factors":
            notes.append("本次为一般性检索：结果作为背景资料展示，不自动转成统计检验。")
    else:
        status = "fallback_offline"
        results_out = []
        errors = [a.get("error") for a in attempts if a.get("error")]
        search_error = "；".join(e for e in errors if e)[:300]
        provider_used = "内置天气知识库（未联网或检索失败）"
        factors = _builtin_factors() if target_canon == "temperature" and intent == "factors" else []
        notes.append("无法访问互联网、检索失败或返回结果与问题不相关，已回退到内置天气知识库；"
                     "候选因素仅供对照，不代表实时网页内容。")
        if raw_results and not filtered:
            notes.append("检索返回了结果，但均未命中目标要素或气象领域词，已丢弃，不当作资料来源。")
        if search_error:
            notes.append("检索错误：" + search_error)

    matched, missing = match_factors(factors, col_names, target)
    if status == "ok" and target_canon == "temperature" and factors and all(
            f.get("source_kind") == "builtin" for f in factors):
        provider_used = provider_used or "内置天气知识库（检索未命中）"
    candidates = [m["column"] for m in matched if m.get("column") != target][:5]

    block: dict[str, Any] = {
        "status": status,
        "question": question,
        "intent": intent,
        "target_column": target,
        "target_name": target_cn or target,
        "target_canon": target_canon,
        "queries": queries,
        "provider": provider_used or "未获取到搜索结果",
        "retrieved_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_ms": round((time.monotonic() - started) * 1000),
        "attempts": attempts,
        "results": results_out,
        "factors": [{k: f.get(k) for k in ("key", "name", "mentions", "mechanism", "source_kind")}
                    for f in factors],
        "factor_evidence": [{"key": f["key"], "name": f["name"], "evidence": f.get("evidence", [])}
                            for f in factors if f.get("evidence")],
        "matched": matched,
        "missing": missing,
        "derived": [{"factor": "日变化 / 季节", "note": _DERIVED_NOTE}],
        "analysis_candidates": candidates,
        "notes": notes + [
            "外部检索资料只作为候选因素与背景参考，不作为数据证据；数值结论必须由本地数据计算与检验得出。",
            "检索结果随时间变化，本次结果已保存为快照；复算/重放不重新联网。",
        ],
    }
    if outdir:
        path = Path(outdir) / "weather_web.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(block, ensure_ascii=False, indent=2), encoding="utf-8")
        block["snapshot_file"] = str(path)
    return block


# ---------------------------------------------------------------- 报告渲染

def _md_cell(text: Any, limit: int = 140) -> str:
    s = str(text or "").replace("\n", " ").replace("|", "／").strip()
    return s if len(s) <= limit else s[:limit - 1] + "…"


def render_markdown(block: dict[str, Any]) -> list[str]:
    if not block:
        return []
    lines = ["## 1b. 外部检索资料（天气场景）", ""]
    mode = ("联网搜索" if block.get("status") == "ok"
            else "离线回退（未取得网页结果）")
    lines.append(f"- 检索方式：{mode}；来源：{block.get('provider', '—')}")
    lines.append(f"- 检索词：{'；'.join('`' + q + '`' for q in block.get('queries', [])) or '—'}")
    lines.append(f"- 获取时间：{block.get('retrieved_at', '—')}")
    if block.get("target_name"):
        lines.append(f"- 目标要素：{block.get('target_name')}")
    lines.append("")
    results = block.get("results") or []
    if results:
        lines.append("### 检索结果")
        lines.append("")
        rows = []
        for item in results[:8]:
            title = _md_cell(item.get("title", ""), 60)
            url = item.get("url", "")
            link = f"[{title}]({url})" if url and url.startswith("http") else title
            rows.append([link, _md_cell(item.get("snippet", ""), 140)])
        lines.append("| 来源 | 摘要 |")
        lines.append("|---|---|")
        lines += [f"| {a} | {b} |" for a, b in rows]
        lines.append("")
    matched = block.get("matched") or []
    missing = block.get("missing") or []
    derived = block.get("derived") or []
    if matched or missing or derived:
        lines.append("### 候选因素与数据字段对齐")
        lines.append("")
        lines.append("| 因素 | 状态 | 数据字段 / 说明 | 机制 |")
        lines.append("|---|---|---|---|")
        for item in matched:
            lines.append(f"| {_md_cell(item['factor'], 30)} | 已对齐 | `{item['column']}` | {_md_cell(item.get('mechanism', ''), 80)} |")
        for item in missing:
            lines.append(f"| {_md_cell(item['factor'], 30)} | 数据未覆盖 | {_md_cell(item.get('reason', ''), 60)} | {_md_cell(item.get('mechanism', ''), 80)} |")
        for item in derived:
            lines.append(f"| {_md_cell(item['factor'], 30)} | 时间派生 | {_md_cell(item.get('note', ''), 80)} | — |")
        lines.append("")
        if block.get("missing"):
            lines.append("> 未覆盖因素不能写成“本数据发现”：只有数据里存在的列才能进入计算与检验。")
            lines.append("")
    notes = block.get("notes") or []
    if notes:
        lines += [f"> {n}" for n in notes[:6]]
        lines.append("")
    return lines


def _esc(value: Any) -> str:
    return html_lib.escape(str(value if value is not None else ""))


def render_html(block: dict[str, Any]) -> str:
    if not block:
        return ""
    mode = ("联网搜索" if block.get("status") == "ok" else "离线回退（未取得网页结果）")
    queries = "；".join(block.get("queries") or []) or "—"
    parts = ['<section class="section"><div class="section-number">WEB / WEATHER</div>',
             '<h2>外部检索资料（天气场景）</h2>',
             '<p class="muted">检索方式：' + _esc(mode) + ' ｜ 来源：' + _esc(block.get("provider", "—"))
             + ' ｜ 检索词：' + _esc(queries) + ' ｜ 获取时间：' + _esc(block.get("retrieved_at", "—"))
             + (' ｜ 目标要素：' + _esc(block.get("target_name")) if block.get("target_name") else '')
             + '</p>']
    results = block.get("results") or []
    if results:
        parts.append('<div class="table-wrap"><table><thead><tr><th>来源</th><th>摘要</th></tr></thead><tbody>')
        for item in results[:8]:
            title = _esc(item.get("title", ""))
            url = item.get("url", "")
            link = (f'<a href="{_esc(url)}" target="_blank" rel="noreferrer">{title}</a>'
                    if url.startswith("http") else title)
            parts.append(f'<tr><td>{link}</td><td>{_esc(item.get("snippet", ""))}</td></tr>')
        parts.append('</tbody></table></div>')
    matched = block.get("matched") or []
    missing = block.get("missing") or []
    derived = block.get("derived") or []
    if matched or missing or derived:
        parts.append('<h3>候选因素与数据字段对齐</h3>'
                     '<div class="table-wrap"><table><thead><tr><th>因素</th><th>状态</th>'
                     '<th>数据字段 / 说明</th><th>机制</th></tr></thead><tbody>')
        for item in matched:
            parts.append(f'<tr><td>{_esc(item["factor"])}</td><td>已对齐</td>'
                         f'<td><code>{_esc(item["column"])}</code></td><td>{_esc(item.get("mechanism", ""))}</td></tr>')
        for item in missing:
            parts.append(f'<tr><td>{_esc(item["factor"])}</td><td>数据未覆盖</td>'
                         f'<td>{_esc(item.get("reason", ""))}</td><td>{_esc(item.get("mechanism", ""))}</td></tr>')
        for item in derived:
            parts.append(f'<tr><td>{_esc(item["factor"])}</td><td>时间派生</td>'
                         f'<td>{_esc(item.get("note", ""))}</td><td>—</td></tr>')
        parts.append('</tbody></table></div>')
        if missing:
            parts.append('<p class="notice">未覆盖因素不能写成“本数据发现”：只有数据里存在的列才能进入计算与检验。'
                         '如需检验这些因素，需要补充对应观测字段。</p>')
    notes = block.get("notes") or []
    if notes:
        parts.append('<div class="prose"><ul>' + ''.join(f'<li>{_esc(n)}</li>' for n in notes[:6]) + '</ul></div>')
    parts.append('</section>')
    return ''.join(parts)
