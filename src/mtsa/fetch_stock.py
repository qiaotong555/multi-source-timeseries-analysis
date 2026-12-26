# -*- coding: utf-8 -*-
"""受控股票取数：从腾讯证券行情接口下载 A 股日线并保存快照。

只负责下载、字段规范化与来源留痕；不调用模型、不改分析逻辑。
产物 CSV 可像普通输入文件一样传给 `mtsa run`，快照为只读分析输入。

边界：公开行情接口，非交易所直连；前/后复权价按取数日折算，与历史原始成交价
可能不同；仅供学习研究，不构成投资建议。
"""
from __future__ import annotations

import hashlib
import json
import re
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone as dt_timezone
from pathlib import Path
from typing import Any

import pandas as pd

KLINE_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
ADJUST = {
    "qfq": ("qfq", "qfqday", "前复权"),
    "hfq": ("hfq", "hfqday", "后复权"),
    "none": ("day", "day", "不复权"),
}
MAX_SPAN_DAYS = 7305       # 约 20 年
CHUNK_DAYS = 500           # 分段请求，单段交易日约 350 < 接口 640 上限
API_ROW_CAP = 640
DISCLAIMER = ("公开行情接口（腾讯证券行情），仅供学习研究，不构成投资建议；"
              "行情数据版权归来源方所有，商用需获授权")


def resolve_symbol(symbol: str) -> tuple[str, str, str]:
    """把 600519 / sh600519 / 600519.SH 统一为 (腾讯代码, 六位代码, 交易所)。"""
    raw = re.sub(r"\s+", "", str(symbol or "")).lower()
    m = re.fullmatch(r"(sh|sz|bj)(\d{6})", raw)
    if m:
        prefix, code = m.group(1), m.group(2)
    else:
        m = re.fullmatch(r"(\d{6})(?:\.(sh|sz|bj))?", raw)
        if not m:
            raise ValueError("股票代码格式应为 6 位数字，如 600519、sz000001，或带前缀 sh600519")
        code, prefix = m.group(1), m.group(2)
        if not prefix:
            if code.startswith(("92", "83", "87", "43")):
                prefix = "bj"
            elif code[0] in "569":
                prefix = "sh"
            else:
                prefix = "sz"
    return f"{prefix}{code}", code, {"sh": "SH", "sz": "SZ", "bj": "BJ"}[prefix]


def _windows(d0: date, d1: date):
    step = timedelta(days=CHUNK_DAYS)
    cur = d0
    while cur <= d1:
        nxt = min(d1, cur + step - timedelta(days=1))
        yield cur, nxt
        cur = nxt + timedelta(days=1)


def fetch_stock(symbol: str, start: str, end: str, out_path: str | Path,
                adjust: str = "qfq", timeout: float = 30.0) -> dict[str, Any]:
    """下载 A 股日线，写 CSV（utf-8-sig）与 .meta.json 快照。"""
    sym_key, code, exchange = resolve_symbol(symbol)
    adjust = str(adjust or "qfq").lower()
    if adjust not in ADJUST:
        raise ValueError("复权方式仅支持 qfq（前复权）、hfq（后复权）、none（不复权）")
    try:
        d0, d1 = date.fromisoformat(str(start)), date.fromisoformat(str(end))
    except ValueError:
        raise ValueError("日期格式应为 YYYY-MM-DD") from None
    if d1 < d0:
        raise ValueError("结束日期不能早于起始日期")
    if (d1 - d0).days > MAX_SPAN_DAYS:
        raise ValueError(f"日期跨度过长（{(d1 - d0).days} 天），单次最多约 20 年")

    fq_param, fq_key, fq_label = ADJUST[adjust]
    rows_by_date: dict[str, tuple[float, float, float, float, float]] = {}
    raw_parts: list[bytes] = []
    chunks: list[dict[str, Any]] = []
    first_url = None

    for a, b in _windows(d0, d1):
        param = f"{sym_key},day,{a.isoformat()},{b.isoformat()},{API_ROW_CAP},{fq_param}"
        url = KLINE_URL + "?" + urllib.parse.urlencode({"param": param})
        if first_url is None:
            first_url = url
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0 (compatible; mtsa-stock-fetch/0.1; research)",
            "Referer": "https://gu.qq.com/",
        })
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"行情接口返回无法解析：{exc}") from None
        if not isinstance(data, dict) or data.get("code") not in (0, "0", None):
            msg = data.get("msg") if isinstance(data, dict) else ""
            raise ValueError(f"行情接口返回错误：{msg or '未知错误'}")
        node = (data.get("data") or {}).get(sym_key)
        series = node.get(fq_key) if isinstance(node, dict) else None
        series = series or []
        if not isinstance(series, list):
            raise ValueError("行情接口字段格式异常")
        if len(series) >= API_ROW_CAP:
            raise ValueError("单段返回达到 640 行上限，可能被截断，请缩小日期范围")
        for item in series:
            if not isinstance(item, (list, tuple)) or len(item) < 6:
                raise ValueError("行情记录格式异常（至少需要日期、开、收、高、低、量 6 列）")
            day = str(item[0])[:10]
            try:
                o, c, h, l, v = (float(item[1]), float(item[2]), float(item[3]),
                                 float(item[4]), float(item[5]))
            except (TypeError, ValueError):
                raise ValueError(f"行情数值无法解析：{item[0]}") from None
            if day < a.isoformat() or day > b.isoformat():
                continue
            if day in rows_by_date:
                continue  # 窗口边界重复行只保留一次
            rows_by_date[day] = (o, h, l, c, round(v * 100.0, 4))  # 接口成交量单位为手，换算为股
        raw_parts.append(raw)
        chunks.append({"url": url, "rows": len(series),
                       "raw_sha1": hashlib.sha1(raw).hexdigest()})

    if not rows_by_date:
        raise ValueError("行情接口未返回日线数据，请检查股票代码、日期范围（停牌/未上市/已退市）")
    if len(rows_by_date) > 10000:
        raise ValueError(f"日线行数过多（{len(rows_by_date)} 行），请缩小日期范围")

    frame = pd.DataFrame([
        {"timestamp": day, "symbol": f"{code}.{exchange}",
         "open": vals[0], "high": vals[1], "low": vals[2], "close": vals[3],
         "volume": vals[4]}
        for day, vals in sorted(rows_by_date.items())
    ])
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False, encoding="utf-8-sig")
    digest = hashlib.sha1(out.read_bytes()).hexdigest()
    meta = {
        "source": "腾讯证券行情接口（web.ifzq.gtimg.cn）",
        "url": first_url,
        "disclaimer": DISCLAIMER,
        "symbol": f"{code}.{exchange}", "code": code, "exchange": exchange,
        "adjust": adjust, "adjust_label": fq_label,
        "start": d0.isoformat(), "end": d1.isoformat(),
        "fetched_at": datetime.now(dt_timezone.utc).isoformat(timespec="seconds"),
        "rows": len(frame), "columns": list(frame.columns),
        "units": {"open": "元", "high": "元", "low": "元", "close": "元",
                  "volume": "股（接口原始单位为手，已×100）"},
        "price_note": f"{fq_label}价格按取数日折算，与历史原始成交价可能不同",
        "chunks": chunks,
        "csv": str(out.resolve()),
        "csv_sha1": digest,
        "raw_response_sha1": hashlib.sha1(b"".join(raw_parts)).hexdigest(),
    }
    meta_path = out.with_name(out.stem + ".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    meta["meta_path"] = str(meta_path.resolve())
    return meta
