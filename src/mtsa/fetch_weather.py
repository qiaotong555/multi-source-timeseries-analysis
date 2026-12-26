# -*- coding: utf-8 -*-
"""受控天气取数：从 Open-Meteo Archive API 下载小时数据并保存快照。

只负责下载、字段映射与来源留痕；不调用模型、不改分析逻辑。
产物 CSV 可像普通输入文件一样传给 `mtsa run`，快照为只读分析输入。
"""
from __future__ import annotations

import hashlib
import json
import urllib.parse
import urllib.request
from datetime import datetime, timezone as dt_timezone
from pathlib import Path
from typing import Any

import pandas as pd

API_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY = ("temperature_2m,relative_humidity_2m,surface_pressure,"
          "wind_speed_10m,precipitation")
COLUMN_MAP = {
    "temperature_2m": "temperature",
    "relative_humidity_2m": "humidity",
    "surface_pressure": "pressure",
    "wind_speed_10m": "wind_speed",
    "precipitation": "rainfall",
}
LICENSE = "Open-Meteo data: CC BY 4.0 (https://open-meteo.com/en/license)"


def fetch_weather(lat: float, lon: float, start: str, end: str,
                  out_path: str | Path, station: str | None = None,
                  timezone: str = "Europe/Berlin", timeout: float = 30.0) -> dict[str, Any]:
    """下载指定经纬度/日期的小时天气，写入 CSV 与 .meta.json 快照。"""
    params = {
        "latitude": f"{float(lat):.4f}",
        "longitude": f"{float(lon):.4f}",
        "start_date": str(start),
        "end_date": str(end),
        "hourly": HOURLY,
        "timezone": timezone or "auto",
    }
    url = API_URL + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "mtsa-weather-fetch/0.1 (research)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    data = json.loads(raw.decode("utf-8"))
    hourly = data.get("hourly") or {}
    times = hourly.get("time") or []
    if not times:
        raise ValueError("数据源未返回小时序列，请检查经纬度与日期范围")
    if len(times) > 9000:
        raise ValueError(f"小时序列过长（{len(times)} 行），建议缩小日期范围")
    frame = pd.DataFrame({"timestamp": [str(t) for t in times],
                          "station": [station or f"{float(lat):.2f},{float(lon):.2f}"] * len(times)})
    values = data.get("hourly_units") or {}
    for api_name, column in COLUMN_MAP.items():
        series = hourly.get(api_name)
        if not isinstance(series, list) or len(series) != len(times):
            raise ValueError(f"数据源缺少或长度不一致的字段：{api_name}")
        frame[column] = series
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False, encoding="utf-8-sig")
    digest = hashlib.sha1(out.read_bytes()).hexdigest()
    meta = {
        "source": "Open-Meteo Archive API",
        "url": url,
        "license": LICENSE,
        "latitude": float(lat), "longitude": float(lon),
        "station": station or f"{float(lat):.2f},{float(lon):.2f}",
        "start": str(start), "end": str(end), "timezone": timezone or "auto",
        "fetched_at": datetime.now(dt_timezone.utc).isoformat(timespec="seconds"),
        "rows": len(frame),
        "columns": list(frame.columns),
        "hourly_units": values,
        "csv": str(out.resolve()),
        "csv_sha1": digest,
        "raw_response_sha1": hashlib.sha1(raw).hexdigest(),
    }
    meta_path = out.with_name(out.stem + ".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    meta["meta_path"] = str(meta_path.resolve())
    return meta
