"""受控天气取数：下载、字段映射与快照元数据（不访问真实网络）。"""
import json

import pandas as pd
import pytest

from mtsa import fetch_weather as fw


class _Resp:
    def __init__(self, payload):
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_fetch_weather_writes_csv_and_snapshot_meta(tmp_path, monkeypatch):
    payload = {
        "hourly_units": {"temperature_2m": "°C", "relative_humidity_2m": "%",
                         "surface_pressure": "hPa", "wind_speed_10m": "km/h",
                         "precipitation": "mm"},
        "hourly": {
            "time": ["2024-01-01T00:00", "2024-01-01T01:00"],
            "temperature_2m": [5.2, 5.0],
            "relative_humidity_2m": [87, 88],
            "surface_pressure": [1000.2, 1000.1],
            "wind_speed_10m": [13.7, 14.1],
            "precipitation": [0.0, 0.2],
        },
    }
    monkeypatch.setattr(fw.urllib.request, "urlopen", lambda req, timeout=None: _Resp(payload))
    out = tmp_path / "berlin.csv"
    meta = fw.fetch_weather(52.52, 13.41, "2024-01-01", "2024-01-02", out, station="BER")
    frame = pd.read_csv(out, encoding="utf-8-sig")
    assert list(frame.columns) == ["timestamp", "station", "temperature", "humidity",
                                   "pressure", "wind_speed", "rainfall"]
    assert len(frame) == 2 and frame["station"].tolist() == ["BER", "BER"]
    assert frame["temperature"].tolist() == [5.2, 5.0]
    assert meta["rows"] == 2 and meta["source"] == "Open-Meteo Archive API"
    assert meta["hourly_units"]["temperature_2m"] == "°C"
    assert meta["csv_sha1"] and meta["raw_response_sha1"]
    saved = json.loads((tmp_path / "berlin.meta.json").read_text(encoding="utf-8"))
    assert saved["latitude"] == 52.52 and saved["csv"] == str(out.resolve())
    assert "archive-api.open-meteo.com" in saved["url"]
    assert "CC BY 4.0" in saved["license"]


def test_fetch_weather_rejects_empty_or_mismatched_payload(tmp_path, monkeypatch):
    monkeypatch.setattr(fw.urllib.request, "urlopen",
                        lambda req, timeout=None: _Resp({"hourly": {"time": []}}))
    with pytest.raises(ValueError):
        fw.fetch_weather(0, 0, "2024-01-01", "2024-01-01", tmp_path / "x.csv")
    payload = {"hourly": {"time": ["t1", "t2"], "temperature_2m": [1.0],
                          "relative_humidity_2m": [1, 1], "surface_pressure": [1, 1],
                          "wind_speed_10m": [1, 1], "precipitation": [1, 1]}}
    monkeypatch.setattr(fw.urllib.request, "urlopen", lambda req, timeout=None: _Resp(payload))
    with pytest.raises(ValueError):
        fw.fetch_weather(0, 0, "2024-01-01", "2024-01-01", tmp_path / "x.csv")
