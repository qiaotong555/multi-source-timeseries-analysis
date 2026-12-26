"""受控股票取数：下载、字段规范化与快照元数据（不访问真实网络）。"""
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest

from mtsa import fetch_stock as fs


class _Resp:
    def __init__(self, payload):
        self._raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _payload(sym_key, rows, key="qfqday"):
    return {"code": 0, "data": {sym_key: {key: rows}}}


def test_fetch_stock_writes_csv_and_snapshot_meta(tmp_path, monkeypatch):
    calls = []

    def fake_urlopen(req, timeout=None):
        calls.append((req.full_url, req.get_header("User-agent"), timeout))
        return _Resp(_payload("sh600519", [
            ["2024-01-02", "1555.061", "1525.071", "1558.251", "1518.161", "32156.000"],
            ["2024-01-03", "1521.171", "1534.061", "1535.281", "1516.391", "20229.000"],
        ]))

    monkeypatch.setattr(fs.urllib.request, "urlopen", fake_urlopen)
    out = tmp_path / "600519.csv"
    meta = fs.fetch_stock("600519", "2024-01-01", "2024-01-10", out)

    frame = pd.read_csv(out, encoding="utf-8-sig")
    assert list(frame.columns) == ["timestamp", "symbol", "open", "high", "low", "close", "volume"]
    assert frame["timestamp"].tolist() == ["2024-01-02", "2024-01-03"]
    assert frame["symbol"].tolist() == ["600519.SH"] * 2
    # 接口列序：date, open, close, high, low, volume（量单位为手 → 股）
    assert frame.loc[0, "open"] == pytest.approx(1555.061)
    assert frame.loc[0, "close"] == pytest.approx(1525.071)
    assert frame.loc[0, "high"] == pytest.approx(1558.251)
    assert frame.loc[0, "low"] == pytest.approx(1518.161)
    assert frame.loc[0, "volume"] == pytest.approx(3215600.0)

    assert meta["rows"] == 2 and meta["symbol"] == "600519.SH" and meta["adjust"] == "qfq"
    assert meta["source"].startswith("腾讯证券行情接口") and "不构成投资建议" in meta["disclaimer"]
    assert meta["csv_sha1"] and meta["raw_response_sha1"] and len(meta["chunks"]) == 1
    assert "前复权" in meta["price_note"] and meta["units"]["close"] == "元"
    saved = json.loads((tmp_path / "600519.meta.json").read_text(encoding="utf-8"))
    assert saved["csv"] == str(out.resolve()) and saved["code"] == "600519"
    assert saved["chunks"][0]["rows"] == 2
    url, ua, timeout = calls[0]
    q = parse_qs(urlparse(url).query)["param"][0]
    assert q == "sh600519,day,2024-01-01,2024-01-10,640,qfq"


@pytest.mark.parametrize("raw,expect", [
    ("600519", "sh600519"), ("SH600519", "sh600519"), ("600519.SH", "sh600519"),
    ("sz000001", "sz000001"), ("000001", "sz000001"), ("300750", "sz300750"),
    ("688981", "sh688981"), ("920002", "bj920002"), ("830799", "bj830799"),
])
def test_resolve_symbol(raw, expect):
    assert fs.resolve_symbol(raw)[0] == expect


@pytest.mark.parametrize("adjust,key,fq", [
    ("qfq", "qfqday", "qfq"), ("hfq", "hfqday", "hfq"), ("none", "day", "day"),
])
def test_fetch_stock_adjust_modes(tmp_path, monkeypatch, adjust, key, fq):
    urls = []

    def fake_urlopen(req, timeout=None):
        urls.append(req.full_url)
        return _Resp(_payload("sz000001", [
            ["2024-01-02", "10.0", "10.1", "10.2", "9.9", "100"],
        ], key=key))

    monkeypatch.setattr(fs.urllib.request, "urlopen", fake_urlopen)
    meta = fs.fetch_stock("000001", "2024-01-01", "2024-01-05", tmp_path / "x.csv", adjust=adjust)
    assert meta["adjust"] == adjust and meta["symbol"] == "000001.SZ"
    q = parse_qs(urlparse(urls[0]).query)["param"][0]
    assert q.endswith("," + fq)
    assert pd.read_csv(tmp_path / "x.csv", encoding="utf-8-sig")["volume"].iloc[0] == pytest.approx(10000.0)


def test_fetch_stock_splits_long_range_and_dedupes(tmp_path, monkeypatch):
    windows = []

    def fake_urlopen(req, timeout=None):
        param = parse_qs(urlparse(req.full_url).query)["param"][0]
        _, _, beg, end, _, _ = param.split(",")
        windows.append((beg, end))
        # 每段首尾各给一行，并在尾行落在下一段起点时制造一次重叠
        rows = [[beg, "10", "10.1", "10.2", "9.9", "100"],
                [end, "11", "11.1", "11.2", "10.8", "200"]]
        if beg > "2023-01-01":
            rows.insert(0, ["2023-01-01", "9", "9.1", "9.2", "8.9", "50"])  # 重复日期
        return _Resp(_payload("sh600519", rows))

    monkeypatch.setattr(fs.urllib.request, "urlopen", fake_urlopen)
    meta = fs.fetch_stock("600519", "2023-01-01", "2024-12-31", tmp_path / "long.csv")
    assert len(windows) == 2 and len(meta["chunks"]) == 2
    frame = pd.read_csv(tmp_path / "long.csv", encoding="utf-8-sig")
    assert frame["timestamp"].is_unique and frame["timestamp"].is_monotonic_increasing
    assert frame["timestamp"].iloc[0] == "2023-01-01"
    assert frame["timestamp"].iloc[-1] == "2024-12-31"


def test_fetch_stock_rejects_bad_inputs_and_payloads(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        fs.resolve_symbol("not-a-code")
    with pytest.raises(ValueError):
        fs.fetch_stock("600519", "2024-01-01", "2024-01-02", tmp_path / "x.csv", adjust="bad")
    with pytest.raises(ValueError):
        fs.fetch_stock("600519", "2024-01-03", "2024-01-01", tmp_path / "x.csv")
    with pytest.raises(ValueError):
        fs.fetch_stock("600519", "2000-01-01", "2024-12-31", tmp_path / "x.csv")

    def fake_urlopen(req, timeout=None):
        return _Resp({"code": 0, "data": {"sh600519": {"version": "1"}}})

    monkeypatch.setattr(fs.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(ValueError, match="未返回日线"):
        fs.fetch_stock("600519", "2024-01-01", "2024-01-10", tmp_path / "x.csv")

    monkeypatch.setattr(fs.urllib.request, "urlopen",
                        lambda req, timeout=None: _Resp(_payload("sh600519", [["2024-01-02", "1"]])))
    with pytest.raises(ValueError, match="格式异常"):
        fs.fetch_stock("600519", "2024-01-01", "2024-01-10", tmp_path / "x.csv")

    monkeypatch.setattr(fs.urllib.request, "urlopen",
                        lambda req, timeout=None: _Resp({"code": 1, "msg": "param error"}))
    with pytest.raises(ValueError, match="行情接口返回错误"):
        fs.fetch_stock("600519", "2024-01-01", "2024-01-10", tmp_path / "x.csv")

    # 返回达到接口上限：可能被截断，拒绝而不是悄悄少一段
    cap_rows = [[f"2024-01-02", "1", "1", "1", "1", "1"]] * 640
    monkeypatch.setattr(fs.urllib.request, "urlopen",
                        lambda req, timeout=None: _Resp(_payload("sh600519", cap_rows)))
    with pytest.raises(ValueError, match="640"):
        fs.fetch_stock("600519", "2024-01-01", "2024-01-10", tmp_path / "x.csv")
