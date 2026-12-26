"""本地网页入口：鉴权、已有成果和上传执行。测试不调用模型。"""
import time

import pytest

from fastapi.testclient import TestClient

from mtsa.web import create_web_app


def test_web_contract_and_authentication():
    with TestClient(create_web_app('web-test', db_path='off')) as client:
        page = client.get('/')
        assert page.status_code == 200
        assert '多源时序分析' in page.text
        assert client.get('/web/info').status_code == 401
        headers = {'X-API-Token': 'web-test'}
        info = client.get('/web/info', headers=headers).json()
        assert 'api_key' not in info
        assert isinstance(info['model_ready'], bool)
        assert client.get('/web/sample/weather', headers=headers).status_code == 200
        financial = client.get('/web/sample/financial', headers=headers)
        assert financial.status_code == 200 and 'net_income' in financial.text
        assert '历史分析与对比' in page.text
        assert client.get('/web/sample/invalid', headers=headers).status_code == 404
        assert client.get('/web/example/artifacts/../README.md', headers=headers).status_code == 404


@pytest.mark.parametrize("question", [
    "分析温度的趋势",
    "温度和湿度是否一起变化",
])
def test_upload_pipeline_result_and_artifact(monkeypatch, question):
    monkeypatch.setenv('MTSA_PLANNER', 'rule')
    with TestClient(create_web_app('web-test', db_path='off', run_timeout=120)) as client:
        headers = {'X-API-Token': 'web-test'}
        sample = client.get('/web/sample/weather', headers=headers)
        response = client.post('/api/v1/analyses/upload', headers=headers,
                               files={'file': ('demo.csv', sample.content, 'text/csv')},
                               data={'question': question, 'mode': 'pipeline', 'scene_id': 'weather'})
        assert response.status_code == 202, response.text
        task = response.json()
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            status = client.get(task['status_url'], headers=headers).json()
            if status['status'] not in ('queued', 'running', 'cancel_requested'):
                break
            time.sleep(.2)
        assert status['status'] == 'succeeded', status
        result = client.get(task['result_url'], headers=headers).json()
        assert result['status'] == 'succeeded'
        assert result['data']['metrics']
        # 默认（未开专项裁剪）按完整规则计划运行：全部数值列参与，不因问题只提温度而缩小。
        cols = result['data']['plan']['target_columns']
        assert {'temperature', 'humidity', 'pressure'} <= set(cols)
        assert not result['data']['plan']['parameters'].get('question_focus')
        report = client.get(task['status_url'] + '/artifacts/report.md', headers=headers)
        assert report.status_code == 200
        readable = client.get(task['status_url'] + '/artifacts/report.html', headers=headers)
        assert readable.status_code==200
        assert 'text/html' in readable.headers['content-type']
        assert question in readable.text and 'Plotly.newPlot' in readable.text


def test_web_fetch_weather_endpoint(monkeypatch, tmp_path):
    """网页取数接口：鉴权、参数校验，并把下载内容作为 CSV 返回前端。"""
    from mtsa import fetch_weather as fw

    def fake_fetch(lat, lon, start, end, out_path, station=None, timezone="Europe/Berlin"):
        out = __import__("pathlib").Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("timestamp,station,temperature,humidity,pressure,wind_speed,rainfall\n"
                       "2024-01-01T00:00,BER,5.2,87,1000.2,13.7,0.0\n", encoding="utf-8-sig")
        return {"station": station or "BER", "timezone": timezone, "rows": 1,
                "hourly_units": {"temperature_2m": "°C"}, "csv_sha1": "a" * 40,
                "csv": str(out)}

    monkeypatch.setattr(fw, "fetch_weather", fake_fetch)
    with TestClient(create_web_app("web-test", db_path="off")) as client:
        headers = {"X-API-Token": "web-test"}
        assert client.get("/web/fetch-weather?lat=52.52&lon=13.41&start=2024-01-01&end=2024-01-02").status_code == 401
        bad = client.get("/web/fetch-weather?lat=52.52&lon=13.41&start=2024-01-03&end=2024-01-01", headers=headers)
        assert bad.status_code == 400
        too_long = client.get("/web/fetch-weather?lat=52.52&lon=13.41&start=2020-01-01&end=2024-01-01", headers=headers)
        assert too_long.status_code == 400
        resp = client.get("/web/fetch-weather?lat=52.52&lon=13.41&start=2024-01-01&end=2024-01-02&station=BER", headers=headers)
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["filename"] == "BER_2024-01-01_2024-01-02.csv"
        assert "timestamp,station,temperature" in data["csv"]
        assert "Open-Meteo" in data["note"] and "°C" in data["note"]
        page = client.get("/").text
        assert "fetchBox" in page and "fetchBtn" in page and "/web/fetch-weather" in page


def test_web_fetch_stock_endpoint(monkeypatch):
    """股票取数接口：鉴权、参数校验，并返回可填入输入框的 CSV 文本。"""
    from mtsa import fetch_stock as fs

    def fake_fetch(symbol, start, end, out_path, adjust="qfq"):
        out = __import__("pathlib").Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("timestamp,symbol,open,high,low,close,volume\n"
                       "2024-01-02,600519.SH,1555.061,1558.251,1518.161,1525.071,3215600.0\n",
                       encoding="utf-8-sig")
        return {"symbol": "600519.SH", "adjust_label": "前复权", "rows": 1,
                "csv_sha1": "b" * 40, "price_note": "前复权价格按取数日折算",
                "disclaimer": "公开行情接口，仅供学习研究，不构成投资建议", "csv": str(out)}

    monkeypatch.setattr(fs, "fetch_stock", fake_fetch)
    with TestClient(create_web_app("web-test", db_path="off")) as client:
        headers = {"X-API-Token": "web-test"}
        assert client.get("/web/fetch-stock?symbol=600519&start=2024-01-01&end=2024-01-05").status_code == 401
        assert client.get("/web/fetch-stock?symbol=600519&start=2024-01-05&end=2024-01-01", headers=headers).status_code == 400
        assert client.get("/web/fetch-stock?symbol=600519&start=2000-01-01&end=2024-01-01", headers=headers).status_code == 400
        assert client.get("/web/fetch-stock?symbol=600519&start=2024-01-01&end=2024-01-05&adjust=bad", headers=headers).status_code == 400
        assert client.get("/web/fetch-stock?symbol=..%2F..&start=2024-01-01&end=2024-01-05", headers=headers).status_code == 400
        resp = client.get("/web/fetch-stock?symbol=600519&start=2024-01-01&end=2024-01-05&adjust=qfq", headers=headers)
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["filename"] == "stock_600519_2024-01-01_2024-01-05.csv"
        assert "timestamp,symbol,open" in data["csv"] and "600519.SH" in data["csv"]
        assert "腾讯" in data["note"] and "前复权" in data["note"] and "不构成投资建议" in data["note"]
        page = client.get("/").text
        assert "stockFetchBox" in page and "stockFetchBtn" in page and "/web/fetch-stock" in page
