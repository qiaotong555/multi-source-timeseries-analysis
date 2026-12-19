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
        assert client.get('/web/sample/invalid', headers=headers).status_code == 404
        assert client.get('/web/example/artifacts/../README.md', headers=headers).status_code == 404


@pytest.mark.parametrize("question,columns", [
    ("分析温度的趋势", ["temperature"]),
    ("温度和湿度是否一起变化", ["temperature", "humidity"]),
])
def test_upload_pipeline_result_and_artifact(monkeypatch, question, columns):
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
        assert result['data']['plan']['target_columns'] == columns
        if len(columns) == 2:
            assert result['data']['plan']['analyses'] == ['corr']
            assert len(result['data']['metrics']) == 2
            assert len([a for a in result['artifacts'] if a['kind'] == 'figure_interactive']) == 2
        report = client.get(task['status_url'] + '/artifacts/report.md', headers=headers)
        assert report.status_code == 200
        readable = client.get(task['status_url'] + '/artifacts/report.html', headers=headers)
        assert readable.status_code==200
        assert 'text/html' in readable.headers['content-type']
        assert question in readable.text and 'Plotly.newPlot' in readable.text
        if len(columns) == 2:
            assert '### 相关性' in report.text and 'wx_month' not in report.text
