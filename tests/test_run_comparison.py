import json

from fastapi.testclient import TestClient

from mtsa.api import RunRecord, _persist
from mtsa.web import create_web_app


def test_saved_reports_compare(tmp_path):
    headers = {'X-API-Token': 'test'}
    base = '/api/v1/analyses/compare'
    with TestClient(create_web_app('test', db_path=str(tmp_path / 'runs.sqlite'))) as client:
        for run, value, unit, scene in (
            ('api_000000000001', 12.0, '°C', 'weather'),
            ('api_000000000002', 15.0, '°C', 'weather'),
            ('api_000000000003', 60.0, '°F', 'weather'),
            ('api_000000000004', 15.0, '', 'stock'),
        ):
            folder = tmp_path / run
            folder.mkdir()
            (folder / 'result.json').write_text(json.dumps({
                'status': 'succeeded', 'data': {'plan': {'scene_id': scene}, 'metrics': [{
                    'metric_id': 'ts.mean:temperature', 'name': '均值', 'column': 'temperature',
                    'method': 'mean', 'formula': 'mean(x)', 'value': value, 'unit': unit,
                }]}, 'datasets': [{'sha1': 'fixture', 'row_count': 24}],
            }), encoding='utf-8')
            record = RunRecord(run, '均温', 'fixture', 'pipeline', str(folder),
                               kwargs={'scene_id': scene}, status='succeeded')
            client.app.state.records[run] = record
            _persist(client.app, record)

        history = client.get('/api/v1/analyses?status=succeeded', headers=headers).json()
        assert len(history['items']) == 4 and all(item['result_available'] for item in history['items'])
        assert {item['scene_id'] for item in history['items']} == {'weather', 'stock'}
        client.app.state.records.clear()  # 模拟服务重启后仅从数据库恢复
        baseline = 'api_000000000001'
        params = {'baseline': baseline, 'candidate': 'api_000000000002'}
        assert client.get(base, params=params).status_code == 401
        actual = client.get(base, params=params, headers=headers)
        assert actual.status_code == 200, actual.text
        assert actual.json()['rows'][0]['difference'] == 3
        assert actual.json()['dataset_relation'] == 'same'
        params['candidate'] = 'api_000000000003'
        row = client.get(base, params=params, headers=headers).json()['rows'][0]
        assert row['status'] == 'incompatible' and row['difference'] is None
        for other, expected in ((baseline, 422), ('api_000000000004', 409), ('missing', 404)):
            params['candidate'] = other
            assert client.get(base, params=params, headers=headers).status_code == expected
