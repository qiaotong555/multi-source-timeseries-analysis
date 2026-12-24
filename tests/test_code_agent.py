"""代码分析闭环：实际子进程执行，离线模型协议覆盖修复、补充和证据拒绝。"""
import json
from pathlib import Path

import pandas as pd
import pytest

from mtsa._code_worker import check_code
from mtsa.code_agent import ReportSection, _model_step, execute_code, run_research, validate_sections


CODE = '''def analyze(df):
    s = df['temperature'].dropna()
    return {'metrics': {'均温': {'value': float(s.mean()), 'unit': '', 'method': '有效温度样本算术均值'}},
            'charts': [{'title': '温度变化', 'kind': 'line', 'x': s.index.astype(str).tolist(), 'y': s.tolist()}]}
'''


class ScriptedClient:
    model = 'offline-scripted-protocol-test'

    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def chat_json(self, system, user):
        self.requests.append(json.loads(user))
        return next(self.responses)


@pytest.fixture
def frame():
    return pd.DataFrame({'temperature': [10., 12., 14., 16.]},
                        index=pd.date_range('2024-01-01', periods=4, freq='h'))


def plan():
    return {'goal': '检查温度水平及变化', 'target_columns': ['temperature'],
            'steps': ['计算有效样本均值与绘制时间变化']}


def finish(sid='s1'):
    return {'decision': 'finish', 'reason': '所需指标已计算，现有样本只能描述时间变化',
            'summary': ['有效观测的平均温度为 {{'+sid+'.metrics.均温}}。',
                        '样本内温度呈上升变化，幅度受观测时段限制。',
                        '短样本只支持描述，不能归因于外部因素。'],
            'sections': [{'title': '温度水平与变化',
                          'paragraph': '有效观测的平均温度为 {{'+sid+'.metrics.均温}}。图中呈上升变化；均值概括整体水平，不能单独说明变化原因。',
                          'evidence_refs': [sid+'.metrics.均温'], 'chart_ids': [sid+'.chart1'],
                          'chart_reading': '横轴表示观测时间，纵轴为温度。折线呈上升形态；这反映当前样本内的变化，不能单凭形态判断外部原因。',
                          'limitation': '短样本只支持描述，不能归因于外部因素。'}]}


def test_real_execution_and_determinism(frame):
    first = execute_code(CODE, frame)
    assert first['metrics']['均温']['value'] == 13
    assert execute_code(CODE, frame) == first
    assert len(first['charts'][0]['x']) == 4


@pytest.mark.parametrize('code', [
    'import os\ndef analyze(df):\n    return {}',
    'def analyze(df):\n    return open("secret")',
    'def analyze(df):\n    return df.to_csv("bad.csv")',
    'def analyze(df):\n    return df.__class__',
    'def analyze(df):\n    return pd.read_csv("secret")',
    'def analyze(df):\n    return eval("1")',
    'def analyze(df):\n    return np.random.rand(1)',
    'def analyze(df):\n    return [analyze(df)]',
    'def analyze(df):\n    return df.agg("to_pickle", "bad.pkl")',
])
def test_reject_dangerous_or_unbounded_capabilities(code):
    with pytest.raises(ValueError):
        check_code(code)


def test_error_is_sent_back_and_repaired(frame, tmp_path):
    client = ScriptedClient([plan(), {'purpose': '计算均温', 'code': CODE.replace("['temperature']", "['unknown']")},
        {'decision': 'continue', 'reason': '字段不存在', 'next_analysis': '改用temperature'},
        {'purpose': '修正字段并计算', 'code': CODE}, finish('s2')])
    trace = run_research(frame, {'numeric_columns': ['temperature']}, client, tmp_path)
    assert trace['terminate_reason'] == 'model_finished'
    assert [s['outcome'] for s in trace['steps']] == ['error', 'ok']
    assert 'unknown' in client.requests[2]['steps'][0]['error']
    assert (tmp_path/'s1.py').is_file() and (tmp_path/'s2.py').is_file()
    assert trace['steps'][1]['replay_match']


def test_invalid_plan_is_corrected_before_execution(frame, tmp_path):
    client = ScriptedClient([{**plan(), 'target_columns': ['unknown']}, plan(),
                             {'purpose': '计算均温', 'code': CODE}, finish()])
    trace = run_research(frame, {'numeric_columns': ['temperature']}, client, tmp_path)
    assert trace['terminate_reason'] == 'model_finished'
    assert '不存在的数值列' in client.requests[1]['plan_feedback']
    assert trace['plan']['steps'] == plan()['steps']
    assert len(trace['steps']) == 1


def test_plan_ignores_extra_explanation_but_keeps_validated_fields(frame, tmp_path):
    draft = {**plan(), 'limitations_note': '单位尚未确认',
             'target_columns_note': '仅分析温度'}
    client = ScriptedClient([draft, {'purpose': '计算均温', 'code': CODE}, finish()])
    trace = run_research(frame, {'numeric_columns': ['temperature']}, client, tmp_path)
    assert trace['terminate_reason'] == 'model_finished'
    assert trace['plan'] == {**plan(), 'hypotheses': []}
    assert len(client.requests) == 3


def test_all_planned_steps_execute_without_step_cap(frame, tmp_path, monkeypatch):
    planned = [f'分析项 {i}' for i in range(9)]
    monkeypatch.setattr('mtsa.code_agent.execute_code', lambda *args: {
        'metrics': {'均温': {'value': 13}}, 'charts': [{}]})
    action = {'purpose': '计算并绘图', 'code': CODE}
    responses = [{**plan(), 'steps': planned}, action,
        {'decision': 'continue', 'reason': '首项只完成一部分', 'step_complete': False,
         'next_analysis': '补齐首项'}]
    for _ in planned:
        responses.extend([action, finish()])
    client = ScriptedClient(responses)
    trace = run_research(frame, {'numeric_columns': ['temperature']}, client, tmp_path)
    assert trace['terminate_reason'] == 'model_finished'
    assert [s['planned_step'] for s in trace['steps']] == planned[:1] + planned
    assert all(s['outcome'] == 'ok' for s in trace['steps'])


def test_supplement_analysis_and_evidence_validation(frame, tmp_path):
    client = ScriptedClient([plan(), {'purpose': '初步计算', 'code': CODE},
        {'decision': 'continue', 'reason': '需要补充验证', 'next_analysis': '检查有效样本'},
        {'purpose': '补充分析', 'code': CODE}, finish('s2')])
    trace = run_research(frame, {'numeric_columns': ['temperature']}, client, tmp_path)
    assert len(trace['steps']) == 2
    assert trace['sections'][0]['evidence_refs'] == ['s2.metrics.均温']


def test_hallucinated_report_is_not_success(frame, tmp_path):
    invalid = finish()
    invalid['sections'][0]['paragraph'] = '平均温度是999。'
    client = ScriptedClient([plan(), {'purpose': '计算', 'code': CODE}, invalid, invalid, invalid])
    trace = run_research(frame, {'numeric_columns': ['temperature']}, client, tmp_path, max_rounds=1)
    assert trace['terminate_reason'] == 'model_error'
    assert not trace['sections']
    assert trace['reviews'][0]['decision'] == 'rejected'
    assert len(trace['steps']) == 1


def test_model_observation_keeps_evidence_without_full_chart_arrays():
    points = list(range(800))
    step = {'id': 's1', 'action': 'execute_analysis_code', 'outcome': 'ok',
            'result': {'metrics': {'均温': {'value': 13, 'unit': '', 'method': '平均值'}},
                       'tables': {}, 'notes': [], 'charts': [
                           {'title': '温度趋势', 'kind': 'line', 'x': points, 'y': points}]}}
    view = _model_step(step)
    assert view['result']['metrics']['均温']['value'] == 13
    chart = view['result']['charts'][0]
    assert chart['id'] == 's1.chart1' and chart['point_count'] == 800
    assert chart['extrema']['max']['y'] == 799
    assert len(chart['sample']) <= 13
    assert len(json.dumps(view)) < len(json.dumps(step)) / 5


def test_unknown_or_null_evidence_is_rejected():
    section = ReportSection.model_validate(finish()['sections'][0])
    with pytest.raises(ValueError):
        validate_sections([section], [])


def test_timeout_and_nonfinite_outputs(frame):
    with pytest.raises(Exception):
        execute_code(CODE, frame, timeout=.001)
    with pytest.raises(ValueError):
        execute_code(CODE.replace('float(s.mean())', 'float("nan")'), frame)


def test_worker_has_independent_watchdog(frame):
    import subprocess
    import sys
    import mtsa._code_worker as worker
    busy = 'def analyze(df):\n    value = 0\n    for i in range(10000000000):\n        value += i\n    return {}'
    payload = {'code': busy, 'frame': frame.to_json(orient='split'),
               'datetime_index': True, 'execution_timeout_s': .1}
    # 无需父调度器杀进程；子进程自行停止超长计算（包括导入时间）。
    completed = subprocess.run([sys.executable, '-I', worker.__file__],
        input=json.dumps(payload), text=True, capture_output=True, timeout=15)
    assert completed.returncode == 124


def test_engine_report_and_saved_scripts(monkeypatch, frame, tmp_path):
    from mtsa.engine import run_analysis
    from mtsa.models import AnalysisRequest
    client = ScriptedClient([plan(), {'purpose': '计算并画图', 'code': CODE}, finish()])
    monkeypatch.setattr('mtsa.code_agent.client_from_env', lambda: client)
    source = tmp_path/'data.csv'
    frame.rename_axis('timestamp').reset_index().to_csv(source, index=False)
    original = source.read_bytes()
    result = run_analysis(AnalysisRequest(request_id='code-test', input_path=str(source),
        question='温度如何变化', scene_id='weather', code_agent=True,
        dataset_note='离线协议测试数据，不是真实模型生成', output_dir=str(tmp_path/'out')), verbose=False)
    assert result.status == 'succeeded', result.error
    assert result.datasets[0]['mode'] == 'code_agent'
    assert result.data['research']['limits']['max_rounds'] is None
    assert source.read_bytes() == original
    report = (tmp_path/'out/report.html').read_text(encoding='utf8')
    assert '平均温度为 13' in report and 'Plotly.newPlot' in report
    assert '{{s1' not in result.conclusions[0].text
    assert '离线协议测试数据' in report
    assert all(Path(a.path).is_file() for a in result.artifacts)
    assert all(Path(a.path).parent == tmp_path/'out' for a in result.artifacts)
    assert (tmp_path/'out/code_s1.py').is_file()


def test_missing_model_fails_clearly(monkeypatch, frame, tmp_path):
    from mtsa.engine import run_analysis
    from mtsa.models import AnalysisRequest
    monkeypatch.setattr('mtsa.code_agent.client_from_env', lambda: None)
    source = tmp_path/'data.csv'
    frame.rename_axis('timestamp').reset_index().to_csv(source, index=False)
    result = run_analysis(AnalysisRequest(request_id='no-model', input_path=str(source),
        question='温度如何变化', scene_id='weather', code_agent=True,
        output_dir=str(tmp_path/'out')), verbose=False)
    assert result.status == 'failed'
    assert result.error.code == 'CODE_AGENT_UNAVAILABLE'


def test_code_agent_does_not_silently_use_legacy_replay(tmp_path):
    from mtsa.engine import run_analysis
    from mtsa.models import AnalysisRequest
    result = run_analysis(AnalysisRequest(request_id='invalid-options', input_path='unused.csv',
        question='分析', code_agent=True, replay_from='missing.json',
        output_dir=str(tmp_path/'out')), verbose=False)
    assert result.error.code == 'CODE_AGENT_OPTIONS'


def test_web_upload_code_agent_report_and_download(monkeypatch, frame, tmp_path):
    from fastapi.testclient import TestClient
    import mtsa.api as api
    from mtsa.engine import run_analysis
    from mtsa.web import create_web_app
    client = ScriptedClient([plan(), {'purpose': '网页分析计算', 'code': CODE}, finish()])
    monkeypatch.setattr('mtsa.code_agent.client_from_env', lambda: client)
    monkeypatch.setattr(api, 'OUT_ROOT', str(tmp_path/'api'))
    monkeypatch.setattr(api, 'run_with_timeout', lambda req, **kw: run_analysis(req, verbose=False))
    import time
    with TestClient(create_web_app('code-test', db_path='off')) as web:
        headers = {'X-API-Token': 'code-test'}
        response = web.post('/api/v1/analyses/upload', headers=headers,
            files={'file': ('input.csv', frame.rename_axis('timestamp').reset_index().to_csv(index=False), 'text/csv')},
            data={'question': '温度如何变化', 'scene_id': 'weather', 'mode': 'agent', 'code_agent': 'true'})
        assert response.status_code == 202
        urls = response.json()
        for _ in range(400):
            state = web.get(urls['status_url'], headers=headers).json()
            if state['status'] not in ('queued', 'running'):
                break
            time.sleep(.05)
        assert state['status'] == 'succeeded', state
        result = web.get(urls['result_url'], headers=headers).json()
        assert result['data']['mode'] == 'code_agent'
        base = urls['status_url']+'/artifacts/'
        assert '平均温度为 13' in web.get(base+'report.html', headers=headers).text
        assert web.get(base+'code_s1.py', headers=headers).status_code == 200
        assert web.get(base+'code_trace.json', headers=headers).status_code == 200
        assert web.get(base+'unlisted.py', headers=headers).status_code == 404
