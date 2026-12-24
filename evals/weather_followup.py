"""天气首轮与追问验收。默认使用预设模型响应，--live 使用已启动的服务。"""
import argparse
import json
from pathlib import Path
import re
import sys
import time
import urllib.request
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
SOURCE = ROOT / 'fixtures/real_weather/r01_berlin_hourly_2024/data.csv'
QUESTION = '影响温度的因素有哪些？请根据数据说明每个候选因素的判断依据。'
FOLLOWUP = '沿用原报告的候选变量，只看夏季六月至八月，降雨的判断有什么变化？'
CANDIDATES = ['humidity', 'pressure', 'wind_speed', 'rainfall']


class ScriptedWeatherModel:
    model = 'offline-scripted-weather-eval'

    def chat_json(self, system, user):
        payload = json.loads(user)
        if 'task' not in payload:
            return {'goal': '比较环境变量对温度的同期统计解释', 'target_columns': ['temperature'],
                    'steps': ['建立时间背景基准并逐项检验留出表现']}
        followup = bool(payload['task'].get('parent_report'))
        if 'previous_steps' in payload:
            if not payload['previous_steps']:
                return {'tool': 'weather_factors', 'purpose': '检验时间背景之外的候选关联',
                        'target': 'temperature', 'candidates': CANDIDATES, 'months': [6, 7, 8] if followup else []}
            return {'purpose': '补算温度与湿度的原始同期相关', 'code': """def analyze(df):
    d = df[['temperature', 'humidity']].dropna()
    return {'metrics': {'总体相关': {'value': float(d['temperature'].corr(d['humidity'])), 'method': '共同有效小时的 Pearson 相关'}}}
"""}
        steps = payload['steps']
        if not followup and len(steps) == 1:
            return {'decision': 'continue', 'reason': '需要原始相关作为未控制背景的描述性对照',
                    'next_analysis': '补算总体温湿度相关'}
        scope = '夏季时段' if followup else '全年时段'
        sections = []
        for row in steps[0]['result']['tables']['逐项因素判断']:
            field = row['候选因素']
            if followup and field != 'rainfall':
                continue
            beta = f's1.metrics.ts.factor.beta:temperature~{field}'
            delta = f's1.metrics.ts.factor.delta_r2:temperature~{field}'
            sections.append({'title': field+' 的判断', 'evidence_refs': [beta, delta], 'chart_ids': ['s1.chart2'],
                'paragraph': f"{scope}的拟合系数为 {{{{{beta}}}}}，移除该变量后留出表现差异为 {{{{{delta}}}}}。逐项判断为「{row['判断']}」。",
                'chart_reading': '横轴是候选因素，纵轴是移除相应因素后的留出表现差异。正值表示保留该变量在本次留出期有所帮助。',
                'limitation': '控制的是已有时间背景和候选变量。同期观察的关联仍受未观测天气过程影响。'})
        if followup:
            sections[0]['paragraph'] += '本轮使用原数据和同一组候选变量，限定在夏季。不同留出时段的数值应结合各自的样本口径比较。'
        else:
            sections.append({'title': '原始温湿度关联', 'evidence_refs': ['s2.metrics.总体相关'],
                'paragraph': '原始同期相关为 {{s2.metrics.总体相关}}。它提供未控制时间背景的对照。',
                'limitation': '原始相关包含共同周期及其他因素。'})
        if followup:
            summary = [sections[0]['paragraph'], '不同时段与样本口径下的系数和留出差异不能直接外推。']
        else:
            summary = ['控制时间背景后，各候选因素与温度的关系需结合逐项移除对照和留出表现判断。',
                       '未控制时间背景时，温度与湿度的原始同期相关为 {{s2.metrics.总体相关}}。']
        return {'decision': 'finish', 'reason': '已有逐项留出对照和关联系数',
                'summary': summary, 'sections': sections}


def run_case(request, offline=False):
    note = '柏林2024年小时历史天气，Open-Meteo 项目样本'
    if offline:
        note += '。离线验收使用预设模型响应，计算在实际数据上执行。'
    first = request('/api/v1/analyses', {'input_path': str(SOURCE), 'question': QUESTION, 'mode': 'agent',
        'scene_id': 'weather', 'code_agent': True, 'dataset_note': note})

    def wait(run):
        for _ in range(360):
            state = request(run['status_url'])
            if state['status'] not in ('queued', 'running', 'cancel_requested'):
                if state['status'] != 'succeeded':
                    raise RuntimeError(json.dumps(state, ensure_ascii=False))
                return request(run['result_url'])
            time.sleep(1)
        raise TimeoutError(run['run_id'])

    print('首轮', first['run_id'], flush=True)
    original = wait(first)
    second = request(first['status_url'] + '/followup', {'question': FOLLOWUP})
    print('追问', second['run_id'], flush=True)
    followup = wait(second)
    assert followup['data']['parent_report']['run_id'] == first['run_id']
    assert followup['datasets'][0]['sha256'] == original['datasets'][0]['sha256']
    assert request(first['result_url']) == original
    if offline:
        first_steps = original['data']['research']['steps']
        assert [s['action'] for s in first_steps] == ['weather_factors', 'execute_analysis_code']
        assert original['data']['research']['reviews'][0]['decision'] == 'continue'
        assert followup['data']['research']['steps'][0]['parameters']['months'] == [6, 7, 8]
        assert '与上一轮的对照' in (Path(second['out_dir'])/'report.html').read_text(encoding='utf8')
        comparison = request('/api/v1/analyses/compare?baseline='+first['run_id']+'&candidate='+second['run_id'])
        assert comparison['dataset_relation'] == 'same'
        assert comparison['rows'] and all(row['metric_id'].startswith('ts.factor.') for row in comparison['rows'])
        humidity = next(row for row in comparison['rows']
                        if row['metric_id'] == 'ts.factor.delta_r2:temperature~humidity')
        assert humidity['baseline_months'] == [] and humidity['candidate_months'] == [6, 7, 8]
        assert humidity['difference'] == humidity['candidate_value'] - humidity['baseline_value']
    for run, result in ((first, original), (second, followup)):
        report = Path(run['out_dir']) / 'report.html'
        assert report.is_file()
        steps = result['data']['research']['steps']
        print(json.dumps({'run': run['run_id'], 'report': str(report.resolve()),
              'actions': [(s['action'], s['outcome']) for s in steps],
              'factors': [s['result']['tables']['逐项因素判断'] for s in steps
                          if s['action']=='weather_factors' and s['outcome']=='ok']}, ensure_ascii=False), flush=True)
    return first, second


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true')
    args = parser.parse_args()
    if args.live:
        base = 'http://127.0.0.1:8765'
        with urllib.request.urlopen(base+'/', timeout=5) as response:
            token = json.loads(re.search(r'const TOKEN=(.*?);', response.read().decode('utf8')).group(1))

        def request(path, body=None):
            req = urllib.request.Request(base+path, data=None if body is None else json.dumps(body).encode('utf8'),
                                         headers={'X-API-Token': token, 'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=10) as response:
                return json.load(response)

        if not request('/web/info')['model_ready']:
            raise RuntimeError('本地服务还没有模型配置')
        run_case(request)
    else:
        from fastapi.testclient import TestClient
        from mtsa.api import create_app
        from mtsa.engine import run_analysis
        model = ScriptedWeatherModel()
        folder = ROOT / 'artifacts/weather_followup_eval'
        folder.mkdir(parents=True, exist_ok=True)
        with patch('mtsa.api.OUT_ROOT', str(folder)), patch('mtsa.code_agent.client_from_env', return_value=model), \
             patch('mtsa.api.run_with_timeout', side_effect=lambda req, **kw: run_analysis(req, verbose=False)), \
             TestClient(create_app('weather-demo-local', db_path='off')) as client:
            def request(path, body=None):
                headers = {'X-API-Token': 'weather-demo-local'}
                response = client.get(path, headers=headers) if body is None else client.post(path, json=body, headers=headers)
                assert response.is_success, response.text
                return response.json()

            first, second = run_case(request, offline=True)
            (folder/'latest.json').write_text(json.dumps({'first': first, 'followup': second}, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
