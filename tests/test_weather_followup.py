from pathlib import Path

import pandas as pd
import pytest

from mtsa.code_report import render_code_report
from mtsa.models import AnalysisResult
from mtsa.weather_factor_tool import weather_factor_evidence


def test_weather_factor_evidence_and_month_filter(tmp_path):
    source = Path(__file__).resolve().parents[1] / 'fixtures/real_weather/r01_berlin_hourly_2024/data.csv'
    df = pd.read_csv(source, parse_dates=['timestamp']).set_index('timestamp')
    candidates = ['humidity', 'pressure', 'wind_speed', 'rainfall']
    full = weather_factor_evidence(df, 'temperature', candidates, [])
    summer = weather_factor_evidence(df, 'temperature', candidates, [6, 7, 8])
    assert full['metrics']['ts.factor.n:temperature']['value'] == len(df)
    assert summer['metrics']['ts.factor.n:temperature']['value'] == df.index.month.isin([6, 7, 8]).sum()
    assert [row['候选因素'] for row in summer['tables']['逐项因素判断']] == candidates
    assert len(summer['charts']) == 2
    step = {'id': 's1', 'action': 'weather_factors', 'outcome': 'ok',
            'parameters': {'target': 'temperature', 'candidates': candidates, 'months': []},
            'result': full}
    context = {'question': '影响温度的因素有哪些', 'dataset_note': '柏林小时天气样例',
               'rows_original': len(df), 'rows_prepared': len(df),
               'time_start': str(df.index[0]), 'time_end': str(df.index[-1]),
               'scene': 'weather', 'missing': {}, 'quality': {}}
    result = AnalysisResult(request_id='test', run_id='test', status='succeeded', data={
        'research': {'model': 'test', 'plan': None, 'terminate_reason': 'model_finished',
                     'steps': [step], 'sections': [], 'reviews': []}})
    render_code_report(result, context, tmp_path)
    report = (tmp_path/'report.html').read_text(encoding='utf8')
    assert '候选因素整体提供了多少信息' in report and '各因素分别贡献了什么' in report
    assert report.count('气象背景与待验证解释') == 1
    assert report.index('气象背景与待验证解释') < report.index('<h2>图表与计算分析</h2>')
    assert '如果该列记录的是相对湿度' in report
    assert report.count('id="s1.chart') == 2
    metric = full['metrics']['ts.factor.delta_r2:temperature~humidity']['value']
    assert f'{metric:.6g}<a class="citation"' in report
    assert '温度是由湿度造成' not in report
    cross_station = df.rename(columns={'temperature': 'temperature@A', 'humidity': 'humidity@B'})
    with pytest.raises(ValueError, match='同一站点'):
        weather_factor_evidence(cross_station, 'temperature@A', ['humidity@B'], [])
