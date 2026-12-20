# -*- coding: utf-8 -*-
"""并入主线后的加固回归：命名聚合/常用内置、重复失败保护、表格证据与结构性数字。"""
import numpy as np
import pandas as pd
import pytest

from mtsa._code_worker import check_code
from mtsa.code_agent import ReportSection, execute_code, run_research, validate_sections


class _Client:
    model = 'offline-scripted'

    def __init__(self, responses):
        self._it = iter(responses)

    def chat_json(self, system, user):
        return next(self._it)


def test_worker_accepts_named_aggregation_and_common_constructions():
    frame = pd.DataFrame({'temperature': [10., 12., 14., 16.]},
                         index=pd.date_range('2024-01-01', periods=4, freq='h'))
    code = '''def analyze(df):
    d = df[['temperature']].copy()
    d['month'] = d.index.month
    d['doy'] = d.index.dayofyear
    tr = slice(0, 2)
    m = d.groupby('month').agg(t_mean=('temperature','mean'), n=('temperature','count')).reset_index()
    rows = [r['t_mean'] for _, r in m.iterrows() if r['n'] > 0]
    step = int(np.ceil(len(d) / 800))
    z = [x for x in rows if x > 0]
    for value in z:
        if value < 0:
            continue
    p = float(2 * stats.t.sf(abs(0.5), df=3))
    return {'metrics': {'月均温': {'value': float(np.mean(z)), 'unit': '°C', 'method': '按月聚合后均值'}},
            'tables': {}, 'charts': [], 'notes': [str(p)]}
'''
    check_code(code, list(frame.columns))
    out = execute_code(code, frame)
    assert out['metrics']['月均温']['value'] == pytest.approx(13.0)


def test_worker_still_rejects_lambda_aggregation():
    bad = '''def analyze(df):
    x = df.groupby(df.index.month).agg({'temperature': lambda s: s.mean()})
    return {'metrics': {'m': {'value': float(x.iloc[0, 0]), 'unit': '', 'method': 'x'}}}
'''
    with pytest.raises(ValueError):
        check_code(bad, ['temperature'])


def test_repeated_same_failing_code_stops(tmp_path):
    bad = 'def analyze(df):\n    import os\n    return {}\n'
    action = {'purpose': '尝试计算', 'code': bad}
    cont = {'decision': 'continue', 'reason': '代码执行失败，需修改', 'step_complete': False,
            'next_analysis': '修正后重试'}
    plan = {'goal': '验证失败保护', 'target_columns': ['temperature'], 'steps': ['计算均值']}
    client = _Client([plan, action, cont, action, cont, action])
    frame = pd.DataFrame({'temperature': [1., 2., 3.]},
                         index=pd.date_range('2024-01-01', periods=3, freq='h'))
    trace = run_research(frame, {'numeric_columns': ['temperature']}, client, tmp_path)
    assert trace['terminate_reason'] == 'model_error'
    assert len(trace['steps']) == 3
    assert '同一代码已失败' in trace['error']


def _steps():
    return [{'id': 's1', 'outcome': 'ok', 'result': {
        'metrics': {'均温': {'value': 13.0, 'unit': '°C'}},
        'tables': {'分月': [{'月': 10, '均值': 0.51}, {'月': 11, '均值': 0.62}]},
        'charts': [{'title': '均值', 'kind': 'bar', 'x': ['10', '11'], 'y': [0.51, 0.62]}],
    }}]


def test_validate_sections_accepts_table_refs_and_structural_literals():
    section = ReportSection.model_validate({
        'title': '分月均值',
        'paragraph': '第 1 折与 10、11 月接近；10 月均值 {{s1.tables.分月[0].均值}}°C，总体均值 {{s1.metrics.均温}}°C。',
        'evidence_refs': ['s1.tables.分月[0].均值', 's1.metrics.均温'],
        'chart_ids': ['s1.chart1'],
        'chart_reading': '横轴为滚动折 1 至 5，纵轴为均值；10、11、12 月差异不大。',
        'limitation': '仅描述该样本，p<0.05 也仅作参考校准。',
    })
    validate_sections([section], _steps())


def test_validate_sections_still_rejects_unbound_decimal():
    section = ReportSection.model_validate({
        'title': '分月均值',
        'paragraph': '均值上升到 0.75°C。',
        'evidence_refs': ['s1.metrics.均温'],
        'chart_ids': ['s1.chart1'],
        'chart_reading': '横轴为月份。',
        'limitation': '仅描述。',
    })
    with pytest.raises(ValueError):
        validate_sections([section], _steps())


def test_placeholders_autobind_to_section_evidence():
    # 模型常把占位符写进正文却漏列 evidence_refs；占位符本身就是显式绑定，应自动并入而非拒绝。
    section = ReportSection.model_validate({
        'title': '分月均值',
        'paragraph': '10 月均值 {{s1.tables.分月[0].均值}}°C，总体均值 {{s1.metrics.均温}}°C。',
        'evidence_refs': ['s1.metrics.均温'],
        'chart_ids': ['s1.chart1'],
        'chart_reading': '横轴为月份。',
        'limitation': '仅描述。',
    })
    validate_sections([section], _steps())
    assert section.evidence_refs == ['s1.metrics.均温', 's1.tables.分月[0].均值']


def test_unknown_placeholder_names_offending_ref():
    section = ReportSection.model_validate({
        'title': '分月均值',
        'paragraph': '均值 {{s1.chart1.y[0]}}，总体 {{s1.metrics.不存在}}。',
        'evidence_refs': [],
        'chart_ids': ['s1.chart1'],
        'chart_reading': '横轴为月份。',
        'limitation': '仅描述。',
    })
    with pytest.raises(ValueError) as exc:
        validate_sections([section], _steps())
    assert 's1.metrics.不存在' in str(exc.value) or 's1.chart1.y[0]' in str(exc.value)


def test_limitation_section_may_mention_structural_percent():
    section = ReportSection.model_validate({
        'title': '局限与边界',
        'paragraph': '留出评估只按时间切分一次，后 20% 样本集中在年末；结论仅限本数据。',
        'evidence_refs': [], 'chart_ids': [], 'chart_reading': '', 'limitation': '仅描述。',
    })
    validate_sections([section, ReportSection.model_validate({
        'title': '均值', 'paragraph': '总体均值 {{s1.metrics.均温}}°C。',
        'evidence_refs': ['s1.metrics.均温'], 'chart_ids': ['s1.chart1'],
        'chart_reading': '横轴为月份。', 'limitation': '仅描述。',
    })], _steps())
