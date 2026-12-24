"""真实调用暴露的代码兼容问题与图文交付验收。"""
import pandas as pd
import pytest

from mtsa.code_agent import execute_code, run_research
from .test_code_agent import CODE, ScriptedClient, finish, plan


def test_local_calculation_helpers_and_discard_variable():
    code = '''def analyze(df):
    def average(values):
        return float(values.mean())
    value, _ = (average(df['temperature']), 0)
    return {'metrics': {'均温': {'value': value, 'method': '有效样本均值'}}}
'''
    result = execute_code(code, pd.DataFrame({'temperature': [10., 14.]}))
    assert result['metrics']['均温']['value'] == 12


def test_public_column_attributes_are_normalized_without_opening_arbitrary_attributes():
    code = '''def analyze(df):
    d = df.copy()
    d['centered'] = d.temperature - d.temperature.mean()
    return {'metrics': {'中心化均值': {'value': float(d.centered.mean()), 'method': '去均值'}}}
'''
    assert execute_code(code, pd.DataFrame({'temperature': [10., 14.]}))['metrics']['中心化均值']['value'] == 0
    with pytest.raises(ValueError):
        execute_code(code.replace('d.temperature', 'np.ctypeslib'), pd.DataFrame({'temperature': [10., 14.]}))


def test_missing_requested_charts_cannot_be_reported_as_complete(tmp_path):
    code = "def analyze(df):\n    return {'metrics': {'均温': {'value': float(df['temperature'].mean()), 'method': '均值'}}}"
    answer = finish()
    answer['sections'][0]['chart_ids'] = []
    client = ScriptedClient([plan(), {'purpose': '计算', 'code': code}, answer])
    trace = run_research(pd.DataFrame({'temperature': [1., 2.]}),
        {'question': '生成图表并分析温度', 'numeric_columns': ['temperature']}, client, tmp_path, max_rounds=1)
    assert trace['terminate_reason'] != 'model_finished'


def test_chart_reading_is_prose_and_linked_to_actual_evidence(tmp_path):
    from mtsa.code_report import render_code_report
    from mtsa.models import AnalysisResult, Conclusion, Evidence
    frame = pd.DataFrame({'temperature': [10., 12., 14., 16.]}, index=pd.date_range('2024-01-01', periods=4, freq='h'))
    answer = finish()
    answer['sections'][0]['chart_reading'] = '折线图展示样本内的温度上升；平均水平为 {{s1.metrics.均温}}，上升形态本身不能确定原因。'
    client = ScriptedClient([plan(), {'purpose': '检查变化', 'code': CODE}, answer])
    trace = run_research(frame, {'numeric_columns': ['temperature']}, client, tmp_path/'trace')
    assert trace['terminate_reason'] == 'model_finished'
    result = AnalysisResult(request_id='test', run_id='test', status='succeeded', data={'research': trace},
        conclusions=[Conclusion(conclusion_id='c1', category='温度', text='')],
        evidence=[Evidence(evidence_id='e1', claim='', code_ref='trace')])
    context = {'question': '温度如何变化', 'dataset_note': '测试数据', 'rows_original': 4, 'rows_prepared': 4,
               'time_start': '2024-01-01', 'time_end': '2024-01-01', 'scene': 'weather',
               'missing': {'temperature': 1}, 'quality': {'issues': []}}
    render_code_report(result, context, tmp_path)
    html = (tmp_path/'report.html').read_text(encoding='utf8')
    assert '结合图表的分析' in html and '平均水平为 13' in html
    headings = ('问题解读', '背景与数据说明', '整体分析', '图表与计算分析', '计算依据')
    locations = [html.index(f'<h2>{title}</h2>') for title in headings]
    assert locations == sorted(locations)
    assert html.index('Plotly.newPlot') < html.index('折线图展示样本内')
    assert '查看计算代码与执行记录' in html


def test_report_does_not_duplicate_unit_written_after_placeholder(tmp_path):
    from mtsa.code_report import render_code_report
    from mtsa.models import AnalysisResult, Conclusion, Evidence
    frame = pd.DataFrame({'temperature': [10., 12., 14., 16.]},
                         index=pd.date_range('2024-01-01', periods=4, freq='h'))
    answer = finish()
    answer['sections'][0]['paragraph'] = '平均温度为 {{s1.metrics.均温}}摄氏度。'
    client = ScriptedClient([plan(), {'purpose': '检查均温', 'code': CODE}, answer])
    trace = run_research(frame, {'numeric_columns': ['temperature']}, client, tmp_path/'trace')
    trace['steps'][0]['result']['metrics']['均温']['unit'] = '摄氏度'
    result = AnalysisResult(request_id='test', run_id='test', status='succeeded', data={'research': trace},
        conclusions=[Conclusion(conclusion_id='c1', category='温度', text='')],
        evidence=[Evidence(evidence_id='e1', claim='', code_ref='trace')])
    context = {'question': '平均温度', 'dataset_note': '测试数据', 'rows_original': 4,
               'rows_prepared': 4, 'time_start': '2024-01-01', 'time_end': '2024-01-01',
               'scene': 'weather', 'missing': {}, 'quality': {'issues': []}}
    render_code_report(result, context, tmp_path)
    assert '平均温度为 13摄氏度。' in (tmp_path/'report.html').read_text(encoding='utf8')
    assert '摄氏度摄氏度' not in result.conclusions[0].text


def test_helper_does_not_bypass_file_permission():
    code = 'def analyze(df):\n    def helper():\n        return open("secret")\n    return helper()'
    with pytest.raises(ValueError):
        execute_code(code, pd.DataFrame({'temperature': [1.]}))


def test_report_only_error_is_repaired_without_recomputing(tmp_path):
    invalid = finish()
    invalid['sections'][0]['chart_reading'] = ''
    correct = finish()
    correct['sections'].append({'title': '局限与边界', 'paragraph': '样本中的关联不能证明因果，还需要独立观测与更充分的控制。',
                                'limitation': '未包含外部天气系统信息。'})
    client = ScriptedClient([plan(), {'purpose': '计算并绘图', 'code': CODE}, invalid, correct])
    frame = pd.DataFrame({'temperature': [10., 12., 14., 16.]}, index=pd.date_range('2024-01-01', periods=4, freq='h'))
    trace = run_research(frame, {'numeric_columns': ['temperature']}, client, tmp_path)
    assert trace['terminate_reason'] == 'model_finished'
    assert len(trace['steps']) == 1 and len(trace['reviews']) == 2
    assert client.requests[-1]['report_feedback']


def test_numeric_claim_cannot_hide_in_unreferenced_limitations():
    from mtsa.code_agent import ReportSection, validate_sections
    step = {'id': 's1', 'outcome': 'ok', 'result': {'metrics': {'均温': {'value': 13}}, 'charts': [{}]}}
    section = ReportSection.model_validate(finish()['sections'][0])
    bad = ReportSection(title='局限', paragraph='气温上涨了999度。', limitation='待验证')
    with pytest.raises(ValueError):
        validate_sections([section, bad], [step])


def test_report_resolves_placeholders_in_review_trail_and_limitations(tmp_path):
    from mtsa.code_report import render_code_report
    from mtsa.models import AnalysisResult, Conclusion, Evidence
    frame = pd.DataFrame({'temperature': [10., 12., 14., 16.]}, index=pd.date_range('2024-01-01', periods=4, freq='h'))
    cont = {'decision': 'continue', 'reason': '初步均值 {{s1.metrics.均温}}，继续核查边界',
            'step_complete': True, 'next_analysis': '补充局限说明'}
    answer = finish()
    answer['sections'][0]['limitation'] = '短样本，均值 {{s1.metrics.均温}} 仅作描述。'
    client = ScriptedClient([plan(), {'purpose': '计算均值', 'code': CODE}, cont,
                             {'purpose': '补算均值', 'code': CODE}, answer])
    trace = run_research(frame, {'numeric_columns': ['temperature']}, client, tmp_path/'trace')
    assert trace['terminate_reason'] == 'model_finished'
    result = AnalysisResult(request_id='test', run_id='test', status='succeeded', data={'research': trace},
        conclusions=[Conclusion(conclusion_id='c1', category='温度', text='')],
        evidence=[Evidence(evidence_id='e1', claim='', code_ref='trace')])
    context = {'question': '温度如何变化', 'dataset_note': '测试数据', 'rows_original': 4, 'rows_prepared': 4,
               'time_start': '2024-01-01', 'time_end': '2024-01-01', 'scene': 'weather',
               'missing': {'temperature': 1}, 'quality': {'issues': []}}
    render_code_report(result, context, tmp_path)
    html = (tmp_path/'report.html').read_text(encoding='utf8')
    import re
    assert not re.search(r'\{\{[^{}<>]{1,80}\}\}', html)  # plotly 自身 JS 含 {{，这里只查模型占位符
    assert '初步均值 13，继续核查边界' in html
    assert '短样本，均值 13 仅作描述' in html
