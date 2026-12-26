"""结论摘要、统计口径自检与报告可读性（表格/编号/格式）回归。"""
import pandas as pd
import pytest

from mtsa.code_agent import ReportSection, validate_sections, validate_summary
from mtsa.code_report import _axis_label, render_code_report
from mtsa.models import AnalysisResult, Conclusion, Evidence
from .test_code_agent import ScriptedClient, plan


CODE = '''def analyze(df):
    s = df['temperature'].dropna()
    dates = s.index.astype(str).tolist()
    return {'metrics': {
                '均温': {'value': float(s.mean()), 'unit': '摄氏度', 'method': '算术均值'},
                '趋势检验p值': {'value': 0.0004, 'unit': '', 'method': '线性回归斜率检验'},
                '自相关检验p值': {'value': 0.21, 'unit': '', 'method': '滞后一阶自相关检验'}},
            'tables': {'每日统计': [{'日期': dates[0], '均值': float(s.mean())}]},
            'charts': [{'title': '温度变化', 'kind': 'line', 'x': dates,
                        'y': s.tolist(), 'y_label': '温度'}]}
'''


def _finish(summary=True):
    answer = {'decision': 'finish', 'reason': '已计算温度和检验',
              'sections': [{'title': '温度水平与变化',
                            'paragraph': '平均温度为 {{s1.metrics.均温}}摄氏度，每日均值见 {{s1.tables.每日统计[0].均值}}。',
                            'evidence_refs': ['s1.metrics.均温'], 'chart_ids': ['s1.chart1'],
                            'chart_reading': '温度在样本内上升，趋势检验显著（p 值 {{s1.metrics.趋势检验p值}}）。',
                            'limitation': '短样本只作描述。'}]}
    if summary:
        answer['summary'] = ['样本平均温度为 {{s1.metrics.均温}}摄氏度。',
                             '趋势检验显著，p 值为 {{s1.metrics.趋势检验p值}}。',
                             '短样本不能外推到其他时段。']
    return answer


def _run(tmp_path, answer):
    from mtsa.code_agent import run_research
    frame = pd.DataFrame({'temperature': [10., 12., 14., 16.]},
                         index=pd.date_range('2024-01-01', periods=4, freq='h'))
    client = ScriptedClient([plan(), {'purpose': '计算温度与检验', 'code': CODE}, answer])
    return run_research(frame, {'numeric_columns': ['temperature']}, client, tmp_path, max_rounds=1)


def _report(trace, tmp_path):
    result = AnalysisResult(request_id='test', run_id='run-extras', status='succeeded',
        data={'research': trace}, datasets=[{'sha256': 'abcdef1234567890'}],
        conclusions=[Conclusion(conclusion_id='c1', category='温度', text='')],
        evidence=[Evidence(evidence_id='e1', claim='', code_ref='trace')])
    context = {'question': '温度如何变化', 'dataset_note': '测试数据', 'rows_original': 4,
               'rows_prepared': 4, 'time_start': '2024-01-01', 'time_end': '2024-01-01',
               'scene': 'weather', 'missing': {}, 'quality': {'issues': []}}
    render_code_report(result, context, tmp_path)
    return (tmp_path/'report.html').read_text(encoding='utf8')


def test_report_contains_summary_figure_numbers_tables_and_self_check(tmp_path):
    trace = _run(tmp_path/'trace', _finish())
    assert trace['terminate_reason'] == 'model_finished'
    assert trace['summary'][0].startswith('样本平均温度')
    html = _report(trace, tmp_path)
    assert '<h2>结论摘要</h2>' in html
    assert '图 1 · 温度变化' in html
    assert '<h2>数据表</h2>' in html and '<th>均值</th>' in html
    assert '&lt;0.001' in html                    # p 值可读格式
    assert '<h2>统计口径自检</h2>' in html
    assert '多重比较校正' in html and '未说明多重比较校正' in html
    assert '方法前提/假设' in html and '阈值/窗口敏感性' in html
    assert '数据 SHA1：' in html and '报告版本：' in html and '生成时间：' in html


def test_multi_paragraph_section_renders_separate_paragraphs(tmp_path):
    answer = _finish()
    answer['sections'][0]['paragraph'] = (
        '第一段给出证据：平均温度为 {{s1.metrics.均温}}摄氏度。\n\n'
        '第二段说明解释边界：样本有限，需要结合外部数据进一步验证。')
    trace = _run(tmp_path/'trace', answer)
    assert trace['terminate_reason'] == 'model_finished'
    html = _report(trace, tmp_path)
    assert '<p>第一段给出证据' in html and '<p>第二段说明解释边界' in html


def test_axis_label_marks_unknown_unit():
    assert _axis_label('温度', '数值', is_y=True) == '温度（原始单位）'
    assert _axis_label('温度（℃）', '数值', is_y=True) == '温度（℃）'
    assert _axis_label('占比', '数值', is_y=True) == '占比'
    assert _axis_label('', '时间 / 序号') == '时间 / 序号'


def test_finish_without_summary_is_rejected(tmp_path):
    from mtsa.code_agent import run_research
    frame = pd.DataFrame({'temperature': [10., 12., 14., 16.]},
                         index=pd.date_range('2024-01-01', periods=4, freq='h'))
    bad = _finish(summary=False)
    client = ScriptedClient([plan(), {'purpose': '计算', 'code': CODE}, bad, bad, bad])
    trace = run_research(frame, {'numeric_columns': ['temperature']}, client, tmp_path, max_rounds=1)
    assert trace['terminate_reason'] == 'model_error'
    assert not trace['sections']
    assert any('结论摘要' in r.get('reason', '') for r in trace['reviews'])


def test_summary_rejects_hardcoded_or_unknown_values():
    step = {'id': 's1', 'outcome': 'ok', 'result': {
        'metrics': {'均温': {'value': 13, 'method': '均值'}}, 'tables': {}, 'charts': [{}]}}
    with pytest.raises(ValueError):
        validate_summary(['平均温度为 999 摄氏度。'], [step])
    with pytest.raises(ValueError):
        validate_summary(['平均温度为 {{s1.metrics.不存在}}。'], [step])
    with pytest.raises(ValueError):
        validate_summary([], [step])


def test_significant_claim_requires_pvalue_evidence():
    step = {'id': 's1', 'outcome': 'ok', 'result': {
        'metrics': {'均温': {'value': 13, 'unit': '', 'method': '均值'},
                    '趋势检验p值': {'value': 0.0004, 'unit': '', 'method': '回归斜率检验'}},
        'tables': {}, 'charts': [{}]}}
    base = {'title': '趋势', 'paragraph': '温度变化显著，均值为 {{s1.metrics.均温}}。',
            'evidence_refs': ['s1.metrics.均温'], 'chart_ids': ['s1.chart1'],
            'chart_reading': '折线随时间上升。', 'limitation': '短样本。'}
    with pytest.raises(ValueError, match='显著'):
        validate_sections([ReportSection.model_validate(base)], [step])
    ok = dict(base)
    ok['paragraph'] = '温度变化显著（p 值 {{s1.metrics.趋势检验p值}}），均值为 {{s1.metrics.均温}}。'
    validate_sections([ReportSection.model_validate(ok)], [step])


def test_report_separates_background_findings_and_unverified_explanations(tmp_path):
    answer = _finish()
    answer["domain_background"] = "背景：湿度与辐射收支有关。[w1:1]"
    answer["unverified_explanations"] = "云量可能影响温度，但数据缺少云量，尚未验证。"
    trace = _run(tmp_path, answer)
    html = _report(trace, tmp_path)
    assert "领域背景（外部资料与一般机制）" in html
    assert "背景：湿度与辐射收支有关。" in html
    assert "尚未验证的解释与验证方向" in html
    assert "数据缺少云量" in html
    assert trace["domain_background"] == answer["domain_background"]
