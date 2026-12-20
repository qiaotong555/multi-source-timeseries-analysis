"""阅读版报告须图文同页、离线可用，且保留证据与输入转义。"""
from pathlib import Path
import json
import plotly.graph_objects as go
import pytest
from mtsa.html_report import render_html_report


@pytest.fixture
def saved_result(tmp_path):
    path=tmp_path/'fig_01_wx_corr.html'
    go.Figure(go.Scatter(x=[1,2],y=[2,4])).write_html(path,include_plotlyjs='cdn')
    return {'status':'succeeded','run_id':'run_html', 'created_at':'2026-12-05',
        'datasets':[{'row_count':2,'dataset_note':'教学样例'}],
        'data':{'plan':{'scene_id':'weather','question':'温度与湿度是否一起变化',
            'target_columns':['temperature','humidity'],'analyses':['corr'],'parameters':{}},
            'clean':{'rows':2,'operations':[]},'metrics':[
                {'metric_id':'ts.corr:temperature~humidity','name':'Pearson相关系数',
                 'column':'temperature~humidity','value':.8,'method':'pearson','formula':'corr(x,y)'}],
            'quality':{'issues':[]},'scenario_metrics':[]},
        'artifacts':[{'artifact_id':'art_fig_wx_corr','kind':'figure_interactive',
            'path':str(path),'title':'温湿度相关矩阵','fields':['temperature','humidity']}],
        'conclusions':[{'category':'相关性','text':'两变量在样本中呈正相关，不能由此推断因果',
            'evidence_ids':['ev_corr'],'limitations':'仅限当前样本'}],
        'evidence':[{'evidence_id':'ev_corr','metric_ids':['ts.corr:temperature~humidity'],
            'artifact_ids':['art_fig_wx_corr'],'data_refs':[]}], 'warnings':[]}


def test_report_combines_text_interactive_chart_and_evidence(tmp_path,saved_result):
    artifact=render_html_report(saved_result,tmp_path)
    assert artifact.kind=='report_html'
    text=Path(artifact.path).read_text(encoding='utf8')
    assert '温度与湿度是否一起变化' in text
    assert '两变量在样本中呈正相关' in text and 'Plotly.newPlot' in text
    assert 'ts.corr:temperature~humidity' in text and '<details' in text
    assert '<script src=' not in text
    assert '打印 / 保存为 PDF' in text
    # 库源码含地图资源的默认URL常量；普通图表不请求它，关键是没有外部脚本标签。
    assert 'window.Plotly' in text


def test_report_escapes_user_and_model_text(tmp_path,saved_result):
    saved_result['data']['plan']['question']='<img src=x onerror=alert(1)>'
    saved_result['conclusions'][0]['text']='<script>alert("claim")</script>'
    saved_result['data']['agent']={'assessment':{'findings':[{'interpretation':'<b>模型文字</b>',
        'metric_ids':['ts.corr:temperature~humidity']}],'limitations':['需核查'],'next_data':[]}}
    text=Path(render_html_report(saved_result,tmp_path).path).read_text(encoding='utf8')
    assert '<img src=x' not in text and '<script>alert(' not in text
    assert '&lt;img' in text and '&lt;b&gt;模型文字' in text


def test_missing_chart_is_visible_and_does_not_invent_a_result(tmp_path,saved_result):
    Path(saved_result['artifacts'][0]['path']).unlink()
    text=Path(render_html_report(saved_result,tmp_path).path).read_text(encoding='utf8')
    assert '图表文件不可用' in text
    assert '两变量在样本中呈正相关' in text


def test_report_never_reads_chart_outside_output_directory(tmp_path,saved_result):
    elsewhere=tmp_path.parent/'outside_chart.html'
    elsewhere.write_text('<body>SECRET_OUTSIDE</body>',encoding='utf8')
    saved_result['artifacts'][0]['path']=str(elsewhere)
    text=Path(render_html_report(saved_result,tmp_path).path).read_text(encoding='utf8')
    assert 'SECRET_OUTSIDE' not in text and '图表文件不可用' in text


def test_empty_results_are_not_described_as_no_anomalies(tmp_path,saved_result):
    saved_result['artifacts']=[]
    saved_result['conclusions']=[]
    text=Path(render_html_report(saved_result,tmp_path).path).read_text(encoding='utf8')
    assert '尚未形成可支持的文字结论' in text and '本次没有可展示的图表' in text


@pytest.mark.parametrize('stale_html',[False,True])
def test_existing_task_can_get_readable_report_without_recomputing(tmp_path,saved_result,stale_html):
    from fastapi.testclient import TestClient
    from mtsa.api import create_app,RunRecord
    source=tmp_path/'result.json'
    original=json.dumps(saved_result,ensure_ascii=False)
    source.write_text(original,encoding='utf8')
    app=create_app('report-test',db_path='off')
    record=RunRecord(run_id='api_legacy_report',question='相关性分析',input_path='unchanged.csv',
        mode='pipeline',out_dir=str(tmp_path),status='succeeded',artifacts=[])
    if stale_html:
        (tmp_path/'report.html').write_text('<html>old layout</html>',encoding='utf8')
        record.artifacts=[{'name':'report.html','kind':'report_html','bytes':23}]
    with TestClient(app) as client:
        app.state.records[record.run_id]=record
        url='/api/v1/analyses/api_legacy_report/artifacts/report_reading.html'
        assert client.get(url).status_code==401
        assert (tmp_path/'report.html').exists()==stale_html
        response=client.get(url,headers={'X-API-Token':'report-test'})
        assert response.status_code==200
        assert 'Plotly.newPlot' in response.text
        assert '数据来源与分析口径' in response.text
        assert response.headers['cache-control']=='no-store'
        assert source.read_text(encoding='utf8')==original
        assert any(a['name']=='report_reading.html' for a in record.artifacts)
        if stale_html:
            assert (tmp_path/'report.html').read_text(encoding='utf8')=='<html>old layout</html>'


def test_known_example_can_get_readable_report_without_rewriting_source(tmp_path,saved_result,monkeypatch):
    from fastapi.testclient import TestClient
    from mtsa.web import create_web_app
    example=tmp_path/'artifacts/defense_agent_02'
    example.mkdir(parents=True)
    chart=Path(saved_result['artifacts'][0]['path'])
    (example/chart.name).write_text(chart.read_text(encoding='utf8'),encoding='utf8')
    original=json.dumps(saved_result,ensure_ascii=False)
    (example/'result.json').write_text(original,encoding='utf8')
    monkeypatch.chdir(tmp_path)
    with TestClient(create_web_app('report-test',db_path='off')) as client:
        response=client.get('/web/example/artifacts/report.html',headers={'X-API-Token':'report-test'})
        assert response.status_code==200 and 'Plotly.newPlot' in response.text
    assert (example/'result.json').read_text(encoding='utf8')==original


def test_report_is_paragraph_first_with_inline_source_numbers(tmp_path,saved_result):
    import re
    text=Path(render_html_report(saved_result,tmp_path).path).read_text(encoding='utf8')
    assert '数据来源与分析口径' in text and '围绕问题的分析' in text
    assert '<div class="metric-strip">' not in text
    refs=re.findall(r'href="#source-(\d+)"',text)
    assert refs and all(f'id="source-{n}"' in text for n in refs)
    assert 'id="report-review"' in text
