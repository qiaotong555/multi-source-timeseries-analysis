"""研究计划、解释报告与追问恢复的离线集成验证。"""
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from mtsa.engine import run_analysis
from mtsa.models import AnalysisRequest
from .test_factor_analysis import make_case
from .helpers import make_stock_frame


@pytest.mark.parametrize('scene,question',[('weather','温度受哪些因素影响'),
                                          ('stock','分析收益和回撤，为什么会变化，不进行回测')])
def test_factor_report_has_comparison_evidence_and_chart(tmp_path,monkeypatch,scene,question):
    import mtsa.viz as viz
    monkeypatch.setattr(viz,'_export_png_batch',lambda *a:(False,'测试跳过静态导出'))
    monkeypatch.setattr(viz,'_export_png',lambda *a:(False,'测试跳过静态导出'))
    if scene=='weather':
        frame=make_case()[0].frame.rename_axis('timestamp').reset_index()
    else:
        frame=make_stock_frame(n=400)
    path=tmp_path/'input.csv'
    frame.to_csv(path,index=False)
    result=run_analysis(AnalysisRequest(request_id='research',input_path=str(path),scene_id=scene,
        question=question,planner='rule',output_dir=str(tmp_path/'out'),question_focus=True),verbose=False)
    assert result.status=='succeeded',result.error
    assert any(r['metric_id'].startswith('ts.factor.delta_r2:') for r in result.data['metrics'])
    report=(tmp_path/'out'/'report.md').read_text(encoding='utf8')
    assert '因素分析' in report and '留出R²' in report and '因果' in report
    assert any('factors' in a.artifact_id for a in result.artifacts)
    assert result.data['plan']['parameters'].get('stock_tasks',[]) != ['backtest']


def test_model_clarification_requires_fresh_answer_and_keeps_context(monkeypatch):
    import mtsa.api as api
    app=api.create_app('test',db_path='off')
    rec=api.RunRecord(run_id='api_clarify',input_path='x.csv',question='为什么变化',mode='agent',
        out_dir='artifacts/test_clarify',status='waiting_for_input',input_required=['question'],
        error={'code':'ANALYSIS_NEEDS_CLARIFICATION','message':'你希望解释哪个变量？'})
    monkeypatch.setattr(api,'_submit',lambda *a:None)
    with TestClient(app) as client:
        app.state.records[rec.run_id]=rec
        headers={'X-API-Token':'test'}
        url='/api/v1/analyses/api_clarify/resume'
        assert client.post(url,headers=headers,json={}).status_code==400
        assert client.post(url,headers=headers,json={'question':'   '}).status_code==400
        assert client.post(url,headers=headers,json={'question':'温度，整个时间范围'}).status_code==202
        assert '为什么变化' in rec.question and '温度' in rec.question
        assert '哪个变量' in rec.question


def test_web_uses_model_planner_and_has_followup_interface():
    text=(Path(__file__).parents[1]/'src/mtsa/web.html').read_text(encoding='utf8')
    assert "body.append('planner',$('mode').value!=='pipeline'?'llm':'rule')" in text
    assert 'followupAnswer' in text and 'resume_url' in text


def test_short_factor_sample_is_an_analysis_limit_not_internal_error(tmp_path):
    path=tmp_path/'short.csv'
    make_case(20)[0].frame.rename_axis('timestamp').reset_index().to_csv(path,index=False)
    result=run_analysis(AnalysisRequest(request_id='short',input_path=str(path),scene_id='weather',
        question='温度受哪些因素影响',planner='rule',question_focus=True,output_dir=str(tmp_path/'out')),verbose=False)
    assert result.error.code=='FACTOR_ANALYSIS_UNAVAILABLE'
    assert '样本不足' in result.error.message


def test_model_understands_non_keyword_question_and_explains_evidence(tmp_path,monkeypatch):
    import json
    import mtsa.engine as engine
    import mtsa.viz as viz
    from mtsa.planner import LLMPlanner
    from mtsa.agent_runtime import AgentRunner
    class Model:
        model='offline-research-model'
        def __init__(self):
            self.calls=[]
        def chat_json(self,system,user):
            self.calls.append(user)
            if '研究规划器' in system:
                return {'decision':'analyze','goal':'检查湿度是否提供超过时间背景的增量关联',
                    'analyses':['factors'],'target_columns':['temperature','humidity'],
                    'factor_target':'temperature','factor_candidates':['humidity'],
                    'hypotheses':['湿度可能提供额外统计解释'],'reason':'需检验数据而非直接断言原因'}
            if len(self.calls)==2:
                return {'action':'compute_metrics','args':{},'reason':'检验计划中提出的候选解释'}
            return {'action':'finish','args':{},'reason':'已有计算证据并需保留局限',
                'assessment':{'findings':[{'interpretation':'湿度提供了时间背景之外的增量关联，可作为待核查的候选解释',
                    'metric_ids':['ts.factor.delta_r2:temperature~humidity']}],
                    'limitations':['未控制所有可能的共同因素'], 'next_data':['补充外部观测与跨时段样本']}}
    model=Model()
    monkeypatch.setattr(engine,'build_planner',lambda *a,**kw:LLMPlanner(model,strict=True))
    monkeypatch.setattr(engine,'build_agent_runner',lambda ctx,question,**kw:AgentRunner(ctx,model,question,**kw))
    monkeypatch.setattr(viz,'_export_png_batch',lambda *a:(False,'离线测试'))
    monkeypatch.setattr(viz,'_export_png',lambda *a:(False,'离线测试'))
    path=tmp_path/'input.csv'
    make_case()[0].frame.rename_axis('timestamp').reset_index().to_csv(path,index=False)
    result=engine.run_analysis(AnalysisRequest(request_id='model_research',input_path=str(path),scene_id='weather',
        question='能不能把这段现象说明白，而不是只列数值',planner='llm',mode='agent',
        output_dir=str(tmp_path/'out')),verbose=False)
    assert result.status=='succeeded',result.error
    assert result.data['plan']['analyses']==['factors']
    assert result.data['agent']['assessment']['findings']
    assert len(model.calls)==3
    summary=json.loads(model.calls[0])
    assert summary['scene']=='weather' and summary['adapter_rules']
    report=(tmp_path/'out'/'report.md').read_text(encoding='utf8')
    assert '模型对计算证据的解释' in report and '增量关联' in report
    replayed=engine.run_analysis(AnalysisRequest(request_id='research_replay',input_path=str(path),
        question=result.data['plan']['question'],replay_from=str(tmp_path/'out'/'result.json'),
        mode='agent',output_dir=str(tmp_path/'replayed')),verbose=False)
    assert replayed.status=='succeeded',replayed.error
    assert len(model.calls)==3
    assert replayed.data['agent']['assessment']==result.data['agent']['assessment']
