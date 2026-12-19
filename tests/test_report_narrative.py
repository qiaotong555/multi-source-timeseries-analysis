"""段落报告必须有数据说明、可定位来源、基线与明确的无法判定状态。"""
from copy import deepcopy
import pytest
from mtsa.report_narrative import build_narrative


def case():
    def metric(key,value):
        return {'metric_id':'ts.factor.'+key+':temperature','name':key,'column':'temperature','value':value}
    rows=[metric('n',100),metric('train_n',80),metric('holdout_r2',.6),metric('baseline_r2',.2),
        {'metric_id':'ts.factor.beta:temperature~humidity','name':'标准化系数','column':'temperature~humidity','value':-.3},
        {'metric_id':'ts.factor.hac_p:temperature~humidity','name':'p值','column':'temperature~humidity','value':.001},
        {'metric_id':'ts.factor.delta_r2:temperature~humidity','name':'增量','column':'temperature~humidity','value':.1}]
    return {'datasets':[{'input_path':'weather.csv','dataset_note':'公开天气教学样例','row_count':102}],
        'data':{'plan':{'scene_id':'weather','question':'温度受什么影响','target_columns':['temperature','humidity'],
            'analyses':['factors'],'parameters':{'factor_target':'temperature','factor_candidates':['humidity']}},
            'profile':{'time_axis':{'start':'2024-01-01','end':'2024-01-05','median_interval_seconds':3600}},
            'quality':{'missing_ratio':{'temperature':.02},'duplicate_timestamps':2,'out_of_order':3,'issues':[]},
            'clean':{'rows':100,'operations':[{'op':'aggregate_duplicate_timestamps','rows':2}]},
            'metrics':rows,'scenario_metrics':[]},'conclusions':[],'evidence':[]}


def test_data_and_factor_explanation_are_paragraphs_with_resolvable_sources():
    original=case()
    before=deepcopy(original)
    report=build_narrative(original)
    text=''.join(p['text'] for p in report['data_paragraphs'])
    assert '公开天气教学样例' in text and '2024-01-01' in text
    assert '102' in text and '100' in text and '1小时' in text
    assert report['factor_review']['support']=='supported'
    assert report['factor_review']['beats_baseline'] is True
    assert report['factor_paragraphs'] and all(p['sources'] for p in report['factor_paragraphs'])
    assert all(s['resolved'] for s in report['sources'])
    assert original==before


def test_negative_validation_is_abstain_not_a_weak_causal_answer():
    value=case()
    value['data']['metrics'][2]['value']=-.1
    report=build_narrative(value)
    assert report['factor_review']['support']=='abstain'
    assert report['factor_review']['beats_baseline'] is False
    assert '无法判定' in ''.join(p['text'] for p in report['factor_paragraphs'])


def test_no_baseline_is_unknown_not_false():
    value=case()
    value['data']['metrics']=[r for r in value['data']['metrics'] if 'baseline_r2' not in r['metric_id']]
    review=build_narrative(value)['factor_review']
    assert review['beats_baseline'] is None and review['support']=='abstain'


def test_direction_mismatch_and_missing_evidence_are_withheld():
    value=case()
    value['conclusions']=[{'conclusion_id':'wrong','category':'相关性','text':'两变量呈正相关', 'evidence_ids':['ev']}]
    value['data']['metrics']=[{'metric_id':'corr','name':'Pearson相关系数','column':'temperature~humidity','value':-.8}]
    value['evidence']=[{'evidence_id':'ev','metric_ids':['corr'],'data_refs':[]}]
    review=build_narrative(value)['claim_reviews'][0]
    assert review['support']=='abstain' and '方向' in review['reason']
    value['evidence'][0]['metric_ids']=['missing']
    review=build_narrative(value)['claim_reviews'][0]
    assert review['support']=='abstain'


def test_unknown_source_and_range_are_not_invented():
    value=case()
    value['datasets']=[{'row_count':102}]
    value['data']['profile']={}
    text=''.join(p['text'] for p in build_narrative(value)['data_paragraphs'])
    assert '未提供数据来源说明' in text and '未记录可确认的时间范围' in text
    assert '公开天气' not in text


def test_disabled_support_rule_cannot_produce_support(monkeypatch):
    from mtsa.factors import FACTOR_SUPPORT_RULE
    monkeypatch.setitem(FACTOR_SUPPORT_RULE,'enabled',False)
    assert build_narrative(case())['factor_review']['support']=='abstain'


def test_forecast_uses_saved_baseline_decision():
    value=case()
    value['data']['forecast']={'columns':[{'column':'temperature','status':'ok','selected':'seasonal_naive',
        'selected_mase':.9,'baseline_mase':.9,'beats_baseline':False}]}
    report=build_narrative(value)
    assert '尚未达到优于基线' in report['forecast_paragraphs'][0]['text']


def test_stock_prose_explains_profit_and_drawdown_together():
    value=case()
    value['data']['plan']['scene_id']='stock'
    value['data']['scenario_metrics']=[{'metric_id':k,'name':k,'value':v,'column':'close'} for k,v in
        [('stk.ret.cumulative',.2),('stk.risk.max_drawdown',-.3),('stk.ret.annualized',.1)]]
    text=build_narrative(value)['stock_paragraphs'][0]['text']
    assert '20.00%' in text and '-30.00%' in text and '不同问题' in text
