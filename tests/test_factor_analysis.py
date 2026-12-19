"""因素解释必须使用计算证据与时间留出验证，不能靠模型补写原因。"""
import numpy as np
import pandas as pd
import pytest

from mtsa.models import AnalysisPlan, CleanDataset
from mtsa.factors import analyze_factors


def make_case(n=600):
    rng = np.random.default_rng(38)
    t = np.arange(n)
    x = rng.normal(size=n)
    cycle = np.sin(2*np.pi*t/24)
    frame = pd.DataFrame({'temperature': 3*x+8*cycle+rng.normal(0,.3,n),
                          'humidity':x, 'pressure':cycle+rng.normal(0,.2,n)},
                         index=pd.date_range('2024-01-01',periods=n,freq='h'))
    plan = AnalysisPlan(scene_id='weather',scene_confidence=1,question='温度受哪些因素影响',
        target_columns=list(frame),analyses=['factors'],parameters={
            'question_focus':True,'factor_target':'temperature',
            'factor_candidates':['humidity','pressure']})
    return CleanDataset(frame=frame),plan


def values(table):
    return {r.metric_id:r.value for r in table.rows}


def test_factor_recovers_increment_beyond_daily_background():
    clean,plan=make_case()
    rows=values(analyze_factors(clean,plan))
    assert rows['ts.factor.delta_r2:temperature~humidity'] > .1
    assert abs(rows['ts.factor.delta_r2:temperature~pressure']) < .03
    assert rows['ts.factor.hac_p:temperature~humidity'] < .01


def test_future_holdout_does_not_change_fitted_coefficient():
    clean,plan=make_case()
    before=values(analyze_factors(clean,plan))
    changed=clean.model_copy(deep=True)
    changed.frame.iloc[480:,0] += 1000
    after=values(analyze_factors(changed,plan))
    assert before['ts.factor.beta:temperature~humidity'] == after['ts.factor.beta:temperature~humidity']


def test_insufficient_observations_are_explicit():
    clean,plan=make_case(20)
    with pytest.raises(ValueError,match='样本'):
        analyze_factors(clean,plan)


def test_missing_candidate_is_not_substituted():
    clean,plan=make_case()
    plan.parameters['factor_candidates']=['not_present']
    with pytest.raises(ValueError,match='字段'):
        analyze_factors(clean,plan)


def test_factor_analysis_keeps_requested_trend_metrics():
    from mtsa.metrics import compute_metrics
    clean,plan=make_case()
    plan.analyses=['factors','trend']
    ids=values(compute_metrics(clean,plan))
    assert any('slope' in k for k in ids)
    assert 'ts.factor.holdout_r2:temperature' in ids


def test_control_name_collision_cannot_overwrite_time_background():
    clean,plan=make_case()
    clean.frame=clean.frame.rename(columns={'humidity':'time'})
    plan.parameters['factor_candidates']=['time','pressure']
    result=values(analyze_factors(clean,plan))
    assert result['ts.factor.delta_r2:temperature~time'] > .1


def test_rule_plan_selects_factor_workflow():
    from mtsa.question_focus import focus_weather_plan
    clean,plan=make_case()
    plan.analyses=['trend','corr']
    plan.parameters={}
    scoped=focus_weather_plan(plan)
    assert 'factors' in scoped.analyses
    assert scoped.parameters['factor_target']=='temperature'
    assert scoped.parameters['factor_candidates']==['humidity','pressure']


def test_shared_annual_cycle_is_not_attributed_to_candidate():
    clean,plan=make_case(8760)
    annual=np.cos(2*np.pi*np.arange(len(clean.frame))/(365.25*24))
    clean.frame['temperature']+=20*annual
    clean.frame['pressure']=annual+np.random.default_rng(5).normal(0,.05,len(annual))
    table=values(analyze_factors(clean,plan))
    assert abs(table['ts.factor.delta_r2:temperature~pressure']) < .03
    assert table['ts.factor.holdout_r2:temperature'] > .8
