"""模型理解、追问与因素计划须经结构化校验。测试不调用外部模型。"""
import pandas as pd
import pytest
from mtsa.models import AnalysisPlan
from mtsa.planner import LLMPlanner, PlannerValidationError


@pytest.fixture
def base():
    return AnalysisPlan(scene_id='weather',scene_confidence=1,question='这段变化怎么解释',
        target_columns=['temperature','humidity'],analyses=['trend'])


@pytest.fixture
def frame():
    return pd.DataFrame({'temperature':[1.,2.,3.],'humidity':[2.,3.,4.]})


def test_model_can_request_clarification_instead_of_running_everything(base,frame):
    p=LLMPlanner(None)._validate_and_merge({'decision':'clarify',
        'message':'你希望解释哪个时间段、哪个变量的变化？'},base,frame)
    assert p.parameters['planning_decision']=='clarify'
    assert not p.analyses


def test_model_can_declare_missing_method(base,frame):
    p=LLMPlanner(None)._validate_and_merge({'decision':'unsupported',
        'message':'当前数据不能检验政策冲击，需事件日期和对照数据'},base,frame)
    assert p.parameters['planning_decision']=='unsupported'
    assert not p.analyses


def test_model_factor_plan_records_hypotheses(base,frame):
    p=LLMPlanner(None)._validate_and_merge({'decision':'analyze','analyses':['factors'],
        'target_columns':['temperature','humidity'],'factor_target':'temperature',
        'factor_candidates':['humidity'],'hypotheses':['湿度可能与温度存在统计关联，需检验'],
        'reason':'比较控制时间背景后的关联'},base,frame)
    assert p.parameters['factor_candidates']==['humidity']
    assert p.parameters['hypotheses']
    assert p.parameters['question_focus']


def test_model_cannot_invent_factors(base,frame):
    with pytest.raises(PlannerValidationError):
        LLMPlanner(None)._validate_and_merge({'decision':'analyze','analyses':['factors'],
            'target_columns':['temperature'],'factor_target':'temperature',
            'factor_candidates':['news']},base,frame)


def test_cache_distinguishes_same_shape_different_observations(frame):
    from types import SimpleNamespace
    planner=LLMPlanner(None)
    profile=SimpleNamespace(numeric_columns=list(frame.columns))
    changed=frame.copy()
    changed.iloc[0,0]=99.
    assert planner._cache_key('解释变化',profile,frame,'weather') != planner._cache_key('解释变化',profile,changed,'weather')


def test_strict_model_failure_does_not_silently_run_rule_plan(frame):
    from types import SimpleNamespace
    class Adapter:
        def plan(self,*a):
            return AnalysisPlan(scene_id='weather',scene_confidence=1,question='解释',
                target_columns=list(frame),analyses=['trend'])
    plan,source=LLMPlanner(None,strict=True).plan('解释',SimpleNamespace(numeric_columns=list(frame)),
                                               SimpleNamespace(issues=[]),Adapter(),frame)
    assert source=='llm' and not plan.analyses
    assert plan.parameters['planning_decision']=='unavailable'


def test_invalid_factors_dropped_when_other_analyses_remain(base, frame):
    # 模型在相关/趋势问题里顺手加 factors 却给出非法目标/候选：剔除 factors 并写明，不整份回退。
    p = LLMPlanner(None)._validate_and_merge({'decision': 'analyze', 'analyses': ['corr', 'factors'],
        'target_columns': ['temperature', 'humidity'], 'factor_target': 'temperature',
        'factor_candidates': ['temperature'], 'hypotheses': ['湿度与温度相关'],
        'reason': '先看相关'}, base, frame)
    assert p.analyses == ['corr']
    assert any('忽略 factors' in note for note in p.not_supported)
