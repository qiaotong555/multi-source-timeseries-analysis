"""模型结束时解释计算证据；不能引用不存在的指标或伪造数字。"""
import pytest
from mtsa.agent_runtime import AgentRunner, DecisionError
from .test_agent_runtime import FakeClient, _ctx, _act


def test_finish_can_record_evidence_linked_interpretation():
    ctx=_ctx()
    from mtsa.tools import run_tool
    measured=run_tool('compute_metrics',ctx)
    metric=measured.data['generic'].rows[0].metric_id
    assessment={'findings':[{'interpretation':'该指标描述当前样本的整体水平，尚不能解释物理原因',
                             'metric_ids':[metric]}],
                'limitations':['缺少外部背景数据'], 'next_data':['补充外部影响因素']}
    runner=AgentRunner(ctx,FakeClient([_act('compute_metrics'),dict(_act('finish'),assessment=assessment)]),
                       '分析',scope_mode='free')
    trajectory=runner.run()
    assert trajectory.to_dict()['assessment']==assessment


@pytest.mark.parametrize('finding',[
    {'interpretation':'湿度可能有关','metric_ids':['invented.metric']},
    {'interpretation':'湿度增加导致温度上升','metric_ids':['placeholder']},
    {'interpretation':'温度提升999度','metric_ids':['placeholder']},
])
def test_invalid_model_explanation_is_rejected(finding):
    ctx=_ctx()
    runner=AgentRunner(ctx,FakeClient([]),'分析',scope_mode='free')
    from mtsa.tools import run_tool
    runner.traj.results['compute_metrics']=run_tool('compute_metrics',ctx)
    metric=runner.traj.results['compute_metrics'].data['generic'].rows[0].metric_id
    finding={**finding,'metric_ids':[metric] if finding['metric_ids']==['placeholder'] else finding['metric_ids']}
    runner.client=FakeClient([dict(_act('finish'),assessment={'findings':[finding],'limitations':[],'next_data':[]})])
    with pytest.raises(DecisionError):
        runner._decide()


def test_caveat_can_say_evidence_cannot_prove_causality():
    from mtsa.assessment import validate_assessment
    from mtsa.tools import run_tool
    computed=run_tool('compute_metrics',_ctx())
    metric=computed.data['generic'].rows[0].metric_id
    payload={'findings':[{'interpretation':'这描述样本内的变化情况','metric_ids':[metric]}],
             'limitations':['现有统计关联不能证明因果关系'], 'next_data':[]}
    assert validate_assessment(payload,{'compute_metrics':computed})==payload
