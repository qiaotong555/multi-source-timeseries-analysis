"""用预设模型决策和真实财务样例验收专项报告。"""
from pathlib import Path
import json
from unittest.mock import patch

from mtsa.engine import run_analysis
from mtsa.models import AnalysisRequest

QUESTION = 'HON 最近四季净利润为什么改善？经营现金流有没有跟上？'


def section(title, paragraph, refs, chart, reading, limitation):
    return {'title': title, 'paragraph': paragraph, 'evidence_refs': refs,
            'chart_ids': [chart], 'chart_reading': reading, 'limitation': limitation}


class DemoModel:
    model = '离线验收（预设模型决策）'

    def chat_json(self, system, user):
        context = json.loads(user)
        if 'task' not in context:
            target = next(col for col in context['numeric_columns'] if col.startswith('net_income@HON') or col == 'net_income')
            return {'goal': QUESTION, 'target_columns': [target], 'steps': ['比较同期四季利润和经营现金流']}
        if 'previous_steps' in context:
            return {'tool': 'financial_cash_check' if context['previous_steps'] else 'financial_overview',
                    'symbol': 'HON', 'purpose': '利润与现金流背离，复查营运资本相关余额' if context['previous_steps'] else '计算四季同比'}
        steps = context['steps']
        if len(steps) == 1:
            values = steps[0]['result']['metrics']
            if values['net_income_delta']['value'] > 0 > values['operating_cash_flow_delta']['value']:
                return {'decision': 'continue', 'reason': '净利润同比增加，但经营现金流同比下降',
                        'next_analysis': '补查应收账款、存货和应付账款'}
            raise AssertionError('验收样例应出现利润与现金流背离')
        return {'decision': 'finish', 'reason': '已完成同比、利润分解和营运资本线索核查',
                'summary': ['最近四季净利润同比增加 {{s1.metrics.net_income_delta}} 百万美元，'
                            '经营现金流同比变化 {{s1.metrics.operating_cash_flow_delta}} 百万美元，现金流未跟上。',
                            '净利润改善中收入效应为 {{s1.metrics.revenue_effect}} 百万美元，'
                            '净利率效应为 {{s1.metrics.margin_effect}} 百万美元。',
                            '应收账款与存货余额变动是线索，仍需结合现金流调节明细核查。'],
                'sections': [
            section('整体判断',
                    '最近四季净利润同比增加 {{s1.metrics.net_income_delta}} 百万美元，利润端表现为改善；'
                    '但经营现金流同比变化为 {{s1.metrics.operating_cash_flow_delta}} 百万美元，'
                    '利润与现金流方向相反，现金流没有跟上利润增长。同期营业收入由 {{s1.metrics.revenue_prior}} '
                    '百万美元变为 {{s1.metrics.revenue_current}} 百万美元，净利润由 {{s1.metrics.net_income_prior}} '
                    '百万美元变为 {{s1.metrics.net_income_current}} 百万美元，可见利润表端的改善幅度明显大于收入端变化。\n\n'
                    '这种背离意味着利润确认与现金回收节奏不一致，单看净利润会高估本期现金创造能力。'
                    '需要强调的是，同比差异只反映两个季度窗口的对比，不能直接归因于经营策略或外部环境；'
                    '要判断原因，应结合利润分解、营运资本科目变化以及现金流量表调节明细，'
                    '分别检验利润率改善和应收、存货占用上升哪一项贡献更大。',
                    ['s1.metrics.net_income_delta', 's1.metrics.operating_cash_flow_delta',
                     's1.metrics.revenue_prior', 's1.metrics.revenue_current',
                     's1.metrics.net_income_prior', 's1.metrics.net_income_current'], 's1.chart1',
                    '比较图沿横轴排列上年同期与最近四季、纵轴为金额（百万美元）对照净利润与经营现金流。'
                    '净利润柱升高而经营现金流柱降低，直观呈现利润与现金流方向背离；'
                    '该图只说明差异存在，不能说明差异来自利润率还是营运资本占用。',
                    '以样例记录的报告季度和金额口径为准；未提供现金流量表调节明细、应收账款账龄与坏账政策，'
                    '无法区分回款放缓、财资安排或一次性项目的影响。'),
            section('净利润为什么改善？',
                    '按利润变化的两因子恒等分解，收入效应为 {{s1.metrics.revenue_effect}} 百万美元，'
                    '净利率效应为 {{s1.metrics.margin_effect}} 百万美元，两项相加解释了净利润金额的变化，'
                    '分解残差保存在结构化结果中。\n\n'
                    '从数量级看，净利率效应的绝对值远大于收入效应，说明本期利润变化主要来自利润率改善，'
                    '而不是收入扩张；若收入端贡献连续多期为负，还需要核对产品结构与价格因素。'
                    '需要说明的是，这只是会计报表的恒等分解，不构成因果解释；'
                    '利润率提升可能来自成本控制、产品结构变化、费用递延或非经常性损益，'
                    '要进一步区分这些机制，需要毛利率、期间费用与分部收入明细。'
                    '此外，分解只使用了两个季度窗口的汇总值，无法反映季度内部各月的波动或年末调整的影响，'
                    '解读时应把它视为利润变化的来源拆解，而不是利润率上升原因的证据。',
                    ['s1.metrics.revenue_effect', 's1.metrics.margin_effect'], 's1.chart2',
                    '两根柱分别表示收入变化与净利率变化的会计贡献，横轴为分解项、纵轴为对净利润变化的贡献金额。'
                    '净利率效应柱明显高于收入效应柱，表明利润改善的主因在利润率一端；'
                    '该图不提供利润率变化的业务来源。',
                    '会计分解不能确定经营变化的外部原因；未拆分毛利率、期间费用与税项各自贡献。'),
            section('经营现金流有没有跟上？',
                    '没有。上年同期经营现金流为 {{s1.metrics.operating_cash_flow_prior}} 百万美元，'
                    '最近四季为 {{s1.metrics.operating_cash_flow_current}} 百万美元，现金流入没有随净利润同步上升。'
                    '因利润与现金流背离，Agent 补查了资产负债表：应收账款余额变化为 '
                    '{{s2.metrics.receivables_delta}} 百万美元，存货余额变化为 {{s2.metrics.inventory_delta}} 百万美元。\n\n'
                    '应收账款和存货都属于营运资本占用，若余额上升会压低经营现金流中的营运资本贡献，'
                    '这与利润改善但现金未跟上的现象一致，但方向一致并不等于已经确认原因。'
                    '进一步看，应收账款变化可能来自收入增长带来的自然占用，也可能是收款周期延长或信用政策放宽；'
                    '存货变化可能对应备货、交付节奏或需求预期，两者需要结合收入增速、账龄与周转天数判断。'
                    '样例未提供应付账款和现金流调节明细，无法完成从净利润到经营现金流的逐项勾稽，'
                    '也不能排除收入确认时点、收款政策或一次性付款安排的影响；'
                    '后续可优先补充应付账款、预收款项与经营现金流调节表，以区分经营占用和结算时点的影响。',
                    ['s1.metrics.operating_cash_flow_prior', 's1.metrics.operating_cash_flow_current',
                     's2.metrics.receivables_delta', 's2.metrics.inventory_delta'], 's2.chart1',
                    '横轴为被检查的科目，纵轴为本期末减同期末的余额变化，两者均可从报表期末值核对。'
                    '柱的方向和高度给出应收与存货占用变化的大小，用于判断营运资本是否可能拖累现金流；'
                    '没有应付账款和调节明细时，只能作为线索而非结论。',
                    '资产负债表余额变动只是线索，无法据此确定现金流下降的原因。'),
        ]}


def main():
    output = Path('artifacts/financial_review_demo')
    with patch('mtsa.code_agent.client_from_env', return_value=DemoModel()):
        result = run_analysis(AnalysisRequest(request_id='financial_review_demo', input_path='fixtures/financial_av_v2.csv',
            question=QUESTION, scene_id='financial', mode='agent', code_agent=True,
            dataset_note='仓库财务样例中 HON 的季度报表，金额单位百万美元。模型决策使用离线预设响应。', output_dir=str(output)), verbose=False)
    assert result.status == 'succeeded', result.error
    trace = result.data['research']
    assert [step['action'] for step in trace['steps']] == ['financial_overview', 'financial_cash_check']
    assert trace['reviews'][0]['decision'] == 'continue'
    first = trace['steps'][0]['result']['metrics']
    assert first['net_income_delta']['value'] == 923
    assert first['operating_cash_flow_delta']['value'] == -5536
    report = output/'report.html'
    assert all(title in report.read_text(encoding='utf8') for title in ('净利润为什么改善？', '经营现金流有没有跟上？'))
    print(report.resolve())


if __name__ == '__main__':
    main()
