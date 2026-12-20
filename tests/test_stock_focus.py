"""股票专项范围同时约束计算、图表与报告，并保留泄漏硬门。"""
import pytest

from mtsa.engine import run_analysis
from mtsa.models import AnalysisRequest, DatasetProfile, QualityReport
from mtsa.question_focus import focus_stock_plan
from mtsa.scenarios.stock import StockAdapter
from .helpers import make_stock_frame


def base(question, frame=None):
    frame = make_stock_frame(n=300) if frame is None else frame
    profile = DatasetProfile(row_count=len(frame), column_count=len(frame.columns),
                             sampling={"interval_stable": True},
                             numeric_columns=list(frame.select_dtypes('number').columns))
    return StockAdapter().plan(question, profile, QualityReport(), frame)


@pytest.mark.parametrize("question,tasks", [
    ("分析收益和最大回撤", ["return", "drawdown"]),
    ("分析量价关系", ["volprice"]),
    ("分析年化波动率", ["volatility"]),
    ("进行 walk-forward 回测", ["backtest"]),
    ("分析收益，不要进行回测", ["return"]),
    ("与基准的滚动相关", ["benchmark"]),
])
def test_stock_plan_scope(question, tasks):
    p = focus_stock_plan(base(question))
    assert p.parameters['stock_tasks'] == tasks
    assert p.parameters['question_focus'] is True
    assert 'test' not in p.analyses


def test_overview_keeps_original_plan():
    p = base("全面分析股票")
    assert focus_stock_plan(p) == p


def test_return_only_chart_does_not_claim_drawdown():
    p = focus_stock_plan(base('分析收益'))
    specs = StockAdapter().figure_specs(p)
    assert len(specs) == 1 and specs[0]['tasks'] == ['return']
    assert '回撤' not in specs[0]['title']


def test_negated_only_question_does_not_run_full_backtest():
    assert focus_stock_plan(base('不要进行回测')).parameters.get('question_focus_error')


def test_model_observation_explains_stock_scope():
    from mtsa.agent_runtime import AgentTrajectory
    from mtsa.models import CleanDataset
    from mtsa.observation import build_observation
    from mtsa.tools import ToolContext
    frame = make_stock_frame(n=100).set_index('date')
    p = focus_stock_plan(base('分析收益和最大回撤'))
    text = build_observation(ToolContext(clean=CleanDataset(frame=frame), plan=p),
                             p.question, AgentTrajectory(question=p.question),
                             ['compute_metrics'], max_steps=8)
    assert 'return、drawdown' in text and '不执行策略回测' in text


@pytest.fixture
def stock_csv(tmp_path):
    path = tmp_path / 'stock.csv'
    make_stock_frame(n=300).to_csv(path, index=False)
    return path


def run_case(tmp_path, path, question, mode='pipeline'):
    return run_analysis(AnalysisRequest(request_id='stock_focus', scene_id='stock',
        input_path=str(path), question=question, mode=mode, planner='rule',
        question_focus=True, output_dir=str(tmp_path / 'out')), verbose=False)


def test_return_drawdown_does_not_execute_unrequested_methods(tmp_path, stock_csv, monkeypatch):
    import mtsa.scenarios.stock as stock
    def forbidden(*a, **kw):
        raise AssertionError('收益回撤任务不应计算量价相关或波动率')
    monkeypatch.setattr(stock.np, 'corrcoef', forbidden)
    # 无匹配信号列时，泄漏硬门不会调用相关计算。
    result = run_case(tmp_path, stock_csv, '分析收益和最大回撤')
    assert result.status == 'succeeded', result.error
    ids = {r['metric_id'] for r in result.data['scenario_metrics']}
    assert 'stk.ret.cumulative' in ids and 'stk.risk.max_drawdown' in ids
    assert not any(i.startswith(('stk.bt.', 'stk.volprice.', 'stk.corr.')) for i in ids)
    assert 'stk.risk.ann_vol' not in ids
    assert not result.data['metrics'] and not result.data['tests']
    assert len([a for a in result.artifacts if a.kind == 'figure_interactive']) == 1
    md = (tmp_path / 'out/report.md').read_text(encoding='utf-8')
    assert '### 收益' in md and '### 回撤' in md
    assert '不构成任何投资建议' in md
    assert '### 回测' not in md
    assert any(e.node == 'check_lookahead' for e in result.events)


def test_volprice_has_only_related_metrics(tmp_path, stock_csv):
    result = run_case(tmp_path, stock_csv, '分析量价关系')
    assert result.status == 'succeeded', result.error
    rows = result.data['scenario_metrics']
    assert rows and all(r['metric_id'].startswith('stk.volprice.') for r in rows)
    assert result.data['plan']['target_columns'] == ['close', 'volume']
    assert len([a for a in result.artifacts if a.kind == 'figure_interactive']) == 1


def test_backtest_only_when_requested(tmp_path, stock_csv):
    result = run_case(tmp_path, stock_csv, '进行 walk-forward 回测')
    assert result.status == 'succeeded', result.error
    assert any(r['metric_id'].startswith('stk.bt.') for r in result.data['scenario_metrics'])
    assert 'T-1' in (tmp_path / 'out/report.md').read_text(encoding='utf-8')


def test_missing_volume_is_explicit(tmp_path):
    path = tmp_path / 'no_volume.csv'
    make_stock_frame(n=100).drop(columns='volume').to_csv(path, index=False)
    result = run_case(tmp_path, path, '分析量价关系')
    assert result.status == 'failed'
    assert not (tmp_path / 'out/report.md').exists()


def test_multiple_stocks_are_not_silently_combined(tmp_path):
    import pandas as pd
    first = make_stock_frame(n=100)
    second = first.assign(symbol='SECOND')
    path = tmp_path / 'multi.csv'
    pd.concat([first, second]).to_csv(path, index=False)
    result = run_case(tmp_path, path, '分析收益和回撤')
    assert result.status == 'failed'
    assert '单只股票' in result.error.message


def test_leakage_hard_gate_survives_focused_task(tmp_path):
    frame = make_stock_frame(n=300)
    frame['signal_leak'] = (frame.close.shift(-1) / frame.close - 1).fillna(0)
    path = tmp_path / 'leak.csv'
    frame.to_csv(path, index=False)
    result = run_case(tmp_path, path, '分析收益和最大回撤')
    assert result.status == 'failed'
    assert result.error.code == 'LOOKAHEAD_VIOLATION'


def test_agent_uses_same_stock_scope(monkeypatch, tmp_path, stock_csv):
    from .test_engine_agent import _patch_runner, _act, _finish
    _patch_runner(monkeypatch, [_act('compute_metrics'), _finish()])
    result = run_case(tmp_path, stock_csv, '分析收益和最大回撤', mode='agent')
    assert result.status == 'succeeded', result.error
    assert not any(r['metric_id'].startswith('stk.bt.') for r in result.data['scenario_metrics'])
    assert result.data['agent']['tools_run'] == ['compute_metrics']
    assert result.data['agent']['allowed_tools'] == ['compute_metrics']


def test_agent_cannot_expand_to_unrequested_spectrum(monkeypatch, tmp_path, stock_csv):
    from .test_engine_agent import _patch_runner, _act, _finish
    import mtsa.freq as freq
    def forbidden(*a, **kw):
        raise AssertionError('本次不应执行频谱')
    monkeypatch.setattr(freq, 'analyze_spectrum', forbidden)
    _patch_runner(monkeypatch, [_act('compute_metrics'), _act('analyze_spectrum'), _finish()])
    result = run_case(tmp_path, stock_csv, '分析收益和最大回撤', mode='agent')
    assert result.status == 'succeeded', result.error
    assert result.data['agent']['rejects']
    assert not result.data['spectrum']
