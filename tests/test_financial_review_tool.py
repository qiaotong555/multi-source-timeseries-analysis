from pathlib import Path

import pandas as pd
import pytest

from mtsa.financial_review_tool import financial_review


@pytest.fixture
def hon():
    path = Path(__file__).resolve().parents[1] / 'fixtures/financial_av_v2.csv'
    frame = pd.read_csv(path, parse_dates=['period'])
    return frame.loc[frame['symbol'] == 'HON'].set_index('period').drop(columns=['symbol'])


def test_overview_reconciles_profit_change(hon):
    evidence = financial_review(hon, 'HON', 'financial_overview')
    value = lambda key: evidence['metrics'][key]['value']
    assert value('net_income_delta') == 923
    assert value('operating_cash_flow_delta') == -5536
    assert value('revenue_effect') + value('margin_effect') == pytest.approx(value('net_income_delta'))
    assert len(evidence['charts']) == 2


def test_missing_quarter_is_rejected(hon):
    with pytest.raises(ValueError, match='季度缺失或重复'):
        financial_review(hon.drop(hon.index[-2]), 'HON', 'financial_overview')


def test_missing_cash_fields_remain_unknown(hon):
    without = hon.drop(columns=['operating_cash_flow', 'inventory'])
    overview = financial_review(without, 'HON', 'financial_overview')
    assert overview['metrics']['operating_cash_flow_delta']['value'] is None
    review = financial_review(without, 'HON', 'financial_cash_check')
    assert review['metrics']['inventory_delta']['value'] is None
    assert review['metrics']['payables_delta']['value'] is None
    assert review['charts'][0]['x'] == ['应收账款']
