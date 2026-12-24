"""财务代码 Agent 的四季同比与现金流补查。"""
import numpy as np
import pandas as pd

from .scenarios.financial import _find, net_income_effects


def financial_review(frame, symbol, tool):
    suffix = '@' + symbol
    if any('@' in str(name) for name in frame.columns):
        selected = [name for name in frame.columns if name.endswith(suffix)]
        frame = frame[selected].rename(columns=lambda name: name[:-len(suffix)]).dropna(how='all')
    fields = _find(frame)
    fields['payables'] = next((column for column in frame.columns if column.casefold() in
                               ('payables', 'accounts_payable', 'accountspayablecurrent')), None)
    frame = frame.sort_index().tail(8)
    if len(frame) != 8:
        raise ValueError('需要本公司连续八个季度才能比较最近四季与上年同期')
    periods = frame.index.to_period('Q')
    if not np.all(np.diff(periods.asi8) == 1):
        raise ValueError('季度缺失或重复，无法比较相同长度的同期窗口')
    metrics, charts, notes = {}, [], []
    table = {'期间': ['上年同期', '最近四季'],
             '起始季度末': [str(frame.index[0].date()), str(frame.index[4].date())],
             '截止季度末': [str(frame.index[3].date()), str(frame.index[7].date())]}

    if tool == 'financial_overview':
        notes.append(f'上年同期季度末范围 {table["起始季度末"][0]} 至 {table["截止季度末"][0]}。'
                     f'最近四季为 {table["起始季度末"][1]} 至 {table["截止季度末"][1]}。')

    def add(name, value, method):
        metrics[name] = {'value': float(value) if value is not None else None, 'method': method}

    def values(field):
        column = fields.get(field)
        if not column:
            return None
        data = pd.to_numeric(frame[column], errors='coerce').to_numpy(dtype=float)
        return data if np.isfinite(data).all() else None

    def pair(field, label, *, balance=False):
        data = values(field)
        if data is None:
            notes.append(label+'缺字段或存在缺值，无法完成同期比较。')
            add(field+'_delta', None, '需要连续八个季度的有效值')
            return None
        prior, current = (data[3], data[7]) if balance else (data[:4].sum(), data[4:].sum())
        table[label] = [float(prior), float(current)]
        rule = '期末余额' if balance else '四个季度的合计'
        add(field+'_prior', prior, '上年同期'+rule)
        add(field+'_current', current, '最近四季'+rule)
        add(field+'_delta', current-prior, '本期减去上年同期'+rule)
        return prior, current

    def chart(title, labels, numbers):
        charts.append({'title': title, 'kind': 'bar', 'x': labels, 'y': [float(x) for x in numbers],
                       'y_label': '原始报表金额单位'})

    if tool == 'financial_overview':
        revenue = pair('revenue', '营业收入')
        profit = pair('net_income', '净利润')
        cash = pair('operating_cash_flow', '经营现金流')
        if profit is None:
            raise ValueError('净利润缺失，无法分析利润同比')
        cash_labels = ['同期净利润', '最近四季净利润']
        cash_values = list(profit)
        if cash is not None:
            cash_labels += ['同期经营现金流', '最近四季经营现金流']
            cash_values.extend(cash)
        chart('净利润与经营现金流同期对照', cash_labels, cash_values)
        if revenue is not None and min(revenue) > 0:
            r0, r1 = revenue
            n0, n1 = profit
            effects = net_income_effects(r1, r0, n1/r1, n0/r0)
            add('revenue_effect', effects[0], '收入变化 × 上年同期净利率')
            add('margin_effect', effects[1], '本期收入 × 净利率变化')
            chart('净利润同比变化的会计分解', ['收入效应', '净利率效应'], effects)
        else:
            notes.append('营业收入缺值或非正，无法按收入和净利率分解利润。')
    else:
        balances = [('receivables', '应收账款'), ('inventory', '存货'), ('payables', '应付账款')]
        labels, changes = [], []
        for field, label in balances:
            amounts = pair(field, label, balance=True)
            if amounts is not None:
                labels.append(label)
                changes.append(amounts[1]-amounts[0])
        if changes:
            chart('营运资本相关科目期末余额变化', labels, changes)
        notes.append('余额变化是核查线索。确认现金流变动原因需要现金流量表调节明细。')
    return {'metrics': metrics, 'tables': {'同期窗口': [dict(zip(table, row)) for row in zip(*table.values())]},
            'charts': charts, 'notes': notes}
