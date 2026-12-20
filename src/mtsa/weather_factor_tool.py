"""将已有天气因素检验转换为代码分析 Agent 的证据。"""
from types import SimpleNamespace

import pandas as pd

from .factors import FACTOR_SUPPORT_RULE, analyze_factors
from .models import CleanDataset


def weather_factor_evidence(frame, target, candidates, months):
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError('因素检验需要已识别的时间轴')
    if len(set(candidates)) != len(candidates) or target in candidates:
        raise ValueError('目标与候选字段不得重复')
    fields = [target, *candidates]
    if not set(fields) <= set(frame.select_dtypes('number').columns):
        raise ValueError('因素检验只能使用数据中的数值字段')
    if len({col.partition('@')[2] for col in fields}) != 1:
        raise ValueError('目标和候选必须来自同一站点')
    selected = frame.loc[:, fields].sort_index()
    if months:
        selected = selected.loc[selected.index.month.isin(months)]
    plan = SimpleNamespace(scene_id='weather', parameters={'factor_target': target, 'factor_candidates': candidates})
    rows = analyze_factors(CleanDataset(frame=selected), plan).rows
    metrics = {row.metric_id: {'value': row.value, 'unit': row.unit or '', 'method': row.formula} for row in rows}
    full = metrics[f'ts.factor.holdout_r2:{target}']['value']
    base = metrics[f'ts.factor.baseline_r2:{target}']['value']
    annual = metrics[f'ts.factor.annual_control:{target}']['value']
    controls = '时间趋势和可估计的日周期' + ('及年周期' if annual else '（本次未加入年周期）')
    table = []
    for candidate in candidates:
        pair = f'{target}~{candidate}'
        refs = {name: f'ts.factor.{name}:{pair}' for name in ('beta', 'delta_r2', 'hac_p')}
        beta, delta, p = (metrics.get(ref, {}).get('value') for ref in refs.values())
        exclusion = next((row.name for row in rows if row.metric_id == f'ts.factor.supported:{pair}'), None)
        if exclusion:
            judgment = exclusion
        elif None in (beta, delta, p, full, base):
            judgment = '有效估计不足'
        elif (FACTOR_SUPPORT_RULE['enabled'] and full > max(base, FACTOR_SUPPORT_RULE['min_holdout_r2'])
              and delta > FACTOR_SUPPORT_RULE['min_delta_r2'] and p < FACTOR_SUPPORT_RULE['max_p_value']):
            judgment = '有探索性关联证据'
        else:
            judgment = '当前增量证据不足'
        table.append({'候选因素': candidate, '标准化系数': beta, '移除后留出R²下降': delta,
                      '探索性p值': p, '判断': judgment})
    charts = [{'title': '时间背景基准与加入候选因素后的留出表现', 'kind': 'bar',
               'x': ['时间背景基准', '含候选因素'], 'y': [base, full], 'x_label': '模型', 'y_label': '留出 R²'}]
    usable = [row for row in table if row['移除后留出R²下降'] is not None]
    if usable:
        charts.append({'title': '逐项移除候选因素后的留出表现差异', 'kind': 'bar',
                       'x': [row['候选因素'] for row in usable], 'y': [row['移除后留出R²下降'] for row in usable],
                       'x_label': '被移除的候选因素', 'y_label': '完整模型 R² − 移除后 R²'})
    return {'metrics': metrics, 'tables': {'逐项因素判断': table}, 'charts': charts, 'notes': [
        f'目标为 {target}。分析范围：' + ('月份 '+ '、'.join(map(str, months)) if months else '数据全时段'),
        '共同有效样本按时间先后以前八成拟合、后两成评估。基准控制'+controls+'，候选系数同时控制其他保留因素。',
        '判断使用基准对照、移除因素后的留出表现与HAC探索性检验；p值未作多重比较校正。',
        '同期解释使用同一时刻的候选值，结论限于统计关联。共线因素和缺失字段可能限制判断。']}
