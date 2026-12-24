"""对照已保存报告的指标与记录口径。"""
from collections import defaultdict
import math
from typing import Literal

from pydantic import BaseModel


class RunSummary(BaseModel):
    run_id: str
    question: str
    scene: str
    mode: str
    dataset_note: str | None = None
    rows: int | None = None
    time_start: str | None = None
    time_end: str | None = None


class MetricDifference(BaseModel):
    metric_id: str
    name: str
    column: str
    group: str | None = None
    baseline_value: float | None = None
    candidate_value: float | None = None
    baseline_unit: str | None = None
    candidate_unit: str | None = None
    baseline_months: list[int] | None = None
    candidate_months: list[int] | None = None
    difference: float | None = None
    status: Literal['compared', 'incompatible', 'baseline_only', 'candidate_only', 'unavailable']


class RunComparison(BaseModel):
    baseline: RunSummary
    candidate: RunSummary
    dataset_relation: Literal['same', 'different', 'unknown']
    rows: list[MetricDifference]


def summarize_run(result, record):
    data = result.get('data') or {}
    plan = data.get('plan') or {}
    dataset = (result.get('datasets') or [{}])[0]
    axis = (data.get('profile') or {}).get('time_axis') or {}
    return RunSummary(run_id=record.run_id, question=record.question,
                      scene=plan.get('scene_id') or dataset.get('scene_id') or '',
                      mode=data.get('mode') or record.mode, dataset_note=dataset.get('dataset_note'),
                      rows=dataset.get('rows', dataset.get('row_count')),
                      time_start=axis.get('start'), time_end=axis.get('end'))


def _metric_index(result):
    data = result.get('data') or {}
    weather_steps = {step['id']: step['parameters']
                     for step in (data.get('research') or {}).get('steps', [])
                     if step.get('action') == 'weather_factors' and step.get('outcome') == 'ok'}
    index = defaultdict(list)
    for row in (data.get('metrics') or []) + (data.get('scenario_metrics') or []):
        metric = row.get('metric_id')
        if not metric:
            continue
        column, group = row.get('column') or '', row.get('group') or None
        weather = None
        if data.get('mode') == 'code_agent':
            step, _, name = metric.partition('.metrics.')
            weather = weather_steps.get(step)
            if not weather or not name.startswith('ts.factor.'):
                continue
            metric = name
            column = name.partition(':')[2]
        index[metric, column, group].append((row, weather))
    return index


def _observable(entries):
    if len(entries) != 1:
        return None, None, None, None
    row, weather = entries[0]
    value = row.get('value')
    if type(value) not in (int, float) or not math.isfinite(value):
        value = None
    unit = row.get('unit') or None
    signature = (unit, row.get('method'), row.get('formula'), row.get('window'),
                 tuple(sorted(weather['candidates'])) if weather else None)
    return value, unit, signature, weather.get('months', []) if weather else None


def compare_runs(left, right, baseline, candidate):
    left_index, right_index = _metric_index(left), _metric_index(right)
    left_source, right_source = [(result.get('datasets') or [{}])[0] for result in (left, right)]
    relation = 'unknown'
    for keys in (('sha256',), ('sha1', 'file_hash')):
        a_hash, b_hash = [next((source[key] for key in keys if source.get(key)), None)
                          for source in (left_source, right_source)]
        if a_hash and b_hash:
            relation = 'same' if a_hash == b_hash else 'different'
            break
    rows = []
    for key in dict.fromkeys((*left_index, *right_index)):
        a, b = left_index.get(key, []), right_index.get(key, [])
        av, au, am, a_months = _observable(a)
        bv, bu, bm, b_months = _observable(b)
        difference = None
        if not a:
            status = 'candidate_only'
        elif not b:
            status = 'baseline_only'
        elif am is None or bm is None or av is None or bv is None:
            status = 'unavailable'
        elif am != bm:
            status = 'incompatible'
        else:
            diff = bv - av
            status = 'compared' if math.isfinite(diff) else 'unavailable'
            difference = diff if status == 'compared' else None
        rows.append(MetricDifference(metric_id=key[0], column=key[1], group=key[2],
                    name=(b or a)[0][0].get('name') or key[0], baseline_value=av, candidate_value=bv,
                    baseline_unit=au, candidate_unit=bu, baseline_months=a_months,
                    candidate_months=b_months, difference=difference, status=status))
    return RunComparison(baseline=baseline, candidate=candidate, dataset_relation=relation, rows=rows)
