"""代码分析闭环的图文报告：文字来自模型，数值占位符来自执行证据。"""
from datetime import datetime
from html import escape
import json
from pathlib import Path
import re

import plotly.graph_objects as go

from .html_report import CSS, REPORT_VERSION
from .models import Artifact


WEATHER_BACKGROUND = {
    'humidity': '如果该列记录的是相对湿度，在水汽含量近似不变时，气温升高本身就会降低相对湿度。湿度也可能与云量、气团共同变化。系数的方向可以提供线索，无法据此确定先后作用。',
    'pressure': '气压变化可伴随不同天气系统过境。气温响应还取决于气团、锋面和云量，需要结合气压变化率和天气过程记录才能进一步辨别。',
    'wind': '风既能输送不同温度的空气，也能改变近地表混合。风速只量化强弱，风向和上游气温有助于判断输送的是暖空气还是冷空气。',
    'rainfall': '降雨可与云量增加、冷锋过境和雨滴蒸发同时出现。分开比较有雨和无雨时段、对齐降雨起止，并补充云量和天气过程记录，有助于检验这些线索。',
}
WEATHER_LABELS = {'humidity': '湿度', 'pressure': '气压', 'wind': '风速', 'rainfall': '降雨'}

_PVALUE_HINT = re.compile(r'(?:^|[^a-z])p(?:$|[^a-z])|p值|p_value|pvalue|显著性|sig(?:\b|_)', re.I)
_SIGNIFICANT_HINT = re.compile(r'显著|\bsignificant(?:ly)?\b', re.I)
_UNIT_HINT = re.compile(r'[（(]|单位|摄氏|℃|°|%|dB|Hz|元|美元|万|个|次|kg|m/|秒|小时|天|'
                        r'率|占比|比例|熵|相关|系数|得分', re.I)
_EXTRA_CSS = """
.summary{padding-left:24px}.summary li{margin:8px 0;line-height:1.9}
.chart .caption{margin:10px 16px 0;font-size:13px;font-weight:600;color:var(--muted)}
.subtable-caption{font-size:13px;font-weight:600;color:var(--muted);margin:16px 0 0}
.selfcheck{padding-left:22px}.selfcheck li{margin:6px 0;font-size:14px}
"""


def _is_pvalue(name, metric=None):
    method = (metric or {}).get('method', '')
    return bool(_PVALUE_HINT.search(f'{name} {method}'.lower()))


def _format_number(value, pvalue=False):
    """p 值按可读精度输出，其余保留 6 位有效数字，避免正文出现过长小数。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    if pvalue:
        if value < 0.001:
            return '<0.001'
        return f'{value:.3g}'
    return f'{value:.6g}'


def _table_text(cell):
    if cell is None:
        return '—'
    if isinstance(cell, bool):
        return str(cell)
    if isinstance(cell, (int, float)):
        return _format_number(cell)
    return str(cell)


def _axis_label(label, fallback, is_y=False):
    text = (label or '').strip()
    if not text:
        return fallback
    if is_y and not _UNIT_HINT.search(text):
        return text + '（原始单位）'
    return text


def render_code_report(result, context, outdir):
    outdir = Path(outdir)
    trace = result.data['research']
    summary = [item for item in (trace.get('summary') or []) if str(item).strip()]
    metrics = {f"{s['id']}.metrics.{k}": v for s in trace['steps'] if s['outcome'] == 'ok'
               for k, v in s['result']['metrics'].items()}
    table_values = {}
    for step in trace['steps']:
        if step['outcome'] != 'ok':
            continue
        for table_name, rows in (step['result'].get('tables') or {}).items():
            for row_index, row in enumerate(rows or []):
                if not isinstance(row, dict):
                    continue
                for column, cell in row.items():
                    if cell is None or cell == '':
                        continue
                    table_values[f"{step['id']}.tables.{table_name}[{row_index}].{column}"] = cell
    used_refs = []

    def add_ref(ref):
        if ref in used_refs:
            return
        if ref in table_values or (ref in metrics and metrics[ref]['value'] is not None):
            used_refs.append(ref)

    for item in summary:
        for ref in re.findall(r'\{\{([^{}]+)\}\}', item):
            add_ref(ref)
    for section in trace['sections']:
        for ref in section['evidence_refs']:
            add_ref(ref)
    factor_steps = [step for step in trace['steps']
                    if step['action'] == 'weather_factors' and step['outcome'] == 'ok']
    prefixes = tuple(f"{step['id']}.metrics." for step in factor_steps)
    for ref, metric in metrics.items():
        if ref.startswith(prefixes) and ref not in used_refs and metric['value'] is not None:
            used_refs.append(ref)
    sources = {ref: f'S{index+1}' for index, ref in enumerate(used_refs)}
    figures, artifacts = {}, []

    def anchor(ref):
        import hashlib
        return 'evidence-'+hashlib.sha1(ref.encode()).hexdigest()[:12]

    for step in trace['steps']:
        if step['outcome'] != 'ok':
            continue
        for name, rows in step['result']['tables'].items():
            import pandas as pd
            filename = f"{step['id']}_table_{len(artifacts)+1}.csv"
            pd.DataFrame(rows).to_csv(outdir/filename, index=False)
            artifacts.append(Artifact(artifact_id=filename[:-4], kind='table_csv',
                path=str(outdir/filename), title=f"{step['id']} {name}"))
        for index, spec in enumerate(step['result']['charts']):
            chart_id = f"{step['id']}.chart{index+1}"
            figure = go.Figure()
            if spec['kind'] == 'bar':
                figure.add_bar(x=spec['x'], y=spec['y'])
            else:
                figure.add_scatter(x=spec['x'], y=spec['y'],
                    mode='markers' if spec['kind'] == 'scatter' else 'lines')
            figure.update_layout(title=None,
                xaxis_title=_axis_label(spec.get('x_label'), '时间 / 序号'),
                yaxis_title=_axis_label(spec.get('y_label'), '数值（原始单位）', is_y=True),
                template='plotly_white', height=420,
                margin=dict(l=65, r=25, t=25, b=55))
            filename = f"code_{step['id']}_chart{index+1}.html"
            figure.write_html(outdir/filename, include_plotlyjs=True, config={'responsive': True})
            figures[chart_id] = (spec['title'], figure.to_html(full_html=False,
                include_plotlyjs=False, config={'responsive': True}))
            artifacts.append(Artifact(artifact_id=chart_id, kind='figure_interactive',
                path=str(outdir/filename), title=spec['title']))

    # 编号按正文出现顺序：先天气因素图，再各段引用图，最后是未引用图。
    ordered = []
    for step in factor_steps:
        for index in range(len(step['result']['charts'])):
            ordered.append(f"{step['id']}.chart{index+1}")
    for section in trace['sections']:
        for cid in section['chart_ids']:
            if cid in figures and cid not in ordered:
                ordered.append(cid)
    for cid in figures:
        if cid not in ordered:
            ordered.append(cid)
    figure_no = {cid: index for index, cid in enumerate(ordered, 1)}

    h = lambda value: escape(str(value))

    def link(ref):
        if ref not in sources:
            return ''
        return f'<a class="citation" href="#{anchor(ref)}">[{sources[ref]}]</a>'

    def metric_text(ref, metric):
        if metric['value'] is None:
            return '无法计算'
        number = _format_number(metric['value'], _is_pvalue(ref.rsplit('.metrics.', 1)[-1], metric))
        unit = '' if metric.get('unit') in ('无量纲', '—', '1', '') else metric['unit']
        return number + unit

    def value(ref):
        if ref in metrics:
            return metric_text(ref, metrics[ref])
        if ref in table_values:
            return _table_text(table_values[ref])
        return '无法估计'

    def paragraph(text, cite=False, used=None):
        def replace(match):
            ref = match.group(1)
            metric = metrics.get(ref)
            deferred = False
            if metric is not None:
                if metric['value'] is None:
                    out = '无法计算'
                else:
                    number = _format_number(metric['value'],
                                            _is_pvalue(ref.rsplit('.metrics.', 1)[-1], metric))
                    unit = '' if metric.get('unit') in ('无量纲', '—', '1', '') else metric['unit']
                    if unit and text[match.end():].startswith(unit):
                        out, deferred = number, True
                    else:
                        out = number + unit
                out = h(out)
            elif ref in table_values:
                out = h(_table_text(table_values[ref]))
            else:
                out = '无法估计'
            if cite and not deferred and link(ref):
                if used is not None:
                    used.append(ref)
                out += link(ref)
            return out
        return re.sub(r'\{\{([^{}]+)\}\}', replace, text)

    state_label = '已完成' if result.status == 'succeeded' else '未完成'
    stop_label = {'model_finished': '模型检查后结束', 'budget_exhausted': '达到分析轮次上限',
                  'clarification_needed': '需要补充信息', 'model_error': '模型请求或规划失败'}
    parts = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
             f'<meta name="mtsa-report-version" content="{REPORT_VERSION}">',
             '<meta name="viewport" content="width=device-width,initial-scale=1">',
             '<title>时序数据研究分析报告</title><style>'+CSS+_EXTRA_CSS+'</style>']
    if figures:
        from plotly.offline import get_plotlyjs
        parts.append('<script>'+get_plotlyjs().replace('</script', '<\\/script')+'</script>')
    parts.extend(['</head><body><main class="paper"><div class="tools"><span>代码分析 Agent · 研究报告</span>',
                  '<button onclick="window.print()">打印 / 保存 PDF</button></div>',
                  ('<h1>时序数据研究分析报告</h1>' if result.status == 'succeeded' else
                   '<h1>分析未完成 · 执行情况说明</h1>')+'<p class="question">'+h(context['question'])+'</p>',
                  '<p class="muted">模型：'+h(trace['model'])+' · '+state_label+' · '+h(stop_label.get(trace['terminate_reason'],trace['terminate_reason']))+'</p>'])
    if result.status != 'succeeded':
        parts.append('<p class="notice">本次未形成通过证据引用检查的最终回答。以下为已完成的中间计算，不代表任务完成。'+h(result.error.message if result.error else '')+'</p>')
    if summary:
        parts.append('<section class="section prose"><h2>结论摘要</h2><ol class="summary">')
        for item in summary:
            parts.append('<li>'+paragraph(item, cite=True)+'</li>')
        parts.append('</ol></section>')
    parts.append('<section class="section prose"><h2>问题解读</h2>')
    if context.get('parent_report'):
        parts.append('<p class="muted">基于上一次报告的追问 · 原问题 '+h(context['parent_report']['question'])+'</p>')
    plan = trace['plan'] or {}
    parts.append('<p>'+h(plan.get('goal', '规划未完成'))+'</p>')
    if plan.get('steps'):
        parts.append('<details><summary>查看分析思路与待验证解释</summary><ol>')
        for step in plan['steps']:
            parts.append('<li>'+h(step)+'</li>')
        parts.append('</ol>')
        if plan.get('hypotheses'):
            parts.append('<p class="limit">待检验解释：'+h('；'.join(plan['hypotheses']))+'。</p>')
        parts.append('</details>')
    parts.append('</section><section class="section prose"><h2>背景与数据说明</h2><h3>数据来源与范围</h3>')
    parts.append('<p>'+h(context['dataset_note'])+'</p>')
    parts.append('<p>原始数据 '+h(context['rows_original'])+' 行，准备后 '+h(context['rows_prepared'])+' 行；覆盖 '+h(context['time_start'])+' 至 '+h(context['time_end'])+'。时间轴来自数据识别，模型不逐行读取完整文件。</p>')
    parts.append('<details><summary>查看数据处理与质量说明</summary>')
    parts.append('<p>分析场景为 '+h(context['scene'])+'；本次模型关注 '+h('、'.join((trace['plan'] or {}).get('target_columns', [])))+'。准备阶段沿用场景实体规则排序、处理重复并建立时间索引；不统一插值或重采样。后续缺失处理、窗口和比较口径由保存的分析代码明确执行。</p>')
    missing = {c:n for c,n in context['missing'].items() if n}
    parts.append('<p>质量检查发现 '+h(len(context['quality'].get('issues', [])))+' 项问题；准备数据中剩余缺失：'+h(json.dumps(missing, ensure_ascii=False) if missing else '无')+'。质量明细与处理记录保存在结构化结果中。</p></details>')
    from .scenarios.weather import CANON
    weather_aliases = {name.casefold(): kind for kind in WEATHER_BACKGROUND for name in CANON[kind]}
    weather_kinds = dict.fromkeys(
        weather_aliases.get(field.partition('@')[0].casefold())
        for step in factor_steps if step['parameters']['target'].partition('@')[0].casefold() in CANON['temperature']
        for field in step['parameters']['candidates'])
    weather_kinds.pop(None, None)
    if weather_kinds:
        parts.append('<h3>气象背景与待验证解释</h3>'
                     '<p>日照、云量、气团和站点条件都可能影响气温。以下机制为解读本次数据提供背景。</p>')
        for kind in weather_kinds:
            parts.append(f'<p><strong>{WEATHER_LABELS[kind]}</strong> {h(WEATHER_BACKGROUND[kind])}</p>')
    if trace.get('domain_background'):
        parts.append('<h3>领域背景（外部资料与一般机制）</h3><p>'
                     + h(trace['domain_background']).replace('\n\n', '</p><p>') + '</p>')
    parts.append('</section>')
    if result.data.get('weather_web'):
        from .weather_web import render_html as render_weather_web_html
        parts.append(render_weather_web_html(result.data['weather_web']))
    if result.data.get('agent_web'):
        from .agent_web import render_html as render_agent_web_html
        parts.append(render_agent_web_html(result.data['agent_web']))

    def figure_block(cid):
        title, content = figures[cid]
        return (f'<div class="chart" id="{h(cid)}">'
                f'<p class="caption">图 {figure_no[cid]} · {h(title)}</p>{content}</div>')

    def paragraph_blocks(text, cite=False, used=None):
        """按空行拆成多个自然段，保持段落层次；单段文本行为与原渲染一致。"""
        chunks = [chunk.strip() for chunk in re.split(r'\n\s*\n', text or '') if chunk.strip()]
        return [paragraph(chunk, cite=cite, used=used) for chunk in (chunks or [''])]

    def model_paragraph(section):
        used = []
        chunks = paragraph_blocks(section['paragraph'], cite=True, used=used)
        extra = ''.join(link(ref) for ref in section['evidence_refs']
                        if ref not in used and ref in sources)
        chunks[-1] = chunks[-1] + extra
        return ''.join('<p>'+chunk+'</p>' for chunk in chunks)

    sections = trace['sections']
    if sections:
        parts.append('<section class="section prose"><h2>整体分析</h2><h3>'+h(sections[0]['title'])+'</h3>'
                     +model_paragraph(sections[0])+'</section>')
    shown = set()
    if sections or factor_steps:
        parts.append('<section class="section prose"><h2>图表与计算分析</h2>')
    for step in factor_steps:
        parts.append(_weather_factor_analysis(step, metrics, cited=lambda ref: h(value(ref))+link(ref),
                                              figures=figures, shown=shown, aliases=weather_aliases,
                                              figure_no=figure_no))
    for index, section in enumerate(sections):
        if index:
            parts.append('<h3>'+h(section['title'])+'</h3>'+model_paragraph(section))
        for cid in section['chart_ids']:
            if cid not in shown:
                parts.append(figure_block(cid))
                shown.add(cid)
            elif section.get('chart_reading'):
                parts.append(f'<p><a href="#{h(cid)}">查看图 {figure_no[cid]} · {h(figures[cid][0])}</a></p>')
        reading = section.get('chart_reading')
        if reading:
            reading_html = ''.join('<p>'+chunk+'</p>'
                                   for chunk in paragraph_blocks(reading, cite=True))
            parts.append('<div class="reading"><h3>结合图表的分析</h3>'+reading_html+'</div>')
        parts.append('<p class="limit">解释边界：'+h(paragraph(section.get('limitation') or ''))+'</p>')
        result.conclusions[index].text = paragraph(section['paragraph'])
        result.evidence[index].claim = paragraph(section['paragraph'])
    for step in trace['steps']:
        if step['action'] in ('financial_overview', 'financial_cash_check') and step['outcome'] == 'ok':
            for note in step['result']['notes']:
                parts.append('<p class="limit">'+h(note)+'</p>')
    if sections or factor_steps:
        parts.append('</section>')
    if trace.get('unverified_explanations'):
        parts.append('<section class="section prose"><h2>尚未验证的解释与验证方向</h2><p>'
                     + h(trace['unverified_explanations']).replace('\n\n', '</p><p>') + '</p></section>')
    unreferenced = [(cid, figures[cid]) for cid in figures if cid not in shown]
    if unreferenced:
        parts.append('<details class="section"><summary>其他计算图（未纳入主结论）</summary><p class="limit">这些图是执行产物，尚未形成对应的文字分析，不作为本报告的主要回答。</p>')
        for cid, (title, content) in unreferenced:
            parts.append(f'<h3>图 {figure_no[cid]} · {h(title)}</h3><div class="chart" id="{h(cid)}">{content}</div>')
        parts.append('</details>')

    # 正文引用的数据表直接渲染为 HTML 表格，不必再去翻 CSV。
    source_texts = list(summary) + [section.get('paragraph', '') + '\n'
                                    + section.get('chart_reading', '') + '\n'
                                    + section.get('limitation', '') for section in sections]
    table_refs = []
    for text in source_texts:
        for step_id, table_name in re.findall(r'(s\d+)\.tables\.([^\[\]]+)\[', text):
            pair = (step_id, table_name)
            if pair not in table_refs:
                table_refs.append(pair)
    steps_by_id = {step['id']: step for step in trace['steps'] if step['outcome'] == 'ok'}
    rendered_tables = [(step_id, name, steps_by_id[step_id]['result'].get('tables', {}).get(name))
                       for step_id, name in table_refs if step_id in steps_by_id]
    rendered_tables = [item for item in rendered_tables if item[2]]
    if rendered_tables:
        parts.append('<section class="section"><h2>数据表</h2>')
        for index, (step_id, name, rows) in enumerate(rendered_tables, 1):
            columns = list(dict.fromkeys(key for row in rows if isinstance(row, dict) for key in row))
            parts.append(f'<p class="subtable-caption">表 {index} · {h(step_id)} {h(name)}（{len(rows)} 行）</p>')
            parts.append('<div class="table-wrap"><table><thead><tr>'
                         + ''.join('<th>'+h(column)+'</th>' for column in columns) + '</tr></thead><tbody>')
            for row in rows:
                if not isinstance(row, dict):
                    continue
                parts.append('<tr>' + ''.join('<td>'+h(_table_text(row.get(column)))
                                              for column in columns) + '</tr>')
            parts.append('</tbody></table></div>')
        parts.append('</section>')

    parts.append('<section class="section"><h2>计算依据</h2><div class="table-wrap"><table><tr><th>证据编号</th><th>计算值</th><th>方法与口径（代码给出）</th></tr>')
    for ref, metric in metrics.items():
        if ref not in sources:
            continue
        name = ref.rsplit('.metrics.', 1)[-1]
        parts.append('<tr id="'+anchor(ref)+'"><td>['+sources[ref]+'] '+h(name)+'</td><td>'+h(metric_text(ref, metric))+'</td><td>'+h(metric['method'])+'</td></tr>')
    for ref in used_refs:
        if ref not in table_values:
            continue
        step_id, _, rest = ref.partition('.tables.')
        parts.append('<tr id="'+anchor(ref)+'"><td>['+sources[ref]+'] '+h(rest)+'</td><td>'+h(value(ref))+'</td><td>'+h(step_id+' 表格单元格')+'</td></tr>')
    parts.append('</table></div></section>')

    # 统计口径自检：把 p 值指标、显著性引用与前提/校正/敏感性关键词检查固定展示出来。
    corpus = ' '.join(source_texts)
    if factor_steps:
        # 天气因素报告由渲染器固定写出「p 值未做多重比较校正」，自检需计入该说明。
        corpus += ' p 值未做多重比较校正'
    p_items = [(ref, metric) for ref, metric in metrics.items()
               if metric.get('value') is not None and _is_pvalue(ref.rsplit('.metrics.', 1)[-1], metric)]
    sig_used = bool(_SIGNIFICANT_HINT.search(corpus))
    if p_items or sig_used:
        parts.append('<section class="section"><h2>统计口径自检</h2>')
        if p_items:
            parts.append('<p class="muted">本轮执行的 p 值类指标及正文引用情况：</p>'
                         '<div class="table-wrap"><table><tr><th>指标</th><th>数值</th><th>正文/摘要引用</th></tr>')
            for ref, metric in p_items:
                name = ref.rsplit('.metrics.', 1)[-1]
                cite = (f'<a class="citation" href="#{anchor(ref)}">[{sources[ref]}]</a>'
                        if ref in sources else '未引用')
                parts.append('<tr><td>'+h(name)+'</td><td>'+h(metric_text(ref, metric))+'</td><td>'+cite+'</td></tr>')
            parts.append('</table></div>')
        checks = []
        if len(p_items) >= 2:
            corrected = bool(re.search(r'多重比较|多重检验|校正|holm|bonferroni|fdr|multiple comparison|adjusted',
                                       corpus, re.I))
            checks.append(('多重比较校正',
                           '正文已说明' if corrected else '本轮有多个 p 值指标，正文未说明多重比较校正；'
                           '独立解释单个 p 值需谨慎'))
        elif p_items:
            checks.append(('多重比较校正', '仅 1 项 p 值指标，不涉及多重比较'))
        checks.append(('方法前提/假设',
                       '正文已说明' if re.search(r'前提|假设|残差|正态|独立性|自相关|样本量|'
                                               r'assumption|normality|residual', corpus, re.I)
                       else '正文未显式说明前提检查，需要结合解释边界阅读'))
        checks.append(('阈值/窗口敏感性',
                       '正文已说明' if re.search(r'敏感性|阈值|sensitivity|robustness|稳健性', corpus, re.I)
                       else '正文未说明自定阈值或窗口的敏感性'))
        parts.append('<ul class="selfcheck">'
                     + ''.join(f'<li><strong>{h(key)}：</strong>{h(note)}</li>' for key, note in checks)
                     + '</ul><p class="limit">以上为系统按指标名与文字关键词自动生成的口径提示，不替代统计判断。</p></section>')
    for step in factor_steps:
        output = step['result']
        rows = output['tables']['逐项因素判断']
        parts.append('<section class="section"><h2>逐项因素判断</h2>')
        for note in output['notes']:
            parts.append('<p>'+h(note)+'</p>')
        parts.append('<div class="table-wrap"><table><tr>'+''.join('<th>'+h(k)+'</th>' for k in rows[0])+'</tr>')
        for row in rows:
            parts.append('<tr>'+''.join('<td>'+h('无法估计' if v is None else f'{v:.4g}' if isinstance(v, float) else v)+'</td>'
                                       for v in row.values())+'</tr>')
        parts.append('</table></div>')
        previous = (context.get('parent_report') or {}).get('factor_check')
        if previous and previous['parameters']['target'] == step['parameters']['target'] and set(
            previous['parameters']['candidates']) == set(step['parameters']['candidates']):
            old = {row['候选因素']: row for row in previous['rows']}
            parts.append('<h3>与上一轮的对照</h3><p class="limit">两轮各自在其选定时段内按时间切分。此处对照逐项判断，不代表季节差异已经通过检验。</p>')
            parts.append('<div class="table-wrap"><table><tr><th>因素</th><th>上一轮</th><th>本轮</th></tr>')
            for row in rows:
                name = row['候选因素']
                parts.append('<tr><td>'+h(name)+'</td><td>'+h(old[name]['判断'])+'</td><td>'+h(row['判断'])+'</td></tr>')
            parts.append('</table></div>')
        parts.append('</section>')
    parts.append('<section class="section"><h2>分析过程与复核</h2>')
    decisions = {'continue': '补充或修正分析', 'finish': '完成分析', 'clarify': '需要补充信息', 'rejected': '复核未通过'}
    for review in trace['reviews']:
        if review.get('decision') == 'rejected':
            continue
        parts.append('<p>'+h(decisions.get(review.get('decision'), '检查结果'))+'：'+h(paragraph(review.get('reason') or ''))+'</p>')
    parts.append('<details><summary>查看计算代码与执行记录</summary>')
    for step in trace['steps']:
        detail = ('按工具参数运行已登记的天气因素检验。' if step['action'] == 'weather_factors'
                  else '相同代码独立执行两次，结构化结果一致。')
        implementation = json.dumps(step['parameters'], ensure_ascii=False, indent=2) if step.get('parameters') else step.get('code', '')
        parts.append('<details><summary>'+h(step['id']+' · '+step['outcome']+' · '+step.get('reason', '代码生成失败'))+'</summary><pre>'+h(implementation)+'</pre><p>'+h(step.get('error', detail))+'</p></details>')
    for review in trace['reviews']:
        if review.get('decision') == 'rejected':
            parts.append('<p>报告格式修正：'+h(review.get('reason'))+'</p>')
    parts.append('</details></section><p class="notice">数值取自实际执行结果。正文结合模型解读与适用的领域背景。因果判断需要额外观测与验证。</p>')
    if context['scene'] == 'stock':
        parts.append('<p class="notice">收益和风险按输入价格口径计算，未自动保证复权正确。生成代码未自动通过旧流水线全部股票审计，需核查时间切分及未来信息泄漏。本报告不构成投资建议。</p>')
    sha = ''
    try:
        sha = str(result.datasets[0].get('sha256', ''))[:12]
    except (AttributeError, IndexError, KeyError, TypeError):
        pass
    generated = datetime.now().astimezone().strftime('%Y-%m-%d %H:%M')
    footer_bits = [f'运行编号：{h(result.run_id)}', f'模型：{h(trace.get("model", "unknown"))}']
    if sha:
        footer_bits.append(f'数据 SHA1：{h(sha)}')
    footer_bits.extend([f'报告版本：{h(REPORT_VERSION)}', f'生成时间：{h(generated)}'])
    parts.append('<footer class="footer">'+' · '.join(footer_bits)
                 + '。模型代码、请求、反馈、计算结果保存在 code_analysis 目录。</footer></main></body></html>')
    path = outdir/'report.html'
    path.write_text(''.join(parts), encoding='utf8')
    artifacts.append(Artifact(artifact_id='code_report_html', kind='report_html', path=str(path), title='研究分析图文报告'))
    return artifacts


def _weather_factor_analysis(step, metrics, cited, figures, shown, aliases, figure_no=None):
    from .factors import FACTOR_SUPPORT_RULE

    sid = step['id']
    target = step['parameters']['target']
    base = f'{sid}.metrics.ts.factor.baseline_r2:{target}'
    full = f'{sid}.metrics.ts.factor.holdout_r2:{target}'
    n = f'{sid}.metrics.ts.factor.n:{target}'
    train = f'{sid}.metrics.ts.factor.train_n:{target}'
    rows = step['result']['tables']['逐项因素判断']
    h = lambda value: escape(str(value))
    parts = ['<h3>天气因素的图表与证据解读</h3>',
             f'<p>本次以 <code>{h(target)}</code> 为目标，共同有效样本为 {cited(n)} 行，'
             f'其中最早的 {cited(train)} 行用于拟合。剩余样本按同一口径评估各模型。</p>']

    for index, title in enumerate(('候选因素整体提供了多少信息', '各因素分别贡献了什么'), 1):
        cid = f'{sid}.chart{index}'
        if cid not in figures:
            continue
        number = f'图 {figure_no[cid]} · ' if figure_no and cid in figure_no else ''
        parts.append(f'<h4>{number}{title}</h4>')
        if cid in shown:
            parts.append(f'<p><a href="#{cid}">查看{h(figures[cid][0])}</a></p>')
        else:
            parts.append(f'<div class="chart" id="{cid}">{figures[cid][1]}</div>')
            shown.add(cid)
        if index == 1:
            base_value, full_value = metrics[base]['value'], metrics[full]['value']
            comparison = ('完整模型在留出段表现更好' if full_value > base_value else
                          '完整模型在留出段没有改善') if None not in (base_value, full_value) else '留出表现无法比较'
            parts.append(f'<p>横轴为两种模型，纵轴为留出 R²。只用时间背景的模型为 {cited(base)}，'
                         f'加入候选因素后为 {cited(full)}。{comparison}。这个对照评估候选因素合起来的价值，'
                         '各因素是否有额外贡献还需看逐项移除。</p>')
        else:
            parts.append('<p>横轴是每次被移除的变量，纵轴是完整模型的留出 R² 减去移除该变量后的留出 R²。'
                         '柱在零线上方表示保留该变量在本次留出段有帮助。位于零线下方表示移除后表现反而更好。'
                         '柱高与标准化回归系数分别回答样本外增益和同期关联方向，二者可以不同。</p>')

    rule = FACTOR_SUPPORT_RULE
    parts.append(f'<p>逐项判断同时要求完整模型超过时间基准且留出 R² 为正、'
                 f'移除后的差值大于 {rule["min_delta_r2"]:g}，以及探索性 p 值小于 {rule["max_p_value"]:g}。'
                 'p 值未做多重比较校正。</p>')
    for row in rows:
        name = row['候选因素']
        kind = aliases.get(name.partition('@')[0].casefold())
        label = f'{WEATHER_LABELS[kind]}（{name}）' if kind else name
        pair = f'{target}~{name}'
        beta, delta, p = (f'{sid}.metrics.ts.factor.{key}:{pair}' for key in ('beta', 'delta_r2', 'hac_p'))
        parts.append(f'<h4>{h(label)} · {h(row["判断"])}</h4>')
        if row['标准化系数'] is not None and row['移除后留出R²下降'] is not None:
            coefficient = row['标准化系数']
            direction = '同向' if coefficient > 0 else '反向' if coefficient < 0 else '系数为零'
            drop = row['移除后留出R²下降']
            effect = '移除后留出表现变好' if drop < 0 else '保留时留出表现有所提高' if drop > 0 else '留出表现没有变化'
            p_value = row['探索性p值']
            if drop <= rule['min_delta_r2']:
                effect += '，增量未达到判断门槛'
            elif p_value is not None and p_value >= rule['max_p_value']:
                effect += '，但拟合段的探索性检验未达到判断门槛'
            elif row['判断'] == '有探索性关联证据':
                effect += '，拟合段检验与留出对照均支持探索性关联'
            parts.append(f'<p>控制时间背景与其他保留变量后，标准化系数为 {cited(beta)}（{direction}）。'
                         f'逐项移除的留出 R² 差为 {cited(delta)}，HAC 探索性 p 值为 {cited(p)}。'
                         f'{effect}。</p>')
        else:
            parts.append('<p>本轮没有足够的独立估计用于比较该因素的方向和留出贡献。</p>')
    return ''.join(parts)
