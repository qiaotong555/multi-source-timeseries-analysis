"""由已保存结果生成独立的图文阅读报告；不调用模型、不重新计算分析。"""
import hashlib
from html import escape
import json
from pathlib import Path
import re

from .models import Artifact

REPORT_VERSION='paragraph-v1'


def report_is_current(path):
    path=Path(path)
    if not path.is_file():
        return False
    with path.open(encoding='utf8') as stream:
        return f'name="mtsa-report-version" content="{REPORT_VERSION}"' in stream.read(512)


CSS = """
:root{--ink:#203932;--muted:#66746e;--accent:#216b58;--line:#dce4de;--paper:#f4f5ef}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.85 'Segoe UI','Microsoft YaHei',sans-serif}
.paper{max-width:1120px;margin:36px auto;background:white;padding:54px 64px;box-shadow:0 8px 40px #233d3010;border-top:5px solid var(--accent)}
.eyebrow{font-size:12px;letter-spacing:3px;color:var(--accent)}h1{font-size:34px;line-height:1.4;margin:15px 0 18px;font-weight:650}h2{font-size:25px;line-height:1.5;margin:0 0 20px}h3{font-size:17px;margin:0 0 10px}p{margin:10px 0 16px}.question{font-size:20px;max-width:900px}.muted,.caption{color:var(--muted)}.caption{font-size:13px}.meta{display:flex;flex-wrap:wrap;gap:10px 28px;font-size:13px;color:var(--muted);padding:18px 0 24px;border-bottom:1px solid var(--line)}
.tools{display:flex;justify-content:space-between;gap:14px;align-items:center;margin-bottom:28px}button{border:1px solid var(--line);background:#fff;padding:9px 16px;color:var(--ink);border-radius:5px;cursor:pointer;font:inherit;font-size:13px}
.section{padding:30px 0;border-bottom:1px solid var(--line)}.section-number{font-size:12px;letter-spacing:2px;color:var(--accent);margin-bottom:7px}.prose p{text-align:justify;line-height:2;margin:0 0 20px}.citation{font-size:11px;text-decoration:none;padding-left:3px}.support{font-size:14px;color:var(--muted);margin-bottom:18px}
.chart{width:100%;min-width:0;margin:16px 0;background:#fff;overflow:hidden;border:1px solid #edf0ec;border-radius:5px}.chart>div{width:100%!important;height:450px!important}.chart .plotly-graph-div{max-width:100%}.reading{padding:16px 20px;background:#f7f8f4;margin:18px 0}.reading p:last-child{margin-bottom:0}.claim{margin:20px 0}.claim p{margin-bottom:9px}.limit{font-size:14px;color:var(--muted)}a{color:var(--accent);text-underline-offset:3px;overflow-wrap:anywhere}details{margin:14px 0;font-size:14px}summary{cursor:pointer;color:var(--accent);padding:5px 0}details[open]>summary{margin-bottom:10px}.table-wrap{overflow:auto}table{width:100%;border-collapse:collapse;font-size:13px;margin:12px 0}th,td{padding:11px 13px;text-align:left;vertical-align:top;border-bottom:1px solid var(--line);overflow-wrap:anywhere}th{font-weight:600;background:#f3f6f2}td.code{font-size:11px;color:var(--muted)}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f7f3;padding:18px;font-size:12px;line-height:1.7}.notice{border-left:3px solid #b88940;padding:12px 18px;background:#faf5e9;font-size:14px}.tag{display:inline-block;font-size:12px;color:var(--accent);background:#eaf2eb;padding:2px 9px;border-radius:3px}.footer{padding-top:30px;font-size:12px;color:var(--muted)}ul{padding-left:22px}.model{border-left:3px solid #89a89c;padding-left:20px}
@media(max-width:760px){body{font-size:15px}.paper{margin:0;padding:28px 20px;box-shadow:none}h1{font-size:28px}h2{font-size:22px}.question{font-size:18px}.metric-strip{grid-template-columns:1fr}.tools{align-items:flex-start}.metric strong{font-size:24px}}
@media print{body{background:#fff;font-size:12px}.paper{max-width:none;margin:0;padding:12mm;border:0;box-shadow:none}.tools button,details:not([open]){display:none}h1{font-size:26px}h2{font-size:20px}.chart,.claim,.metric-strip{break-inside:avoid}.section{padding:20px 0}details{font-size:11px}a{color:inherit} .footer{font-size:10px}}
"""

CATEGORIES = {
    'wx_series':('趋势','波动'), 'wx_corr':('相关性','滞后关系'), 'wx_spectrum':('周期',),
    'wx_month':('季节性',),'wx_box_month':('季节性',),'wx_calendar':('极端值',),
    'wx_anomaly':('异常检测','变化点','极端值'),'wx_factors':('因素分析',),
    'stk_series':('趋势',),'stk_nav':('收益','回撤'),'stk_rolling':('波动','风险比率','基准相关'),
    'stk_corr':('相关性','基准相关'),'stk_volprice':('量价关系',),'stk_fold':('回测',),
    'stk_anomaly':('异常检测','变化点'),'stk_factors':('因素分析',),'stk_spectrum':('周期',),
}
GUIDES = {
    'factors':'柱高表示移除该候选后，留出数据上的模型表现变化。先看完整模型是否有效，再判断候选是否提供稳定的额外关联；这不是因果贡献比例。',
    'corr':'颜色和相关系数用于观察变量是否共同变化。正负表示方向，绝对值表示关联强弱；共同变化不代表一个变量引起另一个变量变化。',
    'spectrum':'横轴为频率，纵轴为功率谱密度。较明显的峰表示相应频率成分较强，周期估计还受采样与样本长度影响。',
    'anomaly':'曲线展示观测变化，标记定位值得核查的异常候选或变化点。候选不等于已经确认的故障或业务事件。',
    'nav':'收益曲线描述当前价格口径下的历史变化，回撤描述相对历史高点的下降。历史表现不代表未来收益。',
    'series':'先看整体走向，再关注波动与明显变化区间；具体判断以本次实际计算及下方证据为准。',
}


def _h(value):
    return escape(str(value if value is not None else '—'),quote=True)


def _readable(value):
    text=str(value or '')
    labels={'temperature':'温度','humidity':'湿度','pressure':'气压','wind_speed':'风速',
            'rainfall':'降雨量','close':'收盘价','benchmark':'基准','volume':'成交量'}
    for field,label in labels.items():
        text=re.sub(r'(?<![a-zA-Z0-9_])'+field+r'(?![a-zA-Z0-9_])',label,text)
    return _h(text)


def _metric_anchor(key):
    return 'metric-'+hashlib.sha1(key.encode('utf8')).hexdigest()[:12]


def _value(row):
    from .report import _fmt
    value=row.get('value')
    if value is not None and row.get('metric_id') in ('stk.ret.cumulative','stk.ret.annualized','stk.risk.max_drawdown'):
        return f'{value*100:.2f}%'
    return _fmt(value)


def _chart_body(artifact, outdir):
    # 仅取当前产物目录中的同名文件，不根据记录读取其他服务端路径。
    name=Path(artifact.get('path','')).name
    path=(outdir/name).resolve()
    if path.parent!=outdir.resolve() or path.suffix.lower()!='.html' or not path.is_file():
        return '<p class="notice">图表文件不可用，请核对本次运行的图表产物。</p>',False
    content=path.read_text(encoding='utf8')
    body=re.search(r'<body[^>]*>(.*)</body>',content,re.S|re.I)
    if body is None or 'Plotly.newPlot' not in body.group(1):
        return '<p class="notice">图表文件不可用：未识别到本项目的交互图内容。</p>',False
    # 绘图库在报告中只嵌入一次；各图沿用已经生成的Plotly绘制脚本与数值。
    content=re.sub(r'<script\b[^>]*\bsrc\s*=\s*["\'][^"\']+["\'][^>]*>\s*</script>','',body.group(1),flags=re.I)
    return '<div class="chart">'+content+'</div>',True


def render_html_report(result, outdir, filename='report.html'):
    """接受AnalysisResult或其JSON字典，返回可离线打开的HTML产物。"""
    if hasattr(result,'model_dump'):
        result=result.model_dump(mode='json')
    outdir=Path(outdir)
    outdir.mkdir(parents=True,exist_ok=True)
    data=result.get('data') or {}
    from .report_narrative import build_narrative
    narrative=build_narrative(result)
    claim_reviews={id(c):r for c,r in zip(result.get('conclusions') or [],narrative['claim_reviews'])}
    plan=data.get('plan') or {}
    info=(result.get('datasets') or [{}])[0]
    metrics=list(data.get('metrics') or [])+list(data.get('scenario_metrics') or [])
    evmap={e['evidence_id']:e for e in result.get('evidence',[])}
    claims=result.get('conclusions') or []
    if any(c.get('category')=='因素分析' for c in claims):
        # 旧结果在追加因素结论前保留了无结论占位；阅读正文应展示最终有效结论。
        claims=[c for c in claims if not (c.get('category')=='总体' and
            c.get('text')=='样本量或字段不足，未生成可支持的结构化结论。')]
    scene={'weather':'天气','stock':'股票','financial':'财务报表','csi':'WiFi CSI','lottery':'彩票统计','csi':'WiFi CSI','lottery':'彩票'}.get(plan.get('scene_id'),'时序')
    question=plan.get('question') or info.get('question') or '本次时序分析'

    def evidence_links(ids):
        return '、'.join(f'<a href="#{_metric_anchor(i)}">{_h(i)}</a>' for i in ids)

    def paragraph_html(paragraph):
        citations=''.join(f'<sup><a class="citation" href="#source-{n}">[{n}]</a></sup>' for n in paragraph['sources'])
        return '<p>'+_readable(paragraph['text'])+citations+'</p>'

    def claim_html(claim):
        review=claim_reviews.get(id(claim),{})
        refs=[m for eid in claim.get('evidence_ids',[]) for m in evmap.get(eid,{}).get('metric_ids',[])]
        paths=[m for eid in claim.get('evidence_ids',[]) for m in evmap.get(eid,{}).get('data_refs',[])]
        evidence=(evidence_links(refs) or '')+('；数据位置：'+_h('、'.join(paths)) if paths else '')
        text=(claim.get('text') if review.get('support')!='abstain' else
              '该条文字结论的复核未通过：'+review.get('reason','依据不足')+'。当前无法判定，暂不采用原结论。')
        return ('<div class="claim prose">'+paragraph_html({'text':text,'sources':review.get('sources',[])})
            +'<details><summary>查看计算依据与方法限制</summary>'+(evidence or '见结构化结果中的证据记录')
            +('<p class="limit">解释范围：'+_h(claim['limitations'])+'</p>' if claim.get('limitations') else '')
            +'</details></div>')

    parts=['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f'<meta name="mtsa-report-version" content="{REPORT_VERSION}"><title>'+_h(scene+'时序分析报告')+'</title><style>'+CSS+'</style></head><body><main class="paper">',
        '<div class="tools"><span class="eyebrow">MTSA / ANALYSIS REPORT</span><button onclick="window.print()">打印 / 保存为 PDF</button></div>',
        '<header><span class="tag">'+_h(scene)+'数据分析</span><h1>时序分析报告</h1>',
        '<p class="question">'+_h(question)+'</p><div class="meta"><span>生成日期 '+_h(result.get('created_at',''))[:10]+'</span>',
        '<span>分析变量 '+_readable('、'.join(plan.get('target_columns') or []))+'</span>',
        '<span>有效数据 '+_h(data.get('clean',{}).get('rows',info.get('row_count')))+' 行</span></div></header>']
    main_claims=[c for c in claims if c.get('category') not in ('数据校验','复权校验','免责声明','数据口径')]
    stock_report=plan.get('scene_id')=='stock'
    if stock_report:
        parts.append('<section class="section prose"><h2>问题解读</h2>'
                     '<p>本次问题为「'+_h(question)+'」。分析范围由本次计划和已执行的计算确定。</p></section>')
    parts.append('<section class="section prose"><h2>背景与数据说明</h2>' if stock_report else
                 '<section class="section prose"><div class="section-number">01 / DATA</div><h2>数据来源与分析口径</h2>')
    parts.extend(paragraph_html(p) for p in narrative['data_paragraphs'])
    if data.get('weather_web'):
        from .weather_web import render_html as render_weather_web_html
        parts.append(render_weather_web_html(data['weather_web']))
    if stock_report and narrative['stock_paragraphs']:
        parts.append('<h3>理解收益、回撤和复权</h3>'
                     '<p>累计收益取决于区间起点与终点；最大回撤取决于途中先出现的高点和随后出现的低点。'
                     '拆股和分红可能改变价格口径，收益和回撤均需结合所用价格序列阅读。</p>')
    parts.append('</section><section class="section prose"><h2>整体分析</h2>' if stock_report else
                 '</section><section class="section prose"><div class="section-number">02 / ANALYSIS</div><h2>围绕问题的分析</h2>')
    if not main_claims:
        parts.append('<p class="notice">原始结果尚未形成可支持的文字结论。下文只说明已有且可定位的计算；未计算或依据不足的部分不作判断。</p>')
    if narrative['factor_paragraphs']:
        parts.extend(paragraph_html(p) for p in narrative['factor_paragraphs'][:2])
        status='获得探索性支持' if narrative['factor_review']['support']=='supported' else '无法判定（ABSTAIN）'
        parts.append('<p class="support">本次因素解释状态：'+status+'。支持仅指统计关联，不是确定原因。</p>')
    elif narrative['stock_paragraphs']:
        parts.append(paragraph_html(narrative['stock_paragraphs'][0]))
    elif narrative['correlation_paragraphs']:
        parts.append('<p>本次从已执行的相关计算判断变量是否共同变化，再结合图表核对关系的方向。相关系数描述本次样本的关系，不能替代影响因素或因果检验。</p>')
    elif main_claims:
        parts.extend(claim_html(c) for c in main_claims[:3])
    parts.extend(paragraph_html(p) for p in narrative['forecast_paragraphs'])
    parts.append('</section>')

    review=(data.get('agent') or {}).get('assessment')
    if review:
        parts.append('<section class="section"><div class="section-number">MODEL REVIEW</div><h2>对这些结果的进一步解释</h2><p class="caption">以下为模型基于计算证据提出的解释性意见，仍需结合方法前提与领域知识核查。</p><div class="model">')
        parts.extend(paragraph_html(p) for p in narrative['model_paragraphs'])
        parts.append('<p class="limit">解释局限：'+_h('；'.join(review.get('limitations',[])))+'</p>')
        if review.get('next_data'):
            parts.append('<p>进一步核查需要：'+_h('；'.join(review['next_data']))+'</p>')
        parts.append('</div></section>')

    figures=[a for a in result.get('artifacts',[]) if a.get('kind')=='figure_interactive']
    if stock_report and figures:
        parts.append('<section class="section"><h2>图表与计算分析</h2></section>')
    has_chart=False
    matched=set()
    if not figures:
        parts.append('<section class="section"><h2>图表与分析</h2><p class="notice">本次没有可展示的图表，不代表数据中不存在变化或异常。</p></section>')
    factor_shown=False
    for number,artifact in enumerate(figures,3):
        chart_id=artifact.get('artifact_id','').removeprefix('art_fig_')
        content,loaded=_chart_body(artifact,outdir)
        has_chart=has_chart or loaded
        categories=CATEGORIES.get(chart_id,())
        related=[(i,c) for i,c in enumerate(claims) if c.get('category') in categories]
        chart_title=_h(artifact.get('title','分析图表'))
        parts.append('<section class="section"><h3>'+chart_title+'</h3>' if stock_report else
                     '<section class="section"><div class="section-number">'+f'{number:02d} / EVIDENCE'
                     +'</div><h2>'+chart_title+'</h2>')
        parts.append(content)
        guide=next((v for k,v in GUIDES.items() if chart_id.endswith(k)), '图表展示本次选定变量的实际结果；解释以相邻的计算结论和证据为准。')
        parts.append('<details class="reading"><summary>这张图怎么看</summary><p>'+_h(guide)+'</p></details>')
        if chart_id.endswith('factors') and narrative['factor_paragraphs']:
            parts.append('<div class="prose">'+''.join(paragraph_html(p) for p in narrative['factor_paragraphs'][2:])+'</div>')
            matched.update(i for i,c in related)
            factor_shown=True
        elif chart_id=='stk_nav' and narrative['stock_paragraphs']:
            parts.append('<p>沿日期横轴阅读累计收益与回撤。累计收益曲线以区间起点为基准，'
                         '回撤曲线为零时对应当时的历史高点，谷底对应本区间最大的下跌幅度。'
                         '两条曲线结合起来，能区分期末表现和持有过程中的下行风险。</p>')
            parts.extend(paragraph_html(p) for p in narrative['stock_paragraphs'][1:])
            matched.update(i for i,c in related)
        elif chart_id.endswith('corr') and narrative['correlation_paragraphs']:
            parts.extend(paragraph_html(p) for p in narrative['correlation_paragraphs'])
            for i,c in related:
                if claim_reviews.get(id(c),{}).get('support')=='abstain':
                    parts.append(claim_html(c))
                matched.add(i)
        elif related:
            parts.append('<h3>结合计算结果的分析</h3>')
            for index,claim in related:
                matched.add(index)
                parts.append(claim_html(claim))
        else:
            parts.append('<p class="limit">本图未形成单独的可支持结论，不根据图形外观补写原因。</p>')
        parts.append('</section>')
    if narrative['factor_paragraphs'] and not factor_shown:
        parts.append('<section class="section prose"><h2>因素判断与证据不足之处</h2>'+''.join(paragraph_html(p) for p in narrative['factor_paragraphs'][2:])+'</section>')
    if narrative['sources']:
        parts.append('<section class="section"><h2>数据来源与计算证据</h2><p class="caption">正文中的编号指向本次保存结果的位置，并非外部文献引用。</p>')
        for s in narrative['sources']:
            value=json.dumps(s['value'],ensure_ascii=False)
            parts.append(f'<details id="source-{s["id"]}"><summary>[{s["id"]}] '+_h(s['label'])+'</summary><p class="caption">位置：'+_h(s['location'])+'</p><pre>'+_h(value)+'</pre>'+('' if s['resolved'] else '<p class="notice">此来源无法定位，不应据此形成结论。</p>')+'</details>')
        parts.append('</section>')
    remaining=[c for i,c in enumerate(claims) if i not in matched]
    if remaining:
        parts.append('<details class="section"><summary>其他分析结论与口径说明</summary>'+''.join(claim_html(c) for c in remaining)+'</details>')
    parts.append('<section class="section"><h2>数据与方法的阅读边界</h2>')
    limitations=list(dict.fromkeys(c.get('limitations') for c in claims if c.get('limitations')))
    parts.append('<p>结论只适用于本次输入、选定变量和处理规则。统计关联不自动构成因果证据，未执行的方法不能解释成“没有发现问题”。</p>')
    if plan.get('scene_id')=='stock':
        parts.append('<p class="notice">本报告为历史数据统计分析，不构成投资建议或交易依据，不代表未来收益。</p>')
    if result.get('warnings'):
        parts.append('<details><summary>运行告警与未完成范围（'+str(len(result['warnings']))+'项）</summary><ul>'+''.join('<li>'+_h(w)+'</li>' for w in result['warnings'])+'</ul></details>')
    if limitations:
        parts.append('<details><summary>完整方法限制</summary><ul>'+''.join('<li>'+_h(t)+'</li>' for t in limitations)+'</ul></details>')
    parts.append('</section><details class="section"><summary>展开完整指标与计算依据（'+str(len(metrics))+'项）</summary><div class="table-wrap"><table><thead><tr><th>指标</th><th>变量</th><th>数值</th><th>单位</th><th>计算标识</th></tr></thead><tbody>')
    for row in metrics:
        key=row.get('metric_id','')
        parts.append('<tr id="'+_metric_anchor(key)+'"><td>'+_h(row.get('name'))+'</td><td>'+_h(row.get('column'))+'</td><td>'+_h(_value(row))+'</td><td>'+_h(row.get('unit'))+'</td><td class="code">'+_h(key)+'</td></tr>')
    parts.append('</tbody></table></div></details>')
    technical={'运行编号':result.get('run_id'),'分析计划':plan,'数据质量':data.get('quality'),
               '处理记录':data.get('clean'),'统计检验':data.get('tests'), '异常候选':data.get('anomalies'),
               '变化点':data.get('change_points'),'Agent执行记录':data.get('agent'),
               '报告局部复核':narrative['claim_reviews'],'因素复核':narrative['factor_review'],
               '规则版本':narrative['rules'],'原始结论':result.get('conclusions')}
    parts.append('<details class="section"><summary>展开数据处理、分析计划与运行记录</summary><pre>'+_h(json.dumps(technical,ensure_ascii=False,indent=2))+'</pre></details>')
    parts.append('<footer class="footer">运行编号 '+_h(result.get('run_id'))+' · 图表、文字和指标来自同一次运行。完整计算记录保存在 result.json 中。</footer></main>')
    if has_chart:
        from plotly.offline import get_plotlyjs
        # 图表脚本在body中，绘图库必须在前面初始化；无需网络加载。
        parts.insert(4,'<script>'+get_plotlyjs().replace('</script','<\\/script')+'</script>')
    review_json=json.dumps({'factor_review':narrative['factor_review'],'claim_reviews':narrative['claim_reviews'],
        'rules':narrative['rules']},ensure_ascii=False).replace('<','\\u003c')
    parts.append('<script type="application/json" id="report-review">'+review_json+'</script>')
    parts.append("""<script>
function fitCharts(){document.querySelectorAll('.plotly-graph-div').forEach(function(el){if(window.Plotly&&el.data){Plotly.relayout(el,{width:Math.max(250,el.closest('.chart').clientWidth-4),height:450})}})}
window.addEventListener('load',fitCharts);window.addEventListener('resize',fitCharts);
window.addEventListener('beforeprint',fitCharts);window.addEventListener('afterprint',fitCharts);
document.addEventListener('click',function(e){const link=e.target.closest('a[href^="#metric-"],a[href^="#source-"]');if(link){const row=document.querySelector(link.getAttribute('href'));if(row){row.closest('details').open=true;requestAnimationFrame(function(){row.scrollIntoView({block:'center'})})}}});
</script></body></html>""")
    path=outdir/filename
    path.write_text(''.join(parts),encoding='utf8')
    return Artifact(artifact_id='art_report_html',kind='report_html',path=str(path),
                    title='图文分析报告（可离线阅读）',fields=plan.get('target_columns') or ['all'])


def ensure_readable_report(result,outdir):
    """复用当前版，或补独立阅读版，保留历史HTML及其原始哈希。"""
    outdir=Path(outdir)
    path=outdir/'report.html'
    if not report_is_current(path):
        path=outdir/'report_reading.html'
        if not report_is_current(path):
            return render_html_report(result,outdir,filename='report_reading.html')
    return Artifact(artifact_id='art_report_html',kind='report_html',path=str(path),
                    title='图文分析报告（可离线阅读）',fields=(result.get('data') or {}).get('plan',{}).get('target_columns') or ['all'])
