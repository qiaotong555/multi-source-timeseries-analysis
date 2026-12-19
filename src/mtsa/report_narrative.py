"""由已存数据组织段落与来源；局部规则复核不等同于全面语义或因果验证。"""
import math
from .factors import FACTOR_SUPPORT_RULE
from .verify import resolve_ref

REPORT_RULES = [
    {'id':'REPORT-EVID-001','version':1,'enabled':True,'severity':'error',
     'condition':'数值结论引用的指标或数据位置须存在且非空'},
    {'id':'REPORT-CORR-001','version':1,'enabled':True,'severity':'error',
     'condition':'单一正/负相关文字不得与全部相关系数的符号相反'},
    {'id':'REPORT-BASE-001','version':1,'enabled':True,'severity':'review',
     'condition':'因素报告须同时具有可比较的留出R²，且完整模型优于时间背景基线；否则不支持稳定解释'},
    FACTOR_SUPPORT_RULE,
]


def build_narrative(result):
    data=result.get('data') or {}
    plan=data.get('plan') or {}
    params=plan.get('parameters') or {}
    info=(result.get('datasets') or [{}])[0]
    rows={}
    for table in ('metrics','scenario_metrics'):
        for i,row in enumerate(data.get(table) or []):
            rows[row['metric_id']]=(row,f'data.{table}[{i}].value')
    sources=[]
    by_location={}

    def resolve(location):
        if location in rows:
            row,path=rows[location]
            return row.get('value') is not None,row.get('value'),path,row.get('name',location)
        ok,value=resolve_ref(result if location.startswith('datasets') else data,location)
        return ok and value is not None,value,location,location

    def source(location):
        if location not in by_location:
            ok,value,path,label=resolve(location)
            index=len(sources)+1
            by_location[location]=index
            sources.append({'id':index,'key':location,'location':path,'label':label,'value':value,'resolved':ok})
        return by_location[location]

    def paragraph(text,*locations):
        return {'text':text,'sources':list(dict.fromkeys(source(p) for p in locations))}

    def number(key):
        v=rows.get(key,({},''))[0].get('value')
        return v if isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) else None

    paragraphs=[]
    note=info.get('dataset_note')
    text=('本次输入的数据说明为：“'+str(note)+'”。' if note else
          '本次输入未提供数据来源说明，因此不能确认其为公开观测、业务实测或教学合成数据。')
    refs=['datasets[0].dataset_note'] if note else []
    raw=info.get('row_count')
    clean=data.get('clean',{}).get('rows')
    if raw is not None:
        text+=f'原始文件共有{raw}条记录'
        refs.append('datasets[0].row_count')
        if clean is not None:
            text+=f'，清洗后保留{clean}条记录'
            refs.append('data.clean.rows')
        text+='。'
    columns=plan.get('target_columns') or []
    if columns:
        text+='本次围绕'+ '、'.join(columns)+'展开分析；其他字段的质量检查仍保留，但不据此扩大分析问题。'
        refs.append('data.plan.target_columns')
    paragraphs.append(paragraph(text,*refs))
    axis=data.get('profile',{}).get('time_axis') or {}
    text=(f'数据覆盖{axis["start"]}至{axis["end"]}。' if axis.get('start') and axis.get('end') else
          '当前结果未记录可确认的时间范围，无法据此判断结论覆盖的具体时段。')
    refs=['data.profile.time_axis.start','data.profile.time_axis.end'] if axis.get('start') and axis.get('end') else []
    interval=axis.get('median_interval_seconds')
    if interval is not None and interval>0:
        amount,unit=(interval/86400,'天') if interval>=86400 else (interval/3600,'小时') if interval>=3600 else (interval/60,'分钟') if interval>=60 else (interval,'秒')
        text+=f'相邻记录的中位间隔约为{amount:g}{unit}，这是数据中观察到的间隔，不自动代表每个时间点都连续完整。'
        refs.append('data.profile.time_axis.median_interval_seconds')
    if plan.get('scene_id')=='stock':
        text+='股票资料还需按交易日口径理解，休市间隔不能直接等同于采样故障；收益采用本次输入价格口径。'
    else:
        text+='变量单位应以原始数据说明为准，不能仅凭字段名称补写单位或推断物理原因。'
    paragraphs.append(paragraph(text,*refs))
    quality=data.get('quality') or {}
    duplicates=quality.get('duplicate_timestamps')
    disorder=quality.get('out_of_order')
    descriptions=[];refs=[]
    if duplicates is not None:
        descriptions.append(f'{duplicates}条重复时间记录');refs.append('data.quality.duplicate_timestamps')
    if disorder is not None:
        descriptions.append(f'{disorder}处时间逆序');refs.append('data.quality.out_of_order')
    text=('质量检查在原始数据中记录到'+ '、'.join(descriptions)+'。') if descriptions else '当前结果没有完整的数据质量计数，不能把未记录解释为没有问题。'
    ratios=quality.get('missing_ratio') or {}
    selected=[(c,ratios[c]) for c in columns if c in ratios and ratios[c] is not None]
    if selected:
        c,ratio=max(selected,key=lambda x:x[1])
        text+=(f'已记录缺失率的目标字段均为{ratio:.2%}。' if ratio==0 else
               f'已记录缺失率的目标字段中，{c}最高，为{ratio:.2%}。')
        refs.append('data.quality.missing_ratio')
    issues=quality.get('issues') or []
    relevant=[(i,item) for i,item in enumerate(issues) if item.get('severity') in ('warn','error')
              and (not item.get('column') or item.get('column') in columns)]
    labels={'POSSIBLE_UNIT_CHANGE':'疑似单位或量纲变化','OUTLIER_CANDIDATE':'异常值候选',
            'SAMPLING_GAP':'采样间隔缺口','OUT_OF_ORDER':'时间逆序','DUPLICATE_TIMESTAMPS':'重复时间'}
    seen=set()
    for i,item in relevant:
        key=(item.get('column'),item.get('code'))
        if key in seen:
            continue
        seen.add(key)
        if len(seen)>3:
            break
        text+=f'此外，{item.get("column") or "时间轴"}存在{labels.get(item.get("code"),"质量待核查")}提示，这仍是待核查问题。'
        refs.append(f'data.quality.issues[{i}]')
    operations=data.get('clean',{}).get('operations') or []
    if operations:
        names={'aggregate_duplicate_timestamps':'合并重复记录','set_time_index':'设置时间索引',
               'interpolate':'缺失插补','resample':'重采样','pivot_groups':'按实体展开',
               'standardize':'标准化','detrend':'去趋势','drop_single_value_group':'移除单值分组标记'}
        text+='处理记录包括'+ '、'.join(dict.fromkeys(names.get(o.get('op'),o.get('op','已记录处理')) for o in operations))+'。'
        refs.append('data.clean.operations')
    text+='这些步骤说明分析使用的数据口径；插补值不是新增观测，清洗完成也不意味着所有领域问题均已排除。'
    paragraphs.append(paragraph(text,*refs))

    stock_paragraphs=[]
    ret,annual,drawdown=(number(k) for k in ('stk.ret.cumulative','stk.ret.annualized','stk.risk.max_drawdown'))
    if plan.get('scene_id')=='stock' and ret is not None and drawdown is not None:
        text=f'从整个样本区间看，累计收益为{ret:.2%}'
        refs=['stk.ret.cumulative','stk.risk.max_drawdown']
        if annual is not None:
            text+=f'，年化收益为{annual:.2%}'
            refs.append('stk.ret.annualized')
        text+=f'；但区间内最大回撤为{drawdown:.2%}。累计收益对比区间起点与终点，最大回撤则衡量从此前高点到随后低点的下降，两者回答的是不同问题。'
        if ret>0 and drawdown<0:
            text+='因此，期末收益为正与持有过程中出现较大下跌可以同时存在，不能只凭期末收益评价整个过程的风险。'
        else:
            text+='判断历史表现时应同时考虑期末变化和过程中的下行幅度，不能用其中一个数值替代另一个。'
        stock_paragraphs.append(paragraph(text,*refs))
        adj=number('stk.adj.max_rel_diff')
        consistent=number('stk.adj.consistent')
        text='上述收益和回撤采用本次输入价格序列，复权检查与自动复权是两件不同的事情。'
        refs=['data.plan.parameters']
        if adj is not None and consistent is not None:
            text+=f'校验记录中的复权价最大相对偏差为{adj:.2%}，'+('未通过本次一致性检查。' if not consistent else '通过本次数值一致性检查。')
            refs += ['stk.adj.max_rel_diff','stk.adj.consistent']
        text+='这一检查不保证除权除息事件本身正确；资料来自教学样例时，也不能把这些变化解释成真实市场新闻或投资机会。'
        stock_paragraphs.append(paragraph(text,*refs))
    correlation_paragraphs=[]
    pairs={}
    for key,(row,path) in rows.items():
        if '相关系数' in row.get('name','') and number(key) is not None:
            pairs.setdefault(row.get('column',''),[]).append((key,row))
    if 'corr' in plan.get('analyses',[]):
        for pair,items in pairs.items():
            text=f'围绕{pair}是否共同变化，'
            text+='，'.join(f'{row.get("name")}为{number(key):.3f}' for key,row in items)+'。'
            text+='Pearson刻画线性共同变化，Spearman刻画排序关系；应按实际执行的方法理解，未执行的方法不提供结论。'
            vals=[number(key) for key,row in items]
            if all(v>0 for v in vals):
                text+='本次已计算系数的方向均为正，支持样本内存在同向变化的描述。'
            elif all(v<0 for v in vals):
                text+='本次已计算系数的方向均为负，支持样本内存在反向变化的描述。'
            else:
                text+='不同系数方向未必一致或存在零值，不宜直接概括成稳定的单一方向关系。'
            text+='这些数值没有排除共同趋势、季节性和遗漏变量，也不能单独证明因果或统计显著性。'
            correlation_paragraphs.append(paragraph(text,*(key for key,row in items)))

    factor_paragraphs=[]
    target=params.get('factor_target')
    review={'support':'not_applicable','beats_baseline':None,'rule_id':FACTOR_SUPPORT_RULE['id'],
            'rule_version':FACTOR_SUPPORT_RULE['version'],
            'rule_ids':[FACTOR_SUPPORT_RULE['id'],'REPORT-BASE-001'],'candidates':[]}
    if 'factors' in plan.get('analyses',[]) or target:
        full_key=f'ts.factor.holdout_r2:{target}'
        base_key=f'ts.factor.baseline_r2:{target}'
        full,base=number(full_key),number(base_key)
        beats=None if full is None or base is None else full>base
        review.update(support='abstain',beats_baseline=beats,baseline_type='time_background')
        nkey,tkey=f'ts.factor.n:{target}',f'ts.factor.train_n:{target}'
        n,train=number(nkey),number(tkey)
        candidates=params.get('factor_candidates') or []
        text=f'为回答问题，分析以{target}为目标，将'+ '、'.join(candidates)+'作为候选解释变量，并控制既定时间背景。'
        refs=['data.plan.parameters']
        if n is not None and train is not None:
            text+=f'共同有效观测为{n:g}条，其中前{train:g}条用于拟合，后{n-train:g}条用于留出检验。'
            refs += [nkey,tkey]
        annual_key=f'ts.factor.annual_control:{target}'
        if number(annual_key)==1:
            text+='本次还加入了固定年周期背景，以减少共同季节变化被误当成候选因素作用的风险。'
            refs.append(annual_key)
        elif plan.get('scene_id')=='weather' and number(annual_key)==0:
            text+='本次未加入年周期背景，涉及跨季节的解释尤其需要谨慎。'
            refs.append(annual_key)
        text+='这种比较检验的是已有观测中的同期关联是否能在后段保持，不是因果实验，也不是事前收益预测。'
        factor_paragraphs.append(paragraph(text,*refs))
        if full is None or base is None:
            factor_paragraphs.append(paragraph('当前缺少完整模型与时间背景基线的可比较结果，因此无法判定候选因素是否提高了解释能力；不能把缺少基线当作已通过验证。','data.plan'))
        else:
            text=f'仅使用时间背景的基线在留出段得到R²={base:.3f}，加入候选变量后的完整模型为R²={full:.3f}。'
            text+=('完整模型优于该基线。' if beats else '完整模型没有优于该基线。')
            text+=('同时，完整模型的留出R²不为正，当前无法判定这些候选能稳定解释目标变化。' if full<=0 else
                   '这说明在本次留出数据上，加入候选后的统计拟合表现更好，但不能据此认定某个候选是现象的原因。' if beats else
                   '增加变量并未带来整体增益，当前无法判定这组候选能提供优于既有时间背景的解释。')
            factor_paragraphs.append(paragraph(text,base_key,full_key))
        for candidate in candidates:
            keys=[f'ts.factor.{k}:{target}~{candidate}' for k in ('beta','hac_p','delta_r2')]
            beta,p,delta=map(number,keys)
            support=(FACTOR_SUPPORT_RULE['enabled'] and all(v is not None for v in (full,beta,p,delta)) and beats is True
                     and full>FACTOR_SUPPORT_RULE['min_holdout_r2'] and delta>FACTOR_SUPPORT_RULE['min_delta_r2'] and p<FACTOR_SUPPORT_RULE['max_p_value'])
            review['candidates'].append({'column':candidate,'support':'supported' if support else 'abstain'})
            if any(v is None for v in (beta,p,delta)):
                factor_paragraphs.append(paragraph(f'关于{candidate}，当前缺少独立估计或有效检验，无法判定它是否提供了额外关联，不能把未得到结果写成“没有影响”。','data.plan.parameters'))
                continue
            direction='正向' if beta>0 else '负向' if beta<0 else '零'
            text=f'具体到{candidate}，控制其他候选与时间背景后，拟合段呈{direction}关联，标准化系数为{beta:.3f}，探索性HAC p值为{p:.3g}。移除该变量后，留出R²的下降量为{delta:.3f}。'
            text+=('拟合段与留出比较共同提供了探索性支持，因此可把它列为待核查的候选解释；这种支持不确定因果方向。' if support else
                   '这些证据未同时达到本次探索性支持条件，当前无法判定它是稳定的主要解释；拟合段显著或系数不为零，均不能单独替代留出验证。')
            factor_paragraphs.append(paragraph(text,*keys))
        if any(c['support']=='supported' for c in review['candidates']):
            review['support']='supported'
        factor_paragraphs.append(paragraph('因素判断采用未做多重比较校正的探索性检验，仍可能受到遗漏变量、测量误差和跨时段变化影响。要进一步解释物理或经济原因，需要独立时段、外部背景或适当的因果研究设计；本次报告不会用常识填补未观测的原因。','data.plan.parameters'))

    claim_reviews=[]
    evmap={e['evidence_id']:e for e in result.get('evidence') or []}
    for i,claim in enumerate(result.get('conclusions') or []):
        evs=[evmap[e] for e in claim.get('evidence_ids',[]) if e in evmap]
        locations=[m for e in evs for m in e.get('metric_ids',[])]+[r for e in evs for r in e.get('data_refs',[])]
        bad=[p for p in locations if not resolve(p)[0]]
        status='supported';reason='引用可定位；不代表已验证全部文字推理'
        analytical=claim.get('category') in ('趋势','波动','相关性','滞后关系','周期','因素分析','收益','回撤','异常检测','变化点','预测')
        if bad or (not locations and (analytical or any(c.isdigit() for c in claim.get('text','')))):
            status,reason='abstain','缺少可定位且非空的计算依据'
        values=[number(k) for k in locations if k in rows and '相关系数' in rows[k][0].get('name','')]
        values=[v for v in values if v is not None]
        text=claim.get('text','')
        if claim.get('category')=='相关性' and values:
            if ('正相关' in text and '负相关' not in text and all(v<0 for v in values)) or ('负相关' in text and '正相关' not in text and all(v>0 for v in values)):
                status,reason='abstain','文字相关方向与所引用计算结果相反'
        claim_reviews.append({'index':i,'support':status,'reason':reason,
            'rule_ids':['REPORT-EVID-001','REPORT-CORR-001'],
            'sources':[source(p) for p in locations], 'missing_sources':bad})
    model_paragraphs=[]
    for finding in ((data.get('agent') or {}).get('assessment') or {}).get('findings',[]):
        keys=finding.get('metric_ids') or []
        text=finding.get('interpretation','')
        if not keys or any(not resolve(k)[0] for k in keys):
            text='模型意见缺少可定位的计算依据，当前无法判定其是否受到数据支持，暂不作为本次结论。'
        model_paragraphs.append(paragraph(text,*keys))
    forecast_paragraphs=[]
    forecast=data.get('forecast') or {}
    for i,col in enumerate(forecast.get('columns') or []):
        if not isinstance(col,dict) or col.get('status')!='ok':
            continue
        selected,base=col.get('selected_mase'),col.get('baseline_mase')
        if selected is None or base is None:
            text=f'{col.get("column")}的预测比较缺少有效误差记录，无法判定所选方法是否优于季节朴素基线。'
        else:
            text=f'{col.get("column")}所选方法为{col.get("selected")}，记录的MASE为{selected:.3f}，季节朴素基线为{base:.3f}。'
            text+=('按本次已保存的选择规则，所选方法优于基线。' if col.get('beats_baseline') is True else
                   '按本次已保存的选择规则，尚未达到优于基线的条件。')
            text+='MASE越低表示该验证口径下的误差越小，但不能把这一比较当成未来准确率保证。'
        forecast_paragraphs.append(paragraph(text,f'data.forecast.columns[{i}]'))
    return {'data_paragraphs':paragraphs,'factor_paragraphs':factor_paragraphs,'model_paragraphs':model_paragraphs,
            'forecast_paragraphs':forecast_paragraphs,
            'stock_paragraphs':stock_paragraphs,'correlation_paragraphs':correlation_paragraphs,
            'factor_review':review,'claim_reviews':claim_reviews,'sources':sources,'rules':REPORT_RULES}
