"""基于开源 statsmodels 的探索性因素检验；输出关联证据，不认定因果。"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from .models import MetricRow, MetricTable

FACTOR_SUPPORT_RULE = {
    'id':'FACTOR-ASSOC-001','version':1,'enabled':True,'severity':'review',
    'condition':'holdout_r2>0 and delta_r2>0.01 and exploratory_p<0.05',
    'min_holdout_r2':0.0,'min_delta_r2':0.01,'max_p_value':0.05,
    'scope':'探索性同期关联，未做多重比较校正，不判定因果',
}

class FactorAnalysisError(ValueError):
    """数据或估计条件不足，属于分析边界而非程序内部故障。"""


def analyze_factors(clean, plan):
    target = plan.parameters.get('factor_target')
    candidates = list(dict.fromkeys(plan.parameters.get('factor_candidates', [])))
    if not target or not candidates:
        raise FactorAnalysisError('因素分析需要明确目标与候选因素，当前信息不足')
    if target in candidates or len(candidates)>5:
        raise FactorAnalysisError('候选因素不能包含目标，且最多五个')
    columns = [target] + candidates
    missing = [c for c in columns if c not in clean.frame]
    if missing:
        raise FactorAnalysisError('因素分析缺少字段：'+'、'.join(missing))
    frame = clean.frame[columns].apply(pd.to_numeric, errors='coerce').copy()
    if plan.scene_id == 'stock':
        # 同期收益关联，不将价格水平的共趋势当作收益因素；不做买卖预测。
        frame[target] = frame[target].pct_change(fill_method=None)
        for c in candidates:
            frame[c] = (np.log1p(frame[c].clip(lower=0)).diff() if c == plan.parameters.get('volume_column')
                        else frame[c].pct_change(fill_method=None))
    frame = frame.replace([np.inf, -np.inf], np.nan)
    per_column = getattr(clean, 'imputed_columns', {}) or {}
    imputed = set().union(*(set(per_column.get(c, [])) for c in columns)) if per_column else set(clean.imputed_index or [])
    excluded = pd.Series([str(i) in imputed for i in frame.index],index=frame.index)
    if plan.scene_id == 'stock':
        excluded = excluded | excluded.shift(1,fill_value=False)
    frame = frame.loc[~excluded].dropna()
    n = len(frame)
    if n < max(80, 15*(len(candidates)+4)):
        raise FactorAnalysisError(f'共同有效观测仅{n}条，因素分析样本不足；需至少{max(80,15*(len(candidates)+4))}条')
    split = int(n*.8)
    y = frame[target].to_numpy(float)
    sy = y[:split].std()
    if sy <= 1e-12:
        raise FactorAnalysisError('目标变量在拟合段没有有效波动，无法进行因素分析')
    y = (y-y[:split].mean())/sy
    control = pd.DataFrame({'const':np.ones(n),'time':np.arange(n)/max(n-1,1)},index=frame.index)
    annual_control = False
    if isinstance(frame.index,pd.DatetimeIndex):
        hour = frame.index.hour+frame.index.minute/60
        for name,v in [('daily_sin',np.sin(2*np.pi*hour/24)),('daily_cos',np.cos(2*np.pi*hour/24))]:
            if np.std(v[:split]) > 1e-10:
                control[name] = v
        if plan.scene_id=='weather' and (frame.index[split-1]-frame.index[0]).total_seconds()>=180*86400:
            days=(frame.index-frame.index[0]).total_seconds()/86400
            control['annual_sin']=np.sin(2*np.pi*days/365.25)
            control['annual_cos']=np.cos(2*np.pi*days/365.25)
            annual_control = True
    design = control.copy()
    rows = []

    def add(key,name,col,value,formula):
        rows.append(MetricRow(metric_id=f'ts.factor.{key}:{col}',name=name,column=col,
            value=float(value) if np.isfinite(value) else None,method='statsmodels_ols_hac_time_holdout',formula=formula))

    retained = []
    feature_names = {}
    for number,c in enumerate(candidates):
        x = frame[c].to_numpy(float)
        scale = x[:split].std()
        if scale <= 1e-12:
            add('supported','候选排除：拟合段常量',target+'~'+c,0,'train_std>0')
            continue
        feature = f'factor_{number}'
        proposed = design.assign(**{feature:(x-x[:split].mean())/scale})
        if np.linalg.matrix_rank(proposed.iloc[:split].to_numpy()) < proposed.shape[1]:
            add('supported','候选排除：与已有变量共线',target+'~'+c,0,'rank(X)=number_of_columns')
            continue
        design = proposed
        retained.append(c)
        feature_names[c] = feature
    if not retained:
        raise FactorAnalysisError('候选因素均为常量或共线，无法独立检验；请补充有效字段')
    full = sm.OLS(y[:split],design.iloc[:split]).fit(cov_type='HAC',cov_kwds={'maxlags':min(24,split//10)})
    truth = y[split:]
    denominator = float(np.sum((truth-truth.mean())**2))
    if denominator <= 1e-12:
        raise FactorAnalysisError('留出段目标没有波动，无法验证解释能力')

    def r2(model, x):
        return 1-float(np.sum((truth-np.asarray(model.predict(x)))**2))/denominator

    full_r2 = r2(full,design.iloc[split:])
    base = sm.OLS(y[:split],control.iloc[:split]).fit()
    add('n','共同有效样本数',target,n,'complete_observed_rows')
    add('train_n','拟合段样本数',target,split,'floor(n*0.8)')
    add('annual_control','是否加入年周期背景',target,int(annual_control),'weather_and_train_span>=180days')
    add('holdout_r2','完整模型留出R²',target,full_r2,'1-SSE_holdout/SST_holdout')
    add('baseline_r2','时间背景模型留出R²',target,r2(base,control.iloc[split:]),','.join(control.columns))
    for c in retained:
        pair = target+'~'+c
        feature = feature_names[c]
        reduced_x = design.drop(columns=feature)
        reduced = sm.OLS(y[:split],reduced_x.iloc[:split]).fit()
        add('beta','控制其他因素后的标准化系数',pair,full.params[feature],'OLS_beta_on_train_standardized_variables')
        add('hac_p','HAC探索性p值',pair,full.pvalues[feature],'HAC(maxlags<=24);not_multiple_testing_adjusted')
        add('delta_r2','移除该因素后的留出R²下降',pair,full_r2-r2(reduced,reduced_x.iloc[split:]),'full_R2-reduced_R2_same_holdout')
    return MetricTable(rows=rows,generated_by='mtsa.factors.analyze_factors',code_ref='src/mtsa/factors.py::analyze_factors')


def factor_conclusions(ctx):
    from .models import Conclusion, Evidence
    rows = [r for r in ctx.metrics.rows if r.metric_id.startswith('ts.factor.')]
    if not rows:
        return [],[]
    lookup = {r.metric_id:r for r in rows}
    target = ctx.plan.parameters['factor_target']
    conclusions,evidences = [],[]
    limit = ('探索性同期关联，不是因果结论；控制线性时间与可识别的日内周期，前80%拟合、后20%检验。'
             '天气拟合段覆盖半年时补充固定年周期背景；不足时不作全年控制。'
             'HAC用于减轻残差相关对标准误的影响，p值未做多重比较校正。未观测因素、测量误差和结构变化仍可能影响结果。'
             + ('股票分析解释的是同期收益关联，不能证明回撤的经济原因，也不能用于事前交易。' if ctx.plan.scene_id=='stock' else ''))

    def add(text, refs):
        eid = f'ev_factor_{len(evidences)+1}'
        evidences.append(Evidence(evidence_id=eid,claim=text,metric_ids=refs,
            artifact_ids=['art_clean_csv','art_fig_'+('stk' if ctx.plan.scene_id=='stock' else 'wx')+'_factors'],
            code_ref='src/mtsa/factors.py::analyze_factors',caveat=limit))
        conclusions.append(Conclusion(conclusion_id=f'con_factor_{len(conclusions)+1}',category='因素分析',
            text=text,evidence_ids=[eid],limitations=limit))

    n = lookup[f'ts.factor.n:{target}']
    full = lookup[f'ts.factor.holdout_r2:{target}']
    base = lookup[f'ts.factor.baseline_r2:{target}']
    annual = lookup[f'ts.factor.annual_control:{target}']
    add(f'针对{target}的变化，检验候选因素：'+ '、'.join(ctx.plan.parameters['factor_candidates'])+
        f'。共同有效样本{int(n.value)}条；完整模型留出R²={full.value:.3f}，仅时间背景模型为{base.value:.3f}。'
        +('本次额外控制固定年周期背景。' if annual.value else '本次未加入年周期背景。')
        +('完整模型在留出段没有优于均值基准，不能据此解释该现象。' if full.value<=0 else '该比较衡量留出数据上的统计解释能力。'),
        [n.metric_id,full.metric_id,base.metric_id,annual.metric_id])
    for r in rows:
        if '.supported:' in r.metric_id:
            add(f'{r.column}：{r.name}，本次不能独立评估该候选。',[r.metric_id])
            continue
        if '.delta_r2:' not in r.metric_id:
            continue
        beta=lookup[r.metric_id.replace('.delta_r2:','.beta:')]
        p=lookup[r.metric_id.replace('.delta_r2:','.hac_p:')]
        if any(v is None for v in (beta.value,p.value,r.value)):
            add(f'{r.column}：估计出现非有限结果，本次证据不足。',[r.metric_id,beta.metric_id,p.metric_id])
            continue
        supported=(FACTOR_SUPPORT_RULE['enabled'] and full.value>FACTOR_SUPPORT_RULE['min_holdout_r2']
                   and r.value>FACTOR_SUPPORT_RULE['min_delta_r2']
                   and p.value<FACTOR_SUPPORT_RULE['max_p_value'])
        direction='正向' if beta.value>0 else '负向' if beta.value<0 else '零'
        add(f'{r.column}：控制时间背景及其他候选后，拟合段呈{direction}关联，标准化系数{beta.value:.3f}，HAC p={p.value:.3g}；'
            f'移除此因素，留出R²变化量为{r.value:.3f}。'
            +('对其增量关联有探索性支持，可作为候选解释，但尚未验证因果。' if supported else
              '当前证据不足以把它作为主要解释；它可能只反映共同周期，或在留出段不稳定。'),
            [r.metric_id,beta.metric_id,p.metric_id,full.metric_id])
    return conclusions,evidences
