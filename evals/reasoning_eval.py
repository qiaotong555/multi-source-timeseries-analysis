"""离线因素分析评估与可查看报告；全部显式使用rule，不访问模型接口。"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from mtsa.engine import run_analysis
from mtsa.models import AnalysisRequest

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts'/'reasoning_examples_20261204'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(38)
    t=np.arange(720)
    x=rng.normal(size=len(t))
    cycle=np.sin(2*np.pi*t/24)
    frame=pd.DataFrame({'timestamp':pd.date_range('2024-01-01',periods=len(t),freq='h'),
        'temperature':18+3*x+8*cycle+rng.normal(0,.3,len(t)),
        'humidity':60+x,'pressure':1013+cycle+rng.normal(0,.2,len(t))})
    designed=OUT/'designed_weather.csv'
    frame.to_csv(designed,index=False)
    stock=pd.read_csv(ROOT/'fixtures/stock_v1.csv')
    if 'symbol' in stock:
        stock=stock.loc[stock.symbol==stock.symbol.iloc[0]]
    stock_path=OUT/'stock_single.csv'
    stock.to_csv(stock_path,index=False)
    short=OUT/'short.csv'
    frame.head(20).to_csv(short,index=False)
    cases=[
        ('weather_designed',designed,'weather','温度受哪些因素影响',True,
         '设计合成数据，用于检查候选因素与共同周期的区分；不代表真实天气因果关系'),
        ('weather_real',ROOT/'fixtures/real_weather/r01_berlin_hourly_2024/data.csv','weather','温度受哪些因素影响',True,
         '仓库已有R01公开历史样例，来源Open-Meteo Archive，柏林2024小时资料；不是本次联网采集，不等同地面站逐条实测'),
        ('stock_factors',stock_path,'stock','分析收益和回撤，为什么会变化，不进行回测',True,
         '仓库stock_v1固定教学合成样例；仅检验同期收益关联，不解释真实市场事件'),
        ('short_refusal',short,'weather','温度受哪些因素影响',False,'短样本拒绝测试'),
    ]
    rows=[]
    for name,path,scene,question,expected,note in cases:
        result=run_analysis(AnalysisRequest(request_id=name,input_path=str(path),scene_id=scene,
            question=question,mode='pipeline',planner='rule',dataset_note=note,
            output_dir=str(OUT/name)),verbose=False)
        metrics={r['metric_id']:r['value'] for r in result.data.get('metrics',[])}
        ok=(result.status=='succeeded')==expected
        if name=='weather_designed':
            ok=ok and metrics.get('ts.factor.delta_r2:temperature~humidity',0)>.1
            ok=ok and abs(metrics.get('ts.factor.delta_r2:temperature~pressure',1))<.03
        if name=='stock_factors':
            ok=ok and not any(r['metric_id'].startswith('stk.bt.') for r in result.data.get('scenario_metrics',[]))
        if expected:
            report=OUT/name/'report.md'
            text=report.read_text(encoding='utf8') if report.exists() else ''
            ok=ok and '留出R²' in text and '因果' in text and any('factors' in a.artifact_id for a in result.artifacts)
        row={'case':name,'passed':bool(ok),'status':result.status,'source_note':note,
             'error':result.error.model_dump() if result.error else None,
             'factor_metrics':{k:v for k,v in metrics.items() if k.startswith('ts.factor.')},
             'report':str(OUT/name/'report.md') if expected else None}
        rows.append(row)
        print(f'{name}: {result.status}, check={ok}',flush=True)
    summary={'cases':len(rows),'passed':sum(r['passed'] for r in rows),'paid_model_calls':0,'results':rows}
    (OUT/'evaluation.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    return 0 if all(r['passed'] for r in rows) else 1


if __name__=='__main__':
    raise SystemExit(main())
