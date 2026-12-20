"""使用已有计算结果批量生成阅读版，不重跑模型或分析计算。"""
import json
from pathlib import Path
from mtsa.html_report import render_html_report
from mtsa.io_loaders import fill_artifact_sha1

ROOT=Path(__file__).resolve().parents[1]


def main():
    rows=[]
    for name in ('weather_designed','weather_real','stock_factors'):
        out=ROOT/'artifacts/reasoning_examples_20261204'/name
        source=out/'result.json'
        result=json.loads(source.read_text(encoding='utf8'))
        artifact=render_html_report(result,out)
        fill_artifact_sha1([artifact])
        result['artifacts']=[a for a in result['artifacts'] if a['artifact_id']!='art_report_html']+[artifact.model_dump(mode='json')]
        source.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
        text=Path(artifact.path).read_text(encoding='utf8')
        passed=all(t in text for t in ('Plotly.newPlot','这张图怎么看','查看计算依据','<details','打印 / 保存为 PDF'))
        rows.append({'case':name,'passed':passed,'report':artifact.path,'bytes':Path(artifact.path).stat().st_size,
                     'metric_count':len(result['data']['metrics'])+len(result['data']['scenario_metrics']),
                     'analysis_recomputed':False,'model_called':False})
        print(name,passed,flush=True)
    target=ROOT/'artifacts/html_report_validation_20261205'
    target.mkdir(exist_ok=True)
    (target/'batch.json').write_text(json.dumps({'passed':sum(r['passed'] for r in rows),'cases':len(rows),'results':rows},ensure_ascii=False,indent=2),encoding='utf8')
    return 0 if all(r['passed'] for r in rows) else 1


if __name__=='__main__':
    raise SystemExit(main())
