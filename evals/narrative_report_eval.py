"""保存案例的段落报告评估：原始结果与计算指标保持不变。"""
import hashlib
import json
from pathlib import Path
from mtsa.html_report import ensure_readable_report
from mtsa.report_narrative import build_narrative

ROOT=Path(__file__).resolve().parents[1]


def main():
    cases=[]
    for name in ('weather_designed','weather_real','stock_factors'):
        folder=ROOT/'artifacts/reasoning_examples_20261204'/name
        source=folder/'result.json'
        before=hashlib.sha256(source.read_bytes()).hexdigest()
        result=json.loads(source.read_text(encoding='utf8'))
        narrative=build_narrative(result)
        artifact=ensure_readable_report(result,folder)
        text=Path(artifact.path).read_text(encoding='utf8')
        referenced={n for p in narrative['data_paragraphs']+narrative['factor_paragraphs'] for n in p['sources']}
        resolved=all(s['resolved'] for s in narrative['sources'] if s['id'] in referenced)
        expected='abstain' if name=='stock_factors' else 'supported'
        unchanged=before==hashlib.sha256(source.read_bytes()).hexdigest()
        passed=(unchanged and resolved
            and narrative['factor_review']['support']==expected and 'href="#source-' in text
            and '<div class="metric-strip">' not in text and '数据来源与分析口径' in text)
        row={'case':name,'passed':passed,'report':artifact.path,'source_sha256':before,'source_unchanged':unchanged,
             'factor_review':narrative['factor_review'],'sources_resolved':resolved,'paragraphs':len(narrative['data_paragraphs'])+len(narrative['factor_paragraphs']),
             'paid_model_calls':0}
        cases.append(row)
        print(name,passed,narrative['factor_review']['support'],flush=True)
    out=ROOT/'artifacts/narrative_report_validation_20261205'
    out.mkdir(exist_ok=True)
    (out/'batch.json').write_text(json.dumps({'cases':len(cases),'passed':sum(r['passed'] for r in cases),'results':cases},ensure_ascii=False,indent=2),encoding='utf8')
    return 0 if all(r['passed'] for r in cases) else 1


if __name__=='__main__':
    raise SystemExit(main())
