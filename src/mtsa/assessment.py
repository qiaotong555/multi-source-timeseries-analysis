"""模型解释的结构和引用校验；数值仍以计算表为准，不执行模型代码。"""
import re
from pydantic import BaseModel, ConfigDict, Field, StrictStr


class Finding(BaseModel):
    model_config = ConfigDict(extra='forbid')
    interpretation: StrictStr = Field(min_length=1,max_length=800)
    metric_ids: list[StrictStr] = Field(min_length=1,max_length=8)


class Assessment(BaseModel):
    model_config = ConfigDict(extra='forbid')
    findings: list[Finding] = Field(max_length=5)
    limitations: list[StrictStr] = Field(min_length=1,max_length=5)
    next_data: list[StrictStr] = Field(max_length=5)


def evidence_rows(results):
    computed=results.get('compute_metrics')
    if computed is None or computed.outcome!='ok':
        return []
    return [r for table in computed.data.values() if hasattr(table,'rows') for r in table.rows]


def validate_assessment(payload, results):
    value=Assessment.model_validate(payload)
    available={r.metric_id for r in evidence_rows(results) if r.value is not None}
    texts=list(value.limitations)+list(value.next_data)
    for finding in value.findings:
        if not set(finding.metric_ids)<=available:
            raise ValueError('模型解释引用了不存在或不可用的计算指标')
        texts.append(finding.interpretation)
    for text in texts:
        if len(text)>800 or '\n' in text or re.search(r'[0-9０-９<>\[\]]',text):
            raise ValueError('解释只能使用简短纯文字；数值请通过metric_ids引用计算表')
        # 明确否定因果证明是正常限制说明，不能当作确定因果的断言拒绝。
        claims=re.sub(r'(?:不能|无法|不足以|尚未|未能)(?:证明|证实)因果','',text)
        if any(w in claims for w in ('导致','造成','证实因果','证明因果','确定原因')):
            raise ValueError('模型解释不得把统计关联写为确定因果')
    return value.model_dump()
