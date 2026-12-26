"""五场景「代码分析 Agent」离线演示：预设模型决策，真实执行生成代码并渲染报告。

说明：模型响应为脚本预设，不是真实大模型输出；本地代码生成、白名单校验、
子进程双次执行、证据校验、HTML 报告渲染全部走真实链路。
"""
import json
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mtsa.engine import run_analysis  # noqa: E402
from mtsa.models import AnalysisRequest  # noqa: E402


class ScriptedSceneModel:
    """按顺序回放预设的计划、代码和结束响应。"""

    model = "offline-scripted-code-agent-demo"

    def __init__(self, responses):
        self.responses = iter(responses)

    def chat_json(self, system, user):
        return next(self.responses)


WEATHER_CODE = '''def analyze(df):
    s = df[COL].dropna()
    tail = s.iloc[-600:]
    return {'metrics': {
                '均值': {'value': float(s.mean()), 'unit': '', 'method': '有效观测算术均值'},
                '标准差': {'value': float(s.std()), 'unit': '', 'method': '样本标准差（ddof=1）'},
                '最小值': {'value': float(s.min()), 'unit': '', 'method': '有效观测最小值'},
                '最大值': {'value': float(s.max()), 'unit': '', 'method': '有效观测最大值'},
                '有效点数': {'value': int(len(s)), 'unit': '个', 'method': '非缺失观测计数'}},
            'charts': [{'title': '站点温度序列（末尾片段）', 'kind': 'line',
                        'x': tail.index.astype(str).tolist(), 'y': tail.tolist(),
                        'x_label': '时间', 'y_label': '温度（原始单位）'}]}
'''

STOCK_CODE = '''def analyze(df):
    s = df['close'].dropna()
    r = s.pct_change().dropna()
    cum = (1 + r).cumprod()
    peak = cum.cummax()
    dd = (cum / peak - 1).min()
    pair = df[['close', 'benchmark']].dropna()
    corr = float(pair['close'].corr(pair['benchmark']))
    tail = s.iloc[-400:]
    return {'metrics': {
                '期初收盘': {'value': float(s.iloc[0]), 'unit': '', 'method': '首个有效交易日收盘价'},
                '期末收盘': {'value': float(s.iloc[-1]), 'unit': '', 'method': '末个有效交易日收盘价'},
                '累计收益': {'value': float((s.iloc[-1] / s.iloc[0] - 1) * 100), 'unit': '%',
                              'method': '期末收盘相对期初收盘的涨跌幅'},
                '年化波动': {'value': float(r.std() * np.sqrt(252) * 100), 'unit': '%',
                              'method': '日收益样本标准差乘 sqrt(252)'},
                '最大回撤': {'value': float(dd * 100), 'unit': '%',
                              'method': '累计净值相对历史峰值的最大跌幅'},
                '与基准相关': {'value': corr, 'unit': '', 'method': '收盘价与基准的 Pearson 相关'}},
            'charts': [{'title': '收盘价走势（末尾片段）', 'kind': 'line',
                        'x': tail.index.astype(str).tolist(), 'y': tail.tolist(),
                        'x_label': '日期', 'y_label': '收盘价（原始单位）'},
                       {'title': '累计收益走势', 'kind': 'line',
                        'x': cum.index.astype(str).tolist(), 'y': cum.tolist(),
                        'x_label': '日期', 'y_label': '累计净值'}]}
'''

FINANCIAL_CODE = '''def analyze(df):
    s = df[COL].dropna()
    return {'metrics': {
                '均值': {'value': float(s.mean()), 'unit': '', 'method': '有效季度算术均值'},
                '期末值': {'value': float(s.iloc[-1]), 'unit': '', 'method': '最近有效季度取值'},
                '最小值': {'value': float(s.min()), 'unit': '', 'method': '有效季度最小值'},
                '最大值': {'value': float(s.max()), 'unit': '', 'method': '有效季度最大值'},
                '有效季度数': {'value': int(len(s)), 'unit': '个', 'method': '非缺失季度计数'}},
            'charts': [{'title': '季度营业收入序列', 'kind': 'line',
                        'x': s.index.astype(str).tolist(), 'y': s.tolist(),
                        'x_label': '报告期', 'y_label': '营业收入（报表原始单位）'}]}
'''

CSI_CODE = '''def analyze(df):
    s = df[COL].dropna()
    tail = s.iloc[-500:]
    return {'metrics': {
                '均值': {'value': float(s.mean()), 'unit': '', 'method': '有效观测算术均值'},
                '标准差': {'value': float(s.std()), 'unit': '', 'method': '样本标准差（ddof=1）'},
                '最小值': {'value': float(s.min()), 'unit': '', 'method': '有效观测最小值'},
                '最大值': {'value': float(s.max()), 'unit': '', 'method': '有效观测最大值'},
                '有效点数': {'value': int(len(s)), 'unit': '个', 'method': '非缺失观测计数'}},
            'charts': [{'title': '子载波幅度序列（末尾片段）', 'kind': 'line',
                        'x': tail.index.astype(str).tolist(), 'y': tail.tolist(),
                        'x_label': '时间', 'y_label': '幅度（原始单位）'}]}
'''

LOTTERY_CODE = '''def analyze(df):
    s = df[COL].dropna()
    counts = s.value_counts().sort_index()
    return {'metrics': {
                '期数': {'value': int(len(s)), 'unit': '期', 'method': '有效开奖期数'},
                '唯一号码数': {'value': int(s.nunique()), 'unit': '个', 'method': '出现过的不同号码个数'},
                '均值': {'value': float(s.mean()), 'unit': '', 'method': '有效号码算术均值'},
                '标准差': {'value': float(s.std()), 'unit': '', 'method': '样本标准差（ddof=1）'},
                '出现最多的次数': {'value': int(counts.max()), 'unit': '次', 'method': '单号码历史出现次数最大值'}},
            'charts': [{'title': '红球第一位号码历史频率', 'kind': 'bar',
                        'x': counts.index.astype(str).tolist(), 'y': counts.tolist(),
                        'x_label': '号码', 'y_label': '出现次数'}]}
'''


def build_scenes():
    return {
        "weather": {
            "input": "fixtures/weather_v1.csv",
            "question": "分析站点 A 的温度水平与波动，并说明能得出什么结论",
            "note": "仓库天气样例，温度单位未声明；模型决策使用离线预设响应。",
            "column": "temperature@STA_A",
            "code": WEATHER_CODE,
            "plan": {
                "goal": "描述站点 A 的温度水平与样本内波动",
                "target_columns": ["temperature@STA_A"],
                "steps": ["计算有效观测的均值、标准差与极值并绘制末尾温度序列"],
                "hypotheses": ["温度变化可能包含日周期，但本轮只做样本内描述"],
            },
            "summary": [
                "站点 A 温度均值为 {{s1.metrics.均值}}，标准差为 {{s1.metrics.标准差}}，样本共 {{s1.metrics.有效点数}}。",
                "样本内温度范围在 {{s1.metrics.最小值}} 到 {{s1.metrics.最大值}} 之间，波动需结合时间背景理解。",
                "数据未声明单位，报告只作样本内描述，不把短期形态当作长期趋势。",
            ],
            "sections": [{
                "title": "温度水平与波动",
                "paragraph": (
                    "在站点 A 的有效观测中，温度均值为 {{s1.metrics.均值}}，标准差为 {{s1.metrics.标准差}}；"
                    "最小值为 {{s1.metrics.最小值}}，最大值为 {{s1.metrics.最大值}}。"
                    "这组统计量给出样本内的平均水平与离散程度，可作为后续判断趋势和异常的背景基线。\n\n"
                    "从末尾片段的走势看，曲线包含短期起伏与可能的日变化节奏；"
                    "由于原始数据未声明温度单位，也未提供外部的天气或设备说明，"
                    "本节只描述样本内形态，不对形成原因下结论，也不把局部起伏外推为长期趋势。"
                ),
                "evidence_refs": ["s1.metrics.均值", "s1.metrics.标准差", "s1.metrics.最小值",
                                  "s1.metrics.最大值", "s1.metrics.有效点数"],
                "chart_ids": ["s1.chart1"],
                "chart_reading": (
                    "横轴为观测时间，纵轴为温度（原始单位）。曲线在末尾片段呈连续起伏，峰谷交替出现；"
                    "可据此识别样本内的水平与波动，但读数受采样窗口限制，不能单独解释季节性或外部原因。"
                ),
                "limitation": "原始数据未声明温度单位；末尾片段只覆盖样本一部分，均值与极值均限于有效观测，不能外推到未采样时段或代表其他站点。",
            }],
        },
        "stock": {
            "input": "fixtures/stock_v1.csv",
            "question": "计算这只股票的收益、波动、回撤与基准相关性，并说明边界",
            "note": "仓库股票样例，单只股票；价格口径按输入列，模型决策使用离线预设响应。",
            "column": "close",
            "code": STOCK_CODE,
            "plan": {
                "goal": "计算收盘价口径的累计收益、波动、回撤和基准相关",
                "target_columns": ["close", "benchmark"],
                "steps": ["计算累计收益、年化波动、最大回撤与基准相关并绘图"],
                "hypotheses": ["价格波动可能与基准存在同向关系，本轮只算样本内相关系数"],
            },
            "summary": [
                "样本区间收盘价由 {{s1.metrics.期初收盘}} 变为 {{s1.metrics.期末收盘}}，累计收益 {{s1.metrics.累计收益}}。",
                "日收益年化波动为 {{s1.metrics.年化波动}}，最大回撤为 {{s1.metrics.最大回撤}}。",
                "收盘价与基准的相关系数为 {{s1.metrics.与基准相关}}，仅反映样本内同向程度。",
            ],
            "sections": [{
                "title": "价格走势与累计收益",
                "paragraph": (
                    "按输入价格口径，样本期初收盘价为 {{s1.metrics.期初收盘}}，期末收盘价为 {{s1.metrics.期末收盘}}，"
                    "对应累计收益 {{s1.metrics.累计收益}}。累计收益把逐期涨跌连乘起来，用于观察区间整体方向，"
                    "但它不反映中途波动幅度，也不代表可实现收益。\n\n"
                    "下方收盘价曲线给出价格路径，累计收益曲线把起点归一后对照。"
                    "两条图都只依赖输入列，不包含交易成本、停牌处理或复权口径选择；"
                    "若用于策略评估，还需要单独校验复权与时间切分，不能直接从本段形态推出交易信号。"
                ),
                "evidence_refs": ["s1.metrics.期初收盘", "s1.metrics.期末收盘", "s1.metrics.累计收益"],
                "chart_ids": ["s1.chart1"],
                "chart_reading": (
                    "横轴为交易日，纵轴为收盘价（原始单位）。曲线展示样本末尾片段的路径与转折；"
                    "可用来核对期初、期末位置和大致波动区间，但局部高低点不能当作买卖依据。"
                ),
                "limitation": "仅覆盖单一股票样例与给定区间，未计交易成本、税费与滑点，也不构成投资建议。",
            }, {
                "title": "波动、回撤与基准关系",
                "paragraph": (
                    "以日收益为口径，年化波动为 {{s1.metrics.年化波动}}，最大回撤为 {{s1.metrics.最大回撤}}。"
                    "最大回撤衡量累计净值从历史峰值回落的最大幅度，反映持有过程中可能承受的账面压力；"
                    "年化波动把日波动折算到年度尺度，便于与其他序列比较，但不能区分上涨波动与下跌波动。\n\n"
                    "收盘价与基准的样本内相关系数为 {{s1.metrics.与基准相关}}，"
                    "只说明两者同向变动的强弱，不说明领先滞后，也不能证明基准带动了个股。"
                    "完整结论仍需检查收益序列的平稳性、自相关与不同窗口下的稳定性。"
                ),
                "evidence_refs": ["s1.metrics.年化波动", "s1.metrics.最大回撤", "s1.metrics.与基准相关"],
                "chart_ids": ["s1.chart2"],
                "chart_reading": (
                    "横轴为交易日，纵轴为累计净值。曲线起点归一，后续起伏对应累计收益的增减；"
                    "峰顶到随后低点的最大落差就是回撤口径的来源，可用于直观定位压力区间。"
                ),
                "limitation": "相关不等于因果；样本长度有限且未做滚动窗口稳定性检验，区间结论不能保证延续。",
            }],
        },
        "financial": {
            "input": "fixtures/financial_av_v1.csv",
            "question": "描述苹果公司的季度营业收入水平与变化",
            "note": "仓库财务报表样例，公司 AAPL，金额按报表原始单位；模型决策使用离线预设响应。",
            "column": "revenue@AAPL",
            "code": FINANCIAL_CODE,
            "plan": {
                "goal": "描述 AAPL 季度营业收入的水平与样本内变化",
                "target_columns": ["revenue@AAPL"],
                "steps": ["计算季度营业收入的均值、期末值与极值并绘制序列"],
                "hypotheses": ["季度收入可能存在季节性，本轮只做水平与范围描述"],
            },
            "summary": [
                "苹果营业收入样本均值为 {{s1.metrics.均值}}，期末值为 {{s1.metrics.期末值}}。",
                "样本区间内营业收入最小值 {{s1.metrics.最小值}}、最大值 {{s1.metrics.最大值}}，共 {{s1.metrics.有效季度数}}。",
                "以上为样例报表的季度收入水平，不构成盈利或现金流质量结论。",
            ],
            "sections": [{
                "title": "季度营业收入水平",
                "paragraph": (
                    "在样例报表的有效季度中，苹果营业收入均值为 {{s1.metrics.均值}}，"
                    "最近有效季度为 {{s1.metrics.期末值}}；样本共 {{s1.metrics.有效季度数}}，"
                    "最低为 {{s1.metrics.最小值}}，最高为 {{s1.metrics.最大值}}。"
                    "这些指标反映的是收入规模及其跨度，尚未结合利润、现金流和营运资本判断质量。\n\n"
                    "收入序列的高低起伏可能来自季节性、产品周期或确认节奏；"
                    "在缺少业务说明和同行业对照的情况下，本节只描述报表中的原始金额，"
                    "不做同比归因，也不把收入水平直接外推为盈利能力。"
                ),
                "evidence_refs": ["s1.metrics.均值", "s1.metrics.期末值", "s1.metrics.最小值",
                                  "s1.metrics.最大值", "s1.metrics.有效季度数"],
                "chart_ids": ["s1.chart1"],
                "chart_reading": (
                    "横轴为报告期，纵轴为营业收入（报表原始单位）。折线显示各季度收入的高低位置；"
                    "可据此识别样本内的峰值和低谷，但报表原始金额未做同比与 TTM 调整，不能直接当作增长率。"
                ),
                "limitation": "只使用了营业收入的单个字段；没有核对报告期口径、币种与金额单位，也未检查利润和现金流质量。",
            }],
        },
        "csi": {
            "input": "fixtures/csi_v1.csv",
            "question": "描述 A1 天线 1 号子载波的幅度水平与波动",
            "note": "仓库 WiFi CSI 长表示例；模型决策使用离线预设响应。",
            "column": "amplitude@A1/SC1",
            "code": CSI_CODE,
            "plan": {
                "goal": "描述单条 CSI 子载波链路的幅度水平与波动",
                "target_columns": ["amplitude@A1/SC1"],
                "steps": ["计算有效幅度观测的均值、标准差与极值并绘制末尾序列"],
                "hypotheses": ["幅度可能随活动标签变化，本轮只做单一子载波的样本内描述"],
            },
            "summary": [
                "该子载波幅度均值为 {{s1.metrics.均值}}，标准差为 {{s1.metrics.标准差}}，共 {{s1.metrics.有效点数}}。",
                "幅度最小值为 {{s1.metrics.最小值}}，最大值为 {{s1.metrics.最大值}}。",
                "结论只对应单条子载波链路，未做相位校准和跨子载波比较。",
            ],
            "sections": [{
                "title": "子载波幅度水平与波动",
                "paragraph": (
                    "在 A1 天线 1 号子载波的有效观测中，幅度均值为 {{s1.metrics.均值}}，"
                    "标准差为 {{s1.metrics.标准差}}，最小值为 {{s1.metrics.最小值}}，最大值为 {{s1.metrics.最大值}}。"
                    "这些统计量给出该链路在样本内的静态水平与离散程度，可作为后续多载波相关和活动片段分析的基线。\n\n"
                    "幅度序列的起伏还可能受收发距离、人体遮挡和多径变化影响；"
                    "由于该场景的幅度与相位分开处理，本节不把幅度变化解释为特定动作，"
                    "也不将单条子载波的形态推广到其他天线或子载波。"
                ),
                "evidence_refs": ["s1.metrics.均值", "s1.metrics.标准差", "s1.metrics.最小值",
                                  "s1.metrics.最大值", "s1.metrics.有效点数"],
                "chart_ids": ["s1.chart1"],
                "chart_reading": (
                    "横轴为时间，纵轴为幅度（原始单位）。曲线展示末尾片段的连续起伏；"
                    "可用来核对均值所处位置及异常高低的时段，但幅度跳变可能来自真实动作，也可能是干扰或未清洗的离群点。"
                ),
                "limitation": "只分析了一条子载波；原始数据未声明幅度物理单位，未做去噪或标注活动标签，不能据此识别具体动作。",
            }],
        },
        "lottery": {
            "input": "fixtures/lottery_v1.csv",
            "question": "统计红球第一位号码的历史频率与分布，并说明不能预测中奖号码",
            "note": "仓库彩票长表示例；模型决策使用离线预设响应。",
            "column": "number@red/1",
            "code": LOTTERY_CODE,
            "plan": {
                "goal": "统计红球第一位号码的历史频率与基本分布",
                "target_columns": ["number@red/1"],
                "steps": ["统计该位置号码的出现次数、期数与均值并绘制频率柱状图"],
                "hypotheses": ["历史频率若接近均匀则无稳定偏离，但未拒绝也不等于未来可预测"],
            },
            "summary": [
                "红球第一位号码共统计 {{s1.metrics.期数}}，出现过的号码为 {{s1.metrics.唯一号码数}}。",
                "该位置号码均值为 {{s1.metrics.均值}}，标准差为 {{s1.metrics.标准差}}。",
                "单个号码历史最多出现 {{s1.metrics.出现最多的次数}}；历史频率只作描述，不能用于预测中奖号码或选号。",
            ],
            "sections": [{
                "title": "历史频率与分布",
                "paragraph": (
                    "在样本的 {{s1.metrics.期数}} 中，红球第一位共出现 {{s1.metrics.唯一号码数}} 个不同号码，"
                    "号码均值为 {{s1.metrics.均值}}，标准差为 {{s1.metrics.标准差}}；"
                    "单个号码历史出现次数最多为 {{s1.metrics.出现最多的次数}}。"
                    "这些统计量只描述样本中已开出的号码构成。\n\n"
                    "频率高低可能由样本量不足或偶然波动造成，不能说明存在可预测规律；"
                    "本节没有做均匀性的卡方检验，也不推断下一期的可能号码，"
                    "任何基于历史热号的选号建议都缺乏统计依据。"
                ),
                "evidence_refs": ["s1.metrics.期数", "s1.metrics.唯一号码数", "s1.metrics.均值",
                                  "s1.metrics.标准差", "s1.metrics.出现最多的次数"],
                "chart_ids": ["s1.chart1"],
                "chart_reading": (
                    "横轴为红球第一位号码，纵轴为历史出现次数。柱高差异反映样本内频数分布；"
                    "但单期开奖结果相互独立，柱高的差异不能当作下一期选号依据。"
                ),
                "limitation": "只统计了红球单一位置的历史频数；未做卡方、游程或自相关检验，历史数据不能提高下一期中奖概率。",
            }],
        },
    }


def run_scene(scene_id, config):
    code = config["code"].replace("COL", repr(config["column"]))
    step = {"purpose": "执行本地统计计算并生成图表", "code": code}
    finish = {
        "decision": "finish",
        "reason": "已按计划完成样本内统计并补充边界说明",
        "summary": config["summary"],
        "sections": config["sections"],
    }
    client = ScriptedSceneModel([config["plan"], step, finish])
    out = ROOT / "artifacts" / "code_agent_five_scenes" / scene_id
    request = AnalysisRequest(
        request_id=f"code_agent_five_{scene_id}",
        input_path=config["input"],
        question=config["question"],
        scene_id=scene_id,
        mode="agent",
        code_agent=True,
        dataset_note=config["note"],
        output_dir=str(out),
    )
    with patch("mtsa.code_agent.client_from_env", return_value=client):
        result = run_analysis(request, verbose=False)
    if result.status != "succeeded":
        raise RuntimeError(f"{scene_id} failed: {result.error}")
    report = out / "report.html"
    html = report.read_text(encoding="utf-8")
    print(f"{scene_id:9s} | mode={result.data.get('mode')} | report={report}")
    print(f"          摘要={html.count('结论摘要')} 图解读={html.count('结合图表的分析')} "
          f"自检={html.count('统计口径自检')} 段落={result.data['research']['sections'][0]['title']}")
    return {"scene": scene_id, "status": result.status, "mode": result.data.get("mode"),
            "report": str(report), "steps": len(result.data["research"]["steps"]),
            "sections": len(result.data["research"]["sections"]),
            "summary": len(result.data["research"].get("summary") or [])}


def main():
    root = ROOT / "artifacts" / "code_agent_five_scenes"
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for scene_id, config in build_scenes().items():
        rows.append(run_scene(scene_id, config))
    (root / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
