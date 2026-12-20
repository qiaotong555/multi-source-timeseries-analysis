"""运行代码分析示例。默认调用已配置模型；--offline展示明确标注的协议演示。

离线响应用于验证规划、执行失败反馈、补充计算和图文报告，不冒充模型实测。
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

QUESTION = '温度和湿度是否一起变化？控制季节和日内背景后，湿度、气压能否帮助解释温度变化？请比较基准，说明局限。'

BASIC = '''def analyze(df):
    d = df[['temperature', 'humidity']].dropna()
    raw = float(d['temperature'].corr(d['humidity']))
    adjusted = d - d.groupby(d.index.month).transform('mean')
    within = float(adjusted['temperature'].corr(adjusted['humidity']))
    daily = d.resample('D').mean().dropna()
    return {'metrics': {
        '原始相关': {'value': raw, 'method': '完整有效小时观测的Pearson相关'},
        '月份内相关': {'value': within, 'method': '各变量减去所属月份均值后的Pearson相关'},
        '有效样本': {'value': float(len(d)), 'unit': '条', 'method': '温度湿度均非空的配对观测数'}},
        'charts': [{'title': '日均温度与湿度的关系', 'kind': 'scatter',
                    'x': daily['humidity'].tolist(), 'y': daily['temperature'].tolist(),
                    'x_label': '日均相对湿度（%）', 'y_label': '日均温度（℃）'}],
        'notes': ['月份去均值仅排除月尺度共同背景，未控制全部混杂因素。']}
'''

SUPPLEMENT = '''def analyze(df):
    d = df[['temperature', 'humidity', 'pressure']].dropna().sort_index()
    n = len(d)
    cut = int(n * 0.8)
    t = (d.index - d.index[0]).total_seconds().to_numpy() / 86400.0
    base = np.column_stack([np.ones(n), t / 365.25,
        np.sin(2*np.pi*t), np.cos(2*np.pi*t),
        np.sin(2*np.pi*t/365.25), np.cos(2*np.pi*t/365.25)])
    z = d[['humidity', 'pressure']].to_numpy(dtype=float)
    mu = z[:cut].mean(axis=0)
    sd = z[:cut].std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    full = np.column_stack([base, (z-mu)/sd])
    y = d['temperature'].to_numpy(dtype=float)
    b0 = np.linalg.lstsq(base[:cut], y[:cut], rcond=None)[0]
    b1 = np.linalg.lstsq(full[:cut], y[:cut], rcond=None)[0]
    p0 = base[cut:] @ b0
    p1 = full[cut:] @ b1
    denominator = float(np.sum((y[cut:] - y[cut:].mean())**2))
    r0 = 1.0-float(np.sum((y[cut:]-p0)**2))/denominator
    r1 = 1.0-float(np.sum((y[cut:]-p1)**2))/denominator
    return {'metrics': {
        '基准留出R方': {'value': r0, 'method': '按时间前80%拟合后20%评估，线性趋势、日周期和年周期为基准'},
        '加入因素留出R方': {'value': r1, 'method': '同一切分和背景项，新增湿度及气压；标准化仅使用训练段'},
        '留出增益': {'value': r1-r0, 'method': '加入因素模型留出R方减基准模型留出R方'},
        '湿度条件系数': {'value': float(b1[-2]), 'unit': '℃/训练段标准差', 'method': '控制时间背景和气压后的线性回归系数，不作因果解释'}},
        'charts': [{'title': '加入湿度和气压是否改善留出表现', 'kind': 'bar',
            'x': ['时间背景基准', '加入湿度与气压'], 'y': [r0, r1],
            'x_label': '同一时间切分下的模型', 'y_label': '留出R²（越高越好，可为负）'}],
        'notes': ['这是同时刻观测关联分析，不是未来天气预测。',
                  '全年单一站点、单次时间切分，季节和非线性结构可能未充分建模。']}
'''


class OfflineDemoClient:
    model = '离线预设响应演示（非真实模型调用）'

    def __init__(self):
        self.code_count = 0

    def chat_json(self, system, user):
        payload = json.loads(user)
        if 'steps' not in payload and 'plan' not in payload:
            return {'goal': '区分原始相关、季节共同变化和补充因素的留出关联表现',
                'target_columns': ['temperature', 'humidity', 'pressure'],
                'steps': ['比较原始相关与减去月份均值后的相关',
                          '用时间背景建立基准，再检查加入湿度气压的留出增益',
                          '依据结果解释支持与不足，避免因果表述'],
                'hypotheses': ['原始相关可能包含共同季节背景', '新增观测变量可能改善同时刻温度解释']}
        if 'previous_steps' in payload:
            self.code_count += 1
            code = BASIC.replace("['temperature', 'humidity']", "['missing_column', 'humidity']") if self.code_count == 1 else BASIC if self.code_count == 2 else SUPPLEMENT
            return {'purpose': '先计算相关关系' if self.code_count < 3 else '控制时间背景并比较留出基准', 'code': code}
        steps = payload['steps']
        if steps[-1]['outcome'] != 'ok':
            return {'decision': 'continue', 'reason': '执行返回字段不存在错误，需要修正列名', 'next_analysis': '使用temperature与humidity重新计算'}
        if len(steps) < 3:
            return {'decision': 'continue', 'reason': '只有相关系数不足以判断背景因素，需补充时间基准比较', 'next_analysis': '控制日周期、年周期与趋势，比较加入湿度气压后的时间留出表现'}
        gain = steps[-1]['result']['metrics']['留出增益']['value']
        direction = '增加因素后留出表现有所改善，支持它们提供额外的同时刻关联信息。' if gain > 0 else '增加因素后未改善留出表现，现有证据不足以支持额外解释能力。'
        basic = steps[1]['result']['metrics']
        interpretation = ('两种口径下均呈负相关，且月份内的关系仍然存在，因此不能仅用不同月份的共同起伏概括这种联系。'
                          if basic['原始相关']['value'] < 0 and basic['月份内相关']['value'] < 0 else
                          '两种口径的差异表明，相关关系需要结合时间背景解释，不能直接归结为变量之间的单一作用。')
        return {'decision': 'finish', 'reason': '已完成相关与背景基准比较，仍缺外部机制证据，结束并说明限制',
            'sections': [
                {'title': '温度与湿度的共同变化及季节背景',
                 'paragraph': '本次共有 {{s2.metrics.有效样本}} 配对观测。原始相关系数为 {{s2.metrics.原始相关}}；分别减去所属月份均值后，相关系数为 {{s2.metrics.月份内相关}}。'+interpretation+' 剩余关系还可能涉及日内背景或未观测的天气过程，需要进一步检验。散点图使用日均值帮助阅读，系数则使用小时观测，二者采样口径不同。',
                 'evidence_refs': ['s2.metrics.有效样本', 's2.metrics.原始相关', 's2.metrics.月份内相关'], 'chart_ids': ['s2.chart1'],
                 'chart_reading': '散点图横轴为日均湿度、纵轴为日均温度，用于观察两变量的共同分布。图示方向应结合小时数据的相关系数 {{s2.metrics.原始相关}} 理解；日均点云不等于对逐小时关系的独立验证。',
                 'limitation': '月份去均值没有控制全部气象过程；相关不能证明湿度造成温度变化。'},
                {'title': '控制时间背景后，候选因素是否仍有帮助',
                 'paragraph': '包含趋势、日周期和年周期的基准，其留出决定系数为 {{s3.metrics.基准留出R方}}；加入湿度与气压后为 {{s3.metrics.加入因素留出R方}}，差值为 {{s3.metrics.留出增益}}。'+direction+' 控制这些背景后的湿度条件系数为 {{s3.metrics.湿度条件系数}}，描述所选线性模型中的条件关联。',
                 'evidence_refs': ['s3.metrics.基准留出R方', 's3.metrics.加入因素留出R方', 's3.metrics.留出增益', 's3.metrics.湿度条件系数'], 'chart_ids': ['s3.chart1'],
                 'chart_reading': '柱状图横轴比较时间背景基准与加入因素的模型，纵轴是同一留出时段的决定系数。基准为 {{s3.metrics.基准留出R方}}，加入因素后为 {{s3.metrics.加入因素留出R方}}。'+direction+' 这种比较检验当前线性方案的关联解释表现，不能当作未来预测能力或因果证据。',
                 'limitation': '同一时刻变量用于解释而非预报；单站点和单次切分可能受季节差异影响，不能推广为普遍因果结论。'}]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--input', default=str(ROOT/'fixtures/real_weather/r01_berlin_hourly_2024/data.csv'))
    parser.add_argument('--question', default=QUESTION)
    parser.add_argument('--scene', choices=['weather', 'stock'], default='weather')
    parser.add_argument('--output', default=str(ROOT/'artifacts/code_agent_preview_20261214'))
    args = parser.parse_args()
    from mtsa.engine import run_analysis
    from mtsa.models import AnalysisRequest
    import mtsa.code_agent as module
    if args.offline:
        module.client_from_env = lambda: OfflineDemoClient()
    note = '项目R01样本：Open-Meteo历史API，柏林2024年小时数据，UTC。公开历史气象数据不等同于原始站点传感器观测。'
    if args.offline:
        note = '【离线协议演示】分析计划、代码和段落来自预设响应，不是本次大模型生成；所有数值由保存代码实际计算。'+note
    result = run_analysis(AnalysisRequest(request_id='code-agent-demo', input_path=args.input,
        scene_id=args.scene, question=args.question, code_agent=True, mode='agent',
        dataset_note=note if args.input == parser.get_default('input') else '用户提供文件，来源请自行核对。',
        output_dir=args.output), verbose=False)
    print(result.status)
    print(result.error.message if result.error else str(Path(args.output)/'report.html'))
    return 0 if result.status == 'succeeded' else 1


if __name__ == '__main__':
    sys.exit(main())
