"""天气和股票专项问题的确定性范围约束；明确变量的未知任务不展开概览。"""
from __future__ import annotations

import re

from .models import AnalysisPlan


def _mentions(text: str, word: str) -> bool:
    if word.isascii():
        return re.search(r"(?<![a-z0-9_])" + re.escape(word) + r"(?![a-z0-9_])", text) is not None
    return word in text


def focus_weather_plan(plan: AnalysisPlan, *, forecast: bool = False) -> AnalysisPlan:
    if plan.scene_id != "weather":
        return plan
    from .scenarios.weather import CANON

    question = plan.question.lower()
    if any(w in question for w in ("全面", "所有变量", "全部变量", "所有字段", "全部字段",
                                   "所有数据", "全部数据", "综合分析", "overview", "all variables")):
        return plan
    intents = {
        "trend": ("趋势", "走势", "trend"),
        "corr": ("相关", "correlation", "一起变化", "同步变化", "共同变化",
                 "同向变化", "反向变化", "有什么关系", "什么关系", "是否有关",
                 "有没有关系", "有无关系", "move together"),
        "lag": ("滞后", "lag"),
        "extreme": ("极端", "极值", "extreme"),
        "spectrum": ("周期", "频谱", "频域", "period", "spectrum"),
        "changepoint": ("变化点", "突变", "change point"),
        "anomaly": ("异常", "anomaly", "anomalies"),
        "stationarity": ("平稳", "stationarity"),
        "autocorr": ("自相关", "autocorrelation"),
        "normality": ("正态", "normality"),
        "seasonal": ("季节", "分解", "seasonal"),
        "volatility": ("波动", "volatility"),
        "test": ("统计检验", "statistical tests"),
        "factors": ("为什么", "原因", "影响因素", "受哪些因素", "受什么影响", "因素影响", "因素"),
    }
    analyses = [name for name, words in intents.items() if any(_mentions(question, w) for w in words)]
    if "自相关" in question and not any(w in question for w in ("互相关", "变量间", "之间")):
        analyses = [a for a in analyses if a != "corr"]
    named = [c for c in plan.target_columns if _mentions(question, c.lower())]
    requested = [canon for canon, aliases in CANON.items()
                 if any(_mentions(question, a) for a in aliases)]
    selected = [c for c in plan.target_columns if c in named or any(
        any(_mentions(c.lower(), a) or c.lower().startswith(a + "_") for a in CANON[canon])
        for canon in requested)]
    missing = [canon for canon in requested if not any(
        any(_mentions(c.lower(), a) or c.lower().startswith(a + "_") for a in CANON[canon])
        for c in plan.target_columns)]
    if missing:
        result = plan.model_copy(deep=True)
        message = "问题指定的天气变量未识别：" + "、".join(missing) + "；请确认字段映射后重新分析。"
        result.not_supported.append(message)
        result.parameters["question_focus_error"] = message
        return result
    if not analyses:
        # 仅提到变量、没给出分析任务：描述统计类问题（"温度均值是多少"）保持原计划，
        # 由指标表回答；其他不明确的任务才要求用户澄清；forecast 开关本身提供任务范围。
        if forecast:
            pass
        elif re.search(r"(均值|平均|中位数|标准差|方差|分位|最大|最小|多少|统计|描述|概况|概览)", question):
            return plan
        elif named or requested:
            # 开放式探索问法（"看看…有什么值得注意的地方"）：保留完整计划，不强行缩成单一分析任务；
            # 明确要求解释业务含义等无法落到分析项的问题仍要求澄清。
            if re.search(r"(帮我看看|看看|看一下|有什么值得注意|值得注意|值得关注|怎么样|有什么特点|什么情况|分析一下)", question):
                return plan
            result = plan.model_copy(deep=True)
            result.parameters["question_focus_error"] = (
                "已识别问题中的天气变量，但无法确定分析任务；请明确是相关关系、趋势、周期还是异常分析。")
            return result
        else:
            return plan
    if "corr" in analyses and len(selected or plan.target_columns) < 2:
        result = plan.model_copy(deep=True)
        result.parameters["question_focus_error"] = "相关关系分析需要至少两个变量，请明确要比较的变量。"
        return result
    result = plan.model_copy(deep=True)
    result.target_columns = selected or plan.target_columns
    result.analyses = analyses
    result.parameters["question_focus"] = True
    if "factors" in analyses:
        if len(selected) != 1:
            result.parameters["question_focus_error"] = "因素解释请明确一个目标变量，例如：温度受哪些因素影响。多个目标请分别提问。"
            return result
        target = selected[0]
        candidates = [c for c in plan.target_columns if c != target][:5]
        if not candidates:
            result.parameters["question_focus_error"] = "当前只有目标变量，缺少可检验的候选因素；请补充相关观测字段。"
            return result
        result.target_columns = [target] + candidates
        result.parameters.update(factor_target=target, factor_candidates=candidates,
                                 hypotheses=["候选变量可能与目标存在共同变化，需控制时间背景后检验"])
    return result


def focus_stock_plan(plan: AnalysisPlan, frame=None) -> AnalysisPlan:
    if plan.scene_id != "stock":
        return plan
    question = plan.question.lower()
    if any(w in question for w in ("全面", "综合分析", "所有指标", "全部指标", "overview")):
        return plan

    def requested(words):
        for word in words:
            for hit in re.finditer(re.escape(word), question):
                prefix = question[max(0, hit.start() - 8):hit.start()]
                if not re.search(r"(?:不要|不用|无需|不需要|不做|不进行|不分析|不含)[^，,。；;]{0,6}$", prefix):
                    return True
        return False

    tasks = {"return": ("收益", "return"), "drawdown": ("回撤", "drawdown"),
             "volatility": ("波动", "volatility"), "ratios": ("夏普", "索提诺", "sharpe", "sortino"),
             "volprice": ("量价", "成交量与", "成交量和"),
             "benchmark": ("基准", "滚动相关", "指数相关"),
             "backtest": ("回测", "walk-forward", "walk forward"),
             "adjustment": ("复权", "adjustment")}
    selected = [task for task, words in tasks.items() if requested(words)]
    if requested(("风险", "risk")):
        selected = list(dict.fromkeys(selected + ["return", "drawdown", "volatility", "ratios"]))
    generic = {"trend": ("趋势", "走势", "trend"), "spectrum": ("周期", "频谱", "spectrum"),
               "anomaly": ("异常", "anomaly"), "changepoint": ("变化点", "转折", "changepoint"),
               "stationarity": ("平稳", "stationarity"), "test": ("统计检验",)}
    analyses = [name for name, words in generic.items() if requested(words)]
    factors = requested(("为什么", "原因", "影响因素", "受什么影响", "受哪些因素"))
    if factors:
        analyses.append("factors")
    if not selected and not analyses:
        if re.search(r"不要|不用|无需|不需要|不做|不进行|不分析", question):
            result = plan.model_copy(deep=True)
            result.parameters["question_focus_error"] = "请明确要执行的股票分析任务，例如收益、回撤或量价关系。"
            return result
        return plan
    result = plan.model_copy(deep=True)
    result.parameters.update(question_focus=True, stock_tasks=selected)
    if frame is not None and plan.group_column in frame.columns and frame[plan.group_column].nunique() > 1:
        result.parameters["question_focus_error"] = "股票专项分析当前只支持单只股票，请先按股票代码筛选数据。"
        return result
    close = result.parameters.get("close_column")
    volume = result.parameters.get("volume_column")
    bench = result.parameters.get("benchmark_column")
    missing = []
    if not close:
        missing.append("收盘价 close")
    if "volprice" in selected and not volume:
        missing.append("成交量 volume")
    if "benchmark" in selected and not bench:
        missing.append("基准 benchmark")
    candidates = [c for c in (bench, volume) if c] if factors else []
    if factors and not candidates:
        missing.append("候选因素（基准 benchmark 或成交量 volume）；仅凭股价不能验证经济原因")
    if missing:
        result.parameters["question_focus_error"] = "股票专项任务缺少字段：" + "、".join(missing)
        return result
    result.target_columns = [close]
    if "volprice" in selected:
        result.target_columns.append(volume)
    if "benchmark" in selected:
        result.target_columns.append(bench)
    result.target_columns = list(dict.fromkeys(result.target_columns))
    if factors:
        result.target_columns = list(dict.fromkeys(result.target_columns + candidates))
        result.parameters.update(factor_target=close, factor_candidates=candidates,
                                 hypotheses=["基准收益和成交量变化可能与个股同期收益有关，需控制时间背景后检验"])
    result.analyses = ["scenario_metrics"] + analyses
    return result
