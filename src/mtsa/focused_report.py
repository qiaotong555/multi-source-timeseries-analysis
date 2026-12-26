"""按明确任务组织专项报告，详细结构化记录仍保存在 result.json。"""
import os

from .models import Artifact


def render_focused_report(ctx, artifacts, conclusions, evidences, quality, dataset_info, outdir,
                          warnings=None, agent=None, need_answers=None, need_unmatched=None,
                          review=None):
    os.makedirs(outdir, exist_ok=True)
    lines = ["# 时序专项分析报告", "", f"**分析问题：{ctx.plan.question}**", "",
             f"- 运行编号：`{dataset_info.get('run_id')}`",
             f"- 输入文件：`{dataset_info.get('input_path')}`",
             f"- 输入 SHA1：`{dataset_info.get('file_hash')}`",
             f"- 原始行数／清洗后行数：{dataset_info.get('row_count')}／{len(ctx.clean.frame)}",
             f"- 分析变量：{'、'.join(ctx.plan.target_columns)}",
             f"- 分析任务：{'、'.join(ctx.plan.analyses)}",
             f"- 时间范围：{ctx.clean.frame.index.min()} ～ {ctx.clean.frame.index.max()}",
             ""]
    if need_answers is not None:
        from .report import render_needs_section
        lines += render_needs_section(need_answers, need_unmatched or [])
    from .report import _md_table
    lines += ["## 1. 数据集", "",
              _md_table(["项目", "取值"], [
                  ["输入路径", dataset_info.get("input_path", "—")],
                  ["文件 SHA1", dataset_info.get("file_hash", "—")],
                  ["原始行数／清洗后行数", f"{dataset_info.get('row_count')}／{len(ctx.clean.frame)}"],
                  ["目标列", "、".join(ctx.plan.target_columns)],
                  ["运行模式", dataset_info.get("mode", "pipeline")],
              ]), ""]
    if dataset_info.get("weather_web"):
        from .weather_web import render_markdown
        lines += render_markdown(dataset_info["weather_web"])
    lines += ["## 2. 针对问题的回答", ""]
    evmap = {e.evidence_id: e for e in evidences}
    if dataset_info.get("dataset_note"):
        from .report import _md_table
        lines += [_md_table(["项目", "内容"], [["数据说明", dataset_info["dataset_note"]]]), ""]
    categories = {"trend": "趋势", "spectrum": "周期", "anomaly": "异常检测",
                  "changepoint": "变化点", "corr": "相关性", "lag": "滞后关系",
                  "seasonal": "季节性", "extreme": "极端值", "factors":"因素分析"}
    names = {"trend": "wx_series", "spectrum": "wx_spectrum", "anomaly": "wx_anomaly",
             "changepoint": "wx_anomaly", "corr": "wx_corr", "lag": "wx_corr", "factors":"wx_factors"}
    tasks = ctx.plan.analyses
    if ctx.plan.scene_id == "stock":
        categories.update({"return": "收益", "drawdown": "回撤", "volatility": "波动", "ratios": "风险比率",
                           "volprice": "量价关系", "benchmark": "基准相关", "backtest": "回测", "adjustment": "复权校验"})
        names = {"return": "stk_nav", "drawdown": "stk_nav", "volatility": "stk_rolling",
                 "ratios": "stk_rolling", "benchmark": "stk_rolling", "volprice": "stk_volprice",
                 "backtest": "stk_fold", "adjustment": "stk_series", "trend": "stk_series",
                 "spectrum": "stk_spectrum", "anomaly": "stk_anomaly", "changepoint": "stk_anomaly", "factors":"stk_factors"}
        tasks = ctx.plan.parameters.get("stock_tasks", []) + [a for a in tasks if a != "scenario_metrics"]
        lines[lines.index(f"- 分析任务：{'、'.join(ctx.plan.analyses)}")] = "- 分析任务：" + "、".join(categories.get(t, t) for t in tasks)
    for task in tasks:
        lines += [f"### {categories.get(task, task)}", ""]
        if task == "factors":
            lines += ["分析路径：先提出候选因素，控制线性时间与可识别的日内周期；天气拟合段覆盖半年时补充固定年周期背景。使用前80%样本拟合、后20%检验；比较仅时间背景、完整模型和移除单个因素后的模型。", "",
                      "指标含义：标准化系数表示控制其他变量后的关联方向与相对强度；HAC p值为拟合段探索性证据。留出R²衡量同一后段样本上的拟合表现，可为负值；移除因素后的R²下降是模型间差值，不是因果贡献比例，也不是预测准确率。", "",
                      "解释边界：这里只检验可观测因素的统计关联，不将回归结果当作因果效应；未观测到的因素需要额外数据。", ""]
            for h in ctx.plan.parameters.get("hypotheses",[]):
                lines += ["待检验假设："+h, ""]
        matched = [c for c in conclusions if c.category == categories.get(task)]
        for c in matched:
            lines += [f"**[{c.category}]** `{c.conclusion_id}` {c.text}", ""]
            evs = [evmap[e] for e in c.evidence_ids if e in evmap]
            refs = [m for e in evs for m in e.metric_ids] + [r for e in evs for r in e.data_refs]
            lines += ["计算依据／数据位置：" + ("、".join(f"`{r}`" for r in refs) or "见下方结果表与 result.json"), ""]
            if c.limitations:
                lines += [f"限制：{c.limitations}", ""]
        if not matched:
            lines += ["本项未形成可支持的文字结论；请核对下方检验结果、执行记录与数据条件。", ""]
        figs = [a for a in artifacts if a.kind == "figure_interactive"
                and names.get(task, "wx_series") in a.artifact_id]
        lines += [f"图表：[{a.title}]({os.path.basename(a.path)})" for a in figs]
        lines.append("")
    if agent and agent.get('assessment'):
        review=agent['assessment']
        lines += ['### 模型对计算证据的解释','',
            '以下为模型提出的解释性意见；引用可定位不等于语义已验证，确定性结论以上述计算和检验为准。','']
        for finding in review['findings']:
            lines += [finding['interpretation'],'', '依据：'+'、'.join('`'+i+'`' for i in finding['metric_ids']),'']
        lines += ['解释局限：'+'；'.join(review['limitations']),'',
                  '继续核查需要：'+('；'.join(review['next_data']) or '未提出额外数据需求'),'']
    elif ctx.plan.parameters.get('planning_decision')=='analyze':
        lines += ['模型尚未产出通过结构与引用校验的解释；以下仅为已完成的计算结果。','']
    lines += ["## 3. 关键指标与检验", "", "| 指标 | 变量 | 数值 | 单位 |", "|---|---|---|---|"]
    for r in list(ctx.metrics.rows) + list(ctx.extra.rows):
        value = f"{r.value:.6g}" if r.value is not None else "不可用"
        lines.append(f"| {r.name} | {r.column} | {value} | {r.unit or '—'} |")
    if ctx.tests:
        lines += ["", "| 检验 | 变量 | p 值 | 判断 |", "|---|---|---|---|"]
        for t in ctx.tests:
            lines.append(f"| {t.name} | {t.column} | {t.p_value} | {t.conclusion} |")
    if set(ctx.plan.analyses) & {"anomaly", "changepoint", "extreme"}:
        lines += ["", "## 4. 异常候选与变化点", "", "| 时间 | 变量 | 数值 | 分数 |", "|---|---|---|---|"]
        for a in ctx.anomalies:
            lines.append(f"| {a.timestamp} | {a.column} | {a.value} | {a.score} |")
        if not ctx.anomalies:
            lines.append("异常工具已执行但无候选。" if ctx.tool_ran("detect_anomalies") else "异常点：**未执行**。")
        if not ctx.tool_ran("detect_change_points"):
            lines += ["", "变化点：**未执行**，不代表没有变化点。"]
        else:
            lines += ["", f"变化点结果：{len(ctx.change_points)} 项；完整位置、方法见 `result.json → data.change_points`。"]
        if not ctx.extremes:
            lines += ["", "极端值：**未执行**。"] if "extreme" not in ctx.plan.analyses else ["", "极端值未产出；请核对样本条件。"]
    lines += ["", "## 5. 数据质量与处理", "",
              "质量检查保留全表检查；专项计算只使用上述目标变量。完整问题定位见 `result.json → data.quality`。", ""]
    for i in quality.issues:
        lines.append(f"- {i.code} / {i.column or '时间轴'}：{i.detail}")
    lines += ["", "处理记录："] + [f"- `{op}`" for op in ctx.clean.operations]
    lines += ["", "## 6. 分析计划与实际执行", "", f"参数：`{ctx.plan.parameters}`", ""]
    if agent:
        scope = agent.get("scope") or {}
        lines += ["### Agent 执行轨迹", "",
                  f"模型：`{agent.get('model')}`；运行模式：agent。",
                  "未执行工具：" + ("、".join(t for t in agent.get("allowed_tools", [])
                                             if t not in agent.get("tools_run", [])) or "无"),
                  "失败工具：" + ("、".join(s["action"] for s in agent.get("steps", [])
                                           if s.get("outcome") == "failed") or "无"), ""]
        lines += [f"范围策略：`{agent.get('scope_mode')}`；范围下限："
                  + "、".join(scope.get("tools") or [])
                  + f"；是否覆盖：{scope.get('met')}。", ""]
        for step in agent.get("steps", []):
            lines.append(f"- `{step['action']}`：{step['outcome']}；{step.get('reason', '')}")
        lines += ["", f"停止原因：`{agent.get('terminate_reason')}`。预算停止不等于所有任务已完成。"]
    else:
        lines.append("本次为固定流程：按计划执行，不包含实时大模型工具决策。")
    lines += ["", "## 7. 限制与告警", ""]
    if set(ctx.plan.analyses) & {"anomaly", "changepoint", "extreme"}:
        lines.append("异常候选不等于故障或灾害，真实原因需要核查。")
    if "spectrum" in ctx.plan.analyses:
        lines.append("周期估计受采样与样本长度影响。")
    if ctx.plan.scene_id == "stock":
        lines += ["", "### 股票口径与校验", ""]
        for c in conclusions:
            if c.category in {"数据校验", "复权校验", "免责声明"}:
                lines += [c.text, c.limitations, ""]
        if not any(c.category == "复权校验" for c in conclusions):
            lines += ["本次未得到复权一致性结果；缺少校验字段或指标工具未执行，不能认定复权正确。", ""]
        lines += ["回测只有在明确请求且指标工具成功执行时才产出；样例回测不含交易成本与滑点。", ""]
        lines += [f"收益与风险按 `{ctx.plan.parameters.get('close_column')}` 的输入价格口径计算；"
                  "复权一致性检查不等于已自动复权。", ""]
    lines += [f"- {w}" for w in warnings or []]
    if review:
        from .report import _append_review
        lines.append("")
        _append_review(lines, review)
    lines += ["", "## 8. 产物与复现", ""]
    from .verify import evidence_coverage
    coverage = evidence_coverage(conclusions, evidences)
    lines += [f"证据可定位率：{coverage.get('numeric_locatable', 0)}/"
              f"{coverage.get('numeric_conclusions', 0)}（含小数结论的计算依据定位口径，不代表语义正确率）。", ""]
    lines += [f"- [{a.title}]({os.path.basename(a.path)})" for a in artifacts]
    lines += ["", "完整结构化计算结果、质量问题和证据索引见 [result.json](result.json)。",
              "复现入口：[reproduce.py](reproduce.py)。须保留原始数据与运行环境；实时 Agent 再次决策可能不同。"]
    path = os.path.join(outdir, "report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return Artifact(artifact_id="art_report_md", kind="report_md", path=path,
                    title="专项分析报告（Markdown）", fields=list(ctx.plan.target_columns))
