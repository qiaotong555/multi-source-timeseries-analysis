# -*- coding: utf-8 -*-
"""流水线编排：确定性状态机，节点边界与 doc/架构设计.md 一致。

每个节点写入 events；任何节点失败即中止并返回 status=failed，不返回占位结果。
"""
from __future__ import annotations

import json
import math
import os
import time
import uuid
from datetime import datetime
from typing import Any, Callable

import pandas as pd

from . import io_loaders, profiler, quality, preprocess, metrics, freq, stats_tests, anomaly
from . import forecast as forecast_mod
from . import replay as replay_mod
from .agent_runtime import AGENT_SCENES, agent_tools_for, build_agent_runner
from .observation import coverage_summary, tool_states
from .models import (
    DEFAULT_SEED,
    ERR_AGENT_NO_RESULT,
    ERR_AGENT_SCENE_UNSUPPORTED,
    ERR_AGENT_UNAVAILABLE,
    ERR_DATA_LOAD_FAILED,
    ERR_DATASET_TOO_LARGE,
    ERR_EMPTY_NUMERIC_COLUMN,
    ERR_INTERNAL_ERROR,
    ERR_LOOKAHEAD_VIOLATION,
    ERR_PRICE_TABLE,
    ERR_REPLAY_INVALID,
    ERR_REPLAY_MISMATCH,
    ERR_SCENE_NOT_DETECTED,
    ERR_TIME_AXIS_NOT_FOUND,
    MAX_RERUN,
    SCENE_CONFIDENCE_THRESHOLD,
    TASK_ID,
    AnalysisPlan,
    AnalysisRequest,
    MetricTable,
    AnalysisResult,
    Artifact,
    ErrorDetail,
    EventRecord,
)
from .scenarios import csi as csi_scene  # noqa: F401  注册适配器
from .scenarios import financial as financial_scene  # noqa: F401  注册适配器
from .scenarios import lottery as lottery_scene  # noqa: F401  注册适配器
from .scenarios import stock as stock_scene  # noqa: F401  注册适配器
from .scenarios import weather as weather_scene  # noqa: F401
from .scenarios.base import ScenarioContext, detect_scene, get_adapter
from .tools import ToolContext
from . import cost as cost_mod
from . import report as report_mod
from . import verify as verify_mod
from . import explore as explore_mod
from . import needs as needs_mod
from . import review as review_mod
from . import rules as rules_mod
from . import viz as viz_mod
from . import industry as industry_mod
from .planner import TOOL_SPECS, build_planner

# 规模上限。实测（10 列、含全部统计检验）：1e5 行 37 s、2e5 行 124 s、5e5 行 736 s，
# 超线性来自 ADF 的自动滞后阶随样本量增长。上限取 2e5，最坏约 2 分钟。
# 超过即明确拒绝——原先的行为是「给多少算多少」，表现为长时间无响应而非可预期的失败。
DEFAULT_MAX_ROWS = 200_000
WARN_ROWS = 100_000
# 可用 MTSA_MAX_ROWS 临时放宽，便于确认更大的机器或更快的实现是否真的可行
ENV_MAX_ROWS = "MTSA_MAX_ROWS"


def _max_rows() -> int:
    raw = os.environ.get(ENV_MAX_ROWS, "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return DEFAULT_MAX_ROWS


def _new_run_id() -> str:
    return f"run_{datetime.now():%Y%m%d}_{uuid.uuid4().hex[:8]}"


def _empty_metrics(tag: str) -> MetricTable:
    """Agent 未执行指标工具时的占位表。

    用显式的 ``generated_by`` 标明「没算」，而不是伪造一张空但看似正常的表；
    报告和下游据此可以判断指标缺失，而不是把缺失读成「没有指标」。
    """
    return MetricTable(rows=[], generated_by=tag, code_ref="")


def _agent_outputs(traj) -> tuple[MetricTable, MetricTable, list, list, list, list]:
    """把 Agent 轨迹里的工具产出还原成收尾层需要的六类结果。

    只接受 ``outcome=ok`` 的结果；失败或跳过的工具按「没有产出」处理，
    由调用方把它写进 warning，不能静默当成空结果。
    """
    def ok(name: str):
        res = traj.results.get(name)
        return res if (res is not None and res.outcome == "ok") else None

    def rows(name: str) -> list:
        res = ok(name)
        return list(res.data) if res is not None and res.data is not None else []

    metric_res = ok("compute_metrics")
    if metric_res is not None and isinstance(metric_res.data, dict):
        generic = metric_res.data.get("generic") or _empty_metrics("agent:compute_metrics")
        extra = metric_res.data.get("scenario") or _empty_metrics("agent:compute_metrics")
    else:
        generic = _empty_metrics("agent:not_run")
        extra = _empty_metrics("agent:not_run")

    return (generic, extra,
            rows("analyze_spectrum"), rows("run_stat_tests"),
            rows("detect_anomalies"), rows("detect_change_points"))


def _sample_scale_warnings(clean, qrep, profile, plan) -> list[str]:
    """短样本/高缺失的显式提示。

    C 任务的第二份数据只有 30 天、15 分钟、10% 缺失。ADF/KPSS/STL 在这类样本上
    会退化，不能静默给结论；这里只加 warning，不改变任何判定或数值。
    """
    out: list[str] = []
    rows = len(clean.frame)
    # 多实体透视后 `rows` 是时间点并集；写成「样本量仅 162 行」会误导——
    # 每家公司的实际观测数是另一回事（财报场景 162 个时间点 = 每家 81 个季度）。
    per = 0
    if getattr(plan, "group_column", None):
        for col in clean.frame.columns:
            try:
                per = max(per, int(clean.frame[col].notna().sum()))
            except (TypeError, ValueError):
                continue
    effective = per if per else rows
    focused = bool(plan.parameters.get("question_focus"))
    analyses = set(plan.analyses)
    if effective < 5000 and (not focused or analyses & {"test", "stationarity", "autocorr", "normality", "trend", "seasonal"}):
        detail = (f"每家实体约 {per} 期、共 {rows} 个时间点" if per and per != rows
                  else f"{rows} 行")
        if plan.scene_id == "lottery":
            out.append(
                f"样本量提示：{rows} 个开奖时间点（不足 5000）；频率/卡方与游程结论受样本量影响，"
                "只能作探索性参考，未拒绝不等于证明均匀或随机。"
            )
        else:
            out.append(
                f"样本量偏小：{detail}（不足 5000），ADF/KPSS/STL 等检验在小样本下可能退化；"
                "相关结论只能作探索性参考，不能当作稳定结论。"
            )
    ta = profile.time_axis
    if ta and ta.start and ta.end and "seasonal" not in set(plan.not_supported or []):
        try:
            span_days = (datetime.fromisoformat(ta.end) - datetime.fromisoformat(ta.start)).total_seconds() / 86400.0
            if span_days < 60 and (not focused or analyses & {"seasonal", "spectrum"}):
                out.append(
                    f"时间跨度仅 {span_days:.1f} 天（<60 天），无法可靠估计年周期/季节性；"
                    "季节性结论应视为未验证。"
                )
        except ValueError:
            pass
    ratios = list((qrep.missing_ratio or {}).values())
    max_missing = max(ratios) if ratios else 0.0
    if max_missing > 0.05:
        out.append(
            f"最大缺失率 {max_missing:.2%}（>5%），共插值 {clean.imputed_cells} 个单元；"
            "插值点不作为异常判定依据，缺失段附近的结论需谨慎。"
        )
    return out


class _Timer:
    """记录节点耗时与状态，写入 events。"""

    def __init__(self, events: list[EventRecord]):
        self.events = events

    def run(self, node: str, fn: Callable[[], dict[str, Any]]) -> Any:
        started = datetime.now().isoformat(timespec="seconds")
        t0 = time.perf_counter()
        try:
            res = fn()
            self.events.append(EventRecord(
                node=node, started_at=started,
                elapsed_ms=int((time.perf_counter() - t0) * 1000),
                status="succeeded", summary=res if isinstance(res, dict) else {},
            ))
            return res
        except Exception as exc:
            self.events.append(EventRecord(
                node=node, started_at=started,
                elapsed_ms=int((time.perf_counter() - t0) * 1000),
                status="failed", summary={"error": f"{type(exc).__name__}: {exc}"},
            ))
            raise


def _json_safe(value):
    """把非有限浮点替换成 null，保证失败结果也能写成合法 JSON。"""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _unexpected_failure(request: AnalysisRequest, run_id: str, outdir: str,
                        events: list[EventRecord], warnings: list[str],
                        exc: Exception, verbose: bool) -> AnalysisResult:
    """把未覆盖的节点异常收敛成 INTERNAL_ERROR，而不是让调用方看到崩溃。

    这是鲁棒性矩阵的底线：任何输入都必须有 result.json，且能看出失败在哪个节点。
    """
    last = next((e for e in reversed(events) if e.status == "failed"), None)
    node = last.node if last else "unknown"
    result = AnalysisResult(request_id=request.request_id, run_id=run_id, status="failed")
    result.error = ErrorDetail(
        code=ERR_INTERNAL_ERROR,
        message=f"分析节点 {node} 发生未分类异常，已中止并保留结果",
        details={
            "node": node,
            "exception": f"{type(exc).__name__}: {exc}"[:500],
            "hint": "该输入触发了未覆盖的边界条件；请保留原始输入与 result.json 以便复现",
        },
    )
    result.events = events
    result.warnings = warnings
    try:
        os.makedirs(outdir, exist_ok=True)
        with open(os.path.join(outdir, "result.json"), "w", encoding="utf-8") as f:
            json.dump(_json_safe(result.model_dump(mode="python")), f,
                      ensure_ascii=False, indent=2, default=str)
    except OSError:
        pass
    if verbose:
        print(f"[{ERR_INTERNAL_ERROR}] 节点 {node}: {type(exc).__name__}: {exc}")
    return result


def run_analysis(request: AnalysisRequest, verbose: bool = True,
                 dry_run: bool = False) -> AnalysisResult:
    """执行一次分析。

    `dry_run=True` 只走到「计划已产出」为止：返回字段摘要、场景、计划与将要执行的
    工具，不写任何文件、不运行检测器。供 `mtsa run --dry-run` 让用户先确认目标。
    """
    run_id = _new_run_id()
    outdir = request.output_dir or os.path.join("artifacts", run_id)
    events: list[EventRecord] = []
    warnings: list[str] = []
    try:
        return _run_analysis_impl(request, verbose, run_id, outdir, events, warnings,
                                  dry_run=dry_run)
    except Exception as exc:                      # noqa: BLE001
        if dry_run:
            res = AnalysisResult(request_id=request.request_id, run_id=run_id,
                                 status="failed")
            res.error = ErrorDetail(
                code=ERR_INTERNAL_ERROR,
                message="预演阶段发生未分类异常（dry-run 不落盘）",
                details={"exception": f"{type(exc).__name__}: {exc}"[:500]},
            )
            res.events = events
            res.warnings = warnings
            return res
        return _unexpected_failure(request, run_id, outdir, events, warnings, exc, verbose)


# Agent 白名单工具的说明，仅用于 --dry-run 的展示。
_AGENT_TOOL_DESC = {
    "compute_metrics": "指标表：趋势、波动、分位等基础统计",
    "analyze_spectrum": "频谱：主频与周期（Welch 功率谱）",
    "run_stat_tests": "统计检验：平稳性 / 自相关 / 正态性 / 趋势",
    "detect_anomalies": "异常点：离群与故障定位",
    "detect_change_points": "变化点：均值突变（突变程度以局部信噪比衡量）",
}


def _fmt_interval(sec) -> str:
    if not sec:
        return "未知"
    if float(sec) % 3600 == 0:
        return f"{int(float(sec) // 3600)}h"
    if float(sec) % 60 == 0:
        return f"{int(float(sec) // 60)}min"
    return f"{float(sec):g}s"


def _resolve_effective_mode(request: AnalysisRequest, plan: AnalysisPlan,
                            replay_source, warnings: list[str]) -> tuple[str, str]:
    """把请求里的模式解析成实际执行模式：auto 要看场景与模型可用性。"""
    requested = request.mode
    if replay_source is not None:
        return requested, "agent"
    if requested != "auto":
        return requested, requested
    from .llm_client import client_from_env
    if plan.scene_id not in AGENT_SCENES:
        warnings.append(
            f"auto 模式：当前场景（{plan.scene_id}）尚未接入 Agent，已回退 pipeline")
        return requested, "pipeline"
    if client_from_env() is None:
        warnings.append("auto 模式：未配置可用的模型客户端，已回退 pipeline")
        return requested, "pipeline"
    return requested, "agent"


def _preview_payload(request: AnalysisRequest, raw, profile, qrep, plan: AnalysisPlan,
                     requested_mode: str, effective_mode: str, outdir: str,
                     warnings: list[str]) -> dict[str, Any]:
    """dry-run 的输出：只描述「接下来要做什么」，不含任何计算结果。"""
    axis = profile.time_axis
    group_col = plan.group_column
    groups = 1
    if group_col and group_col in raw.frame.columns:
        groups = int(raw.frame[group_col].nunique(dropna=True))
    if effective_mode == "agent":
        tools = [{"name": n, "description": _AGENT_TOOL_DESC.get(n, "")}
                 for n in agent_tools_for(plan.scene_id, plan)]
    else:
        tools = [{"name": a, "description": TOOL_SPECS.get(a, "场景专属分析（不由模型裁剪）")}
                 for a in plan.analyses]
    missing = [v for v in (qrep.missing_ratio or {}).values() if v is not None]
    return {
        "dry_run": True,
        "input": {
            "path": request.input_path,
            "format": raw.spec.format,
            "rows": raw.row_count,
            "columns": list(raw.frame.columns),
            "time_column": axis.column if axis else None,
            "time_start": axis.start if axis else None,
            "time_end": axis.end if axis else None,
            "interval": _fmt_interval(axis.median_interval_seconds if axis else None),
            "interval_stable": bool(profile.sampling.interval_stable),
            "group_column": group_col,
            "groups": groups,
            "numeric_columns": list(profile.numeric_columns),
        },
        "quality": {
            "issues": len(qrep.issues),
            "max_missing_ratio": max(missing) if missing else 0.0,
            "duplicates": qrep.duplicate_timestamps,
            "out_of_order": qrep.out_of_order,
            "gaps": qrep.gap_count,
            "anomaly_candidates": qrep.anomaly_candidate_count,
        },
        "scene": {
            "scene_id": plan.scene_id,
            "confidence": plan.scene_confidence,
            "source": "显式指定 --scene" if request.scene_id else "自动识别",
        },
        "mode": effective_mode,
        "mode_requested": requested_mode,
        "plan": {
            "plan_source": plan.plan_source,
            # 请求侧想要什么（None = 跟随服务端环境变量）；与 plan_source 对照着看，
            # 才知道"要 rule 得到 rule"还是"要 llm 回退成了 rule"。
            "planner_requested": request.planner or "env",
            "planner_version": plan.planner_version,
            "analyses": list(plan.analyses),
            "target_columns": list(plan.target_columns),
            "resample_rule": plan.resample_rule,
            "parameters": dict(plan.parameters or {}),
        },
        "tools": tools,
        "warnings": list(warnings),
        "output_dir": os.path.abspath(outdir),
    }


def _dry_run_result(request: AnalysisRequest, run_id: str, raw, profile, qrep,
                    plan: AnalysisPlan, requested_mode: str, effective_mode: str,
                    outdir: str, warnings: list[str],
                    events: list[EventRecord]) -> AnalysisResult:
    result = AnalysisResult(request_id=request.request_id, run_id=run_id,
                            status="succeeded")
    result.data = {"plan": plan.model_dump(),
                   "preview": _preview_payload(request, raw, profile, qrep, plan,
                                               requested_mode, effective_mode,
                                               outdir, warnings)}
    # 只保留只读节点的轨迹：清洗之后的节点在 dry-run 里根本没有执行
    result.events = list(events)
    result.warnings = warnings
    return result


def _run_analysis_impl(request: AnalysisRequest, verbose: bool, run_id: str,
                       outdir: str, events: list[EventRecord],
                       warnings: list[str], dry_run: bool = False) -> AnalysisResult:
    timer = _Timer(events)
    result = AnalysisResult(request_id=request.request_id, run_id=run_id, status="running")

    def fail(code: str, message: str, **details) -> AnalysisResult:
        result.status = "failed"
        result.error = ErrorDetail(code=code, message=message, details=details)
        result.events = events
        result.warnings = warnings
        # 失败也要落盘：既便于事后排查，也让进程隔离的调用方能区分
        # 「分析失败」与「子进程崩溃」——后者根本没有 result.json。
        # 例外是 --dry-run：它对用户的承诺就是「什么都不写」，失败时同样不落盘。
        if not dry_run:
            try:
                os.makedirs(outdir, exist_ok=True)
                with open(os.path.join(outdir, "result.json"), "w", encoding="utf-8") as f:
                    f.write(result.model_dump_json(indent=2))
            except OSError:
                pass                              # 目录不可写不应掩盖原始错误
        if verbose:
            print(f"[{code}] {message}")
        return result

    if request.code_agent and (dry_run or request.replay_from or request.param_overrides
                              or request.forecast or request.max_cost):
        return fail("CODE_AGENT_OPTIONS", "代码分析模式暂不支持预演、旧轨迹重放、参数覆盖、预测开关或金额预算")

    # ---- 0. 重放源 ----
    # 重放只读取 agent 运行的 result.json；计划、步骤与原始输入都来自这份记录。
    replay_source = None
    if request.replay_from:
        try:
            replay_source = replay_mod.load_replay(request.replay_from)
        except replay_mod.ReplayError as exc:
            return fail(ERR_REPLAY_INVALID, str(exc), path=request.replay_from)
        if request.mode != "agent":
            return fail(ERR_REPLAY_INVALID,
                        "重放只适用于 agent 结果；请使用 --mode agent",
                        mode=request.mode)
        if request.param_overrides:
            return fail(ERR_REPLAY_INVALID,
                        "重放不接受 --param：计划参数已记录在轨迹中",
                        overrides=sorted(request.param_overrides))
        if request.analyses:
            return fail(ERR_REPLAY_INVALID,
                        "重放不接受 --analyses：分析项已记录在轨迹中",
                        analyses=list(request.analyses))

    # ---- 1. 导入 ----
    try:
        timer.run("load_dataset", lambda: {})
        raw = io_loaders.load_dataset(
            request.input_path,
            time_column=request.time_column,
            value_columns=request.value_columns,
            group_column=request.group_column,
            unit=request.unit,
            sampling_interval=request.sampling_interval,
        )
        events[-1].summary = {"rows": raw.row_count, "columns": len(raw.frame.columns),
                              "format": raw.spec.format}
    except ValueError as exc:
        return fail(ERR_DATA_LOAD_FAILED, str(exc), path=request.input_path)
    except Exception as exc:
        return fail(ERR_INTERNAL_ERROR, "导入节点发生未分类异常", detail=f"{type(exc).__name__}: {exc}")

    # ---- 1b. 规模检查 ----
    # 必须在摘要之前：否则摘要、清洗、指标、统计检验都要跑一遍才失败，
    # 用户已经等了几分钟才看到报错，与「卡死」的体感没有区别。
    _limit = _max_rows()
    if raw.row_count > _limit:
        return fail(ERR_DATASET_TOO_LARGE,
                    f"数据行数 {raw.row_count} 超过本实现的上限 {_limit}，已在导入后中止",
                    rows=raw.row_count, limit=_limit,
                    measured={"1e5": "37 s", "2e5": "124 s", "5e5": "736 s"},
                    hint=("统计检验的滞后阶随样本量增长，耗时超线性。请先降采样"
                          "（如按小时聚合成日频）或按时间分片分别分析；"
                          f"确需一次跑完可用环境变量 {ENV_MAX_ROWS} 放宽上限"))
    if raw.row_count > WARN_ROWS:
        warnings.append(
            f"数据行数 {raw.row_count} 较大，统计检验预计耗时数分钟（实测 2e5 行约 124 s）")

    # ---- 2. 摘要 ----
    profile, parsed_time = profiler.profile_dataset(raw)
    timer.run("profile_dataset", lambda: {
        "time_axis": profile.time_axis.column if profile.time_axis else None,
        "numeric_columns": len(profile.numeric_columns),
        "gaps": profile.sampling.gap_count,
    })
    if profile.time_axis is None:
        return fail(ERR_TIME_AXIS_NOT_FOUND,
                    "未识别到可解析的时间字段（格式不一致、混合时区或全为空都会导致此结果）",
                    columns=list(raw.frame.columns),
                    hint="请先统一时间格式与时区，或用 --time-column 显式指定时间列")
    if not profile.numeric_columns:
        return fail(ERR_EMPTY_NUMERIC_COLUMN, "未识别到任何有效数值列",
                    columns=list(raw.frame.columns))

    # ---- 3. 质量检查 ----
    qrep = quality.check_quality(raw, profile, parsed_time)
    timer.run("check_quality", lambda: {"issues": len(qrep.issues),
                                        "anomaly_candidates": qrep.anomaly_candidate_count})

    # ---- 4. 场景识别与计划 ----
    # 计划由「计划层」产出：有 LLM 配置且校验通过则用模型计划，否则回退规则计划。
    # 无论来源如何，节点 5 至 12 的执行逻辑完全一致，数值结论仍由代码产出。
    web_block = None
    if replay_source is not None:
        # 重放不重新规划：使用记录里的计划快照，参数与目标列完全一致。
        plan_data = replay_source["plan"]
        adapter = get_adapter(plan_data["scene_id"])
        confidence = float(plan_data.get("scene_confidence") or 1.0)
        plan = AnalysisPlan.model_validate(plan_data)
        plan_source = plan_data.get("plan_source", "replay")
    else:
        adapter, confidence, scores = detect_scene(raw.frame, profile)
        if request.scene_id:
            adapter = get_adapter(request.scene_id)
            confidence = 1.0
        elif adapter is None or confidence < SCENE_CONFIDENCE_THRESHOLD:
            return fail(ERR_SCENE_NOT_DETECTED,
                        f"场景识别置信度不足（最高 {confidence:.3f} < {SCENE_CONFIDENCE_THRESHOLD}），"
                        f"请显式指定 --scene",
                        scores={k: round(v, 4) for k, v in scores.items()})
        if request.code_agent:
            from .code_agent import run_code_analysis
            return run_code_analysis(request, result, raw, profile, qrep, parsed_time,
                                     adapter, outdir, events, warnings)
        planner = build_planner(adapter, mode=request.planner)
        plan, plan_source = planner.plan(request.question, profile, qrep, adapter, raw.frame)
        from .question_focus import focus_stock_plan, focus_weather_plan
        from . import weather_web
        decision = plan.parameters.get("planning_decision")
        if decision in ("clarify","unsupported","unavailable"):
            result.data = {"plan":plan.model_dump(mode="json")}
            code = {"clarify":"ANALYSIS_NEEDS_CLARIFICATION","unsupported":"ANALYSIS_NOT_SUPPORTED",
                    "unavailable":"PLANNER_UNAVAILABLE"}[decision]
            return fail(code,plan.parameters.get("planning_message","请补充分析目标"),
                        original_question=request.question)
        if request.planner == "llm" and plan_source == "rule" and getattr(planner,"last_error",None):
            return fail("PLANNER_UNAVAILABLE",planner.last_error)
        if plan_source in ("llm","cache"):
            if plan.scene_id in ("csi", "lottery"):
                # 新场景没有专项裁剪报告与词表：即使计划来源是模型，也按完整规则报告渲染。
                plan.parameters["question_focus"] = False
            else:
                plan.parameters["question_focus"] = True
            usage=getattr(getattr(planner,"client",None),"usage_summary",None)
            if plan_source=="llm" and callable(usage):
                planning_usage=usage()
                if planning_usage:
                    plan.parameters["planning_usage"]=planning_usage
            warnings.append("初始模型计划调用与Agent执行阶段分别计量；Agent执行预算不包含初始计划调用。")
            if plan.scene_id == "stock" and "stock_tasks" not in plan.parameters:
                scoped = focus_stock_plan(plan,raw.frame)
                plan.parameters["stock_tasks"] = scoped.parameters.get("stock_tasks",[])
        elif request.question_focus or (request.web_search and plan.scene_id == "weather"
                                        and weather_web.is_factor_question(request.question)):
            plan = focus_stock_plan(focus_weather_plan(plan, forecast=request.forecast), raw.frame)
        if plan.parameters.get("question_focus_error"):
            return fail(ERR_EMPTY_NUMERIC_COLUMN, plan.parameters["question_focus_error"])
        # 天气场景联网检索（显式 --web-search）：先搜外部资料、抽取候选因素并与数据列对齐，
        # 再把“已对齐”的候选送入因素检验；未覆盖因素只进报告清单，不参与计算。
        if request.web_search and plan.scene_id == "weather":
            web_block = weather_web.build_weather_web(
                request.question, raw.frame,
                target_col=plan.parameters.get("factor_target"),
                outdir=outdir)
            if "factors" in plan.analyses:
                target = plan.parameters.get("factor_target")
                chosen = [m for m in web_block.get("matched", [])
                          if m.get("column") and m.get("column") != target][:5]
                candidates = [m["column"] for m in chosen]
                if candidates:
                    plan.parameters["factor_candidates"] = candidates
                    plan.parameters["hypotheses"] = [
                        f"{m['factor']}可能与{web_block.get('target_name') or target}存在关联，"
                        "需控制时间背景后检验" for m in chosen]
                    if set(plan.analyses) <= {"factors"}:
                        plan.target_columns = [target] + candidates
                    web_block["analysis_candidates"] = candidates
                    web_block["candidate_source"] = "检索候选因素（已与数据字段对齐）"
                else:
                    existing = list(plan.parameters.get("factor_candidates") or [])
                    web_block["analysis_candidates"] = existing
                    web_block["candidate_source"] = "检索因素在数据中无对应字段，沿用数据现有数值列作为候选"
                    web_block.setdefault("notes", []).append(
                        "检索得到的候选因素在上传数据中没有对应字段；因素分析改用数据现有数值列，"
                        "未覆盖因素见清单，不能写成“本数据发现”。")
                    if existing and set(plan.analyses) <= {"factors"}:
                        plan.target_columns = [target] + existing
        plan.scene_confidence = round(float(confidence), 4)
        plan.plan_source = plan_source
        if getattr(planner, "last_error", None):
            warnings.append(f"计划层回退到规则模式：{planner.last_error}")
        open_units = (plan.parameters or {}).get("unit_change_open_intervals") or []
        if open_units:
            where = "、".join("%s@%s" % (x.get("column"), x.get("start_time"))
                             for x in open_units[:3])
            warnings.append(
                f"检测到单侧疑似单位变化（{where}）：未自动换算。"
                "单侧转移无法区分量纲变化与真实水平跳变，请在报告中人工核对。")

    # ---- 4a. 分析项覆盖（P2：显式 --analyses / 请求字段；优先级高于关键词裁剪与模型计划）----
    # 与 --param 同一原则：未知项、场景不支持项、空列表都中止并列出允许清单，不静默忽略。
    if request.analyses is not None:
        requested = list(dict.fromkeys(
            str(a).strip() for a in request.analyses if str(a).strip()))
        scene_unsupported = set(plan.not_supported or [])
        allowed = sorted(set(TOOL_SPECS) - scene_unsupported)
        unknown = sorted(set(requested) - set(TOOL_SPECS))
        unsupported = sorted(set(requested) & scene_unsupported)
        if not requested or unknown or unsupported:
            parts = []
            if not requested:
                parts.append("列表为空")
            if unknown:
                parts.append("未知分析项 %s" % unknown)
            if unsupported:
                parts.append("场景不支持 %s" % unsupported)
            return fail(ERR_INTERNAL_ERROR,
                        "无效的 analyses 覆盖（" + "；".join(parts) + "）；已中止",
                        reason="invalid_analyses", requested=requested,
                        unknown=unknown, unsupported=unsupported, allowed=allowed)
        plan.analyses = requested
        events.append(EventRecord(
            node="analyses_override", started_at=datetime.now().isoformat(timespec="seconds"),
            elapsed_ms=0, status="succeeded", summary={"applied": requested},
        ))

    # ---- 4b. 参数覆盖（调参入口，不修改适配器默认值）----
    if request.param_overrides:
        unknown = sorted(set(request.param_overrides) - set(plan.parameters))
        if unknown:
            return fail(ERR_INTERNAL_ERROR,
                        f"未知的计划参数：{unknown}，不会生效，已中止",
                        reason="invalid_param_override",
                        unknown=unknown, allowed=sorted(plan.parameters))
        plan.parameters.update(request.param_overrides)
        events.append(EventRecord(
            node="param_override", started_at=datetime.now().isoformat(timespec="seconds"),
            elapsed_ms=0, status="succeeded",
            summary={"applied": request.param_overrides},
        ))

    # ---- 4b′. 行业映射（财务场景可选，#75）----
    # 给了才生效：读文件 → 严格校验 → 挂到计划参数（随 result.json 落盘，重放可直接复现）。
    # 重放使用记录里的计划快照，不重新读文件。
    if request.industry_map_path and replay_source is None:
        if plan.scene_id != "financial":
            return fail(ERR_INTERNAL_ERROR,
                        f"--industry-map 只适用于 financial 场景（当前 {plan.scene_id}）",
                        reason="industry_map_scene_unsupported", scene=plan.scene_id)
        try:
            plan.parameters["industry_map"] = industry_mod.load_industry_map(
                request.industry_map_path)
        except industry_mod.IndustryMapError as exc:
            return fail(ERR_INTERNAL_ERROR, f"行业映射不可用：{exc}",
                        reason="industry_map_invalid", path=request.industry_map_path)

    timer.run("plan", lambda: {"scene": plan.scene_id, "confidence": plan.scene_confidence,
                                "analyses": len(plan.analyses),
                                "overrides": len(request.param_overrides),
                                "plan_source": plan.plan_source})

    # ---- 4c. 预演（--dry-run）----
    # 到此为止只做了只读操作：导入、摘要、质量检查、场景识别、出计划。
    # 清洗（会改数据）、检测器、图表、报告都在后面，所以这里直接返回就能满足
    # 「不写 artifacts、不调检测器」；计划与真跑同源，不存在两套逻辑。
    if dry_run:
        requested_mode, effective_mode = _resolve_effective_mode(
            request, plan, replay_source, warnings)
        return _dry_run_result(request, run_id, raw, profile, qrep, plan,
                               requested_mode, effective_mode, outdir,
                               warnings, events)

    # ---- 5. 清洗 ----
    clean = preprocess.clean_dataset(raw, profile, parsed_time, plan)
    timer.run("clean_dataset", lambda: {"rows": len(clean.frame),
                                        "imputed": clean.imputed_cells,
                                        "unit_conversions": len(clean.unit_conversions)})
    if plan.scene_id == "csi":
        warnings.append("CSI 频谱与时频图仅使用各序列最长连续等间隔有效片段；不跨缺口插值，不能代表未覆盖时段。")
    if clean.frame.empty:
        return fail(ERR_EMPTY_NUMERIC_COLUMN, "清洗后数据集为空，无法继续分析")
    for msg in _sample_scale_warnings(clean, qrep, profile, plan):
        if msg not in warnings:
            warnings.append(msg)
    if any(op.get("op") == "replace_nonfinite_with_nan" for op in clean.operations):
        warnings.append("检测到 inf/-inf 等非有限数值，已按缺失处理并插值；相关结论需谨慎。")
    const_cols = [c for c in plan.target_columns
                  if c in clean.frame.columns and clean.frame[c].nunique(dropna=True) <= 1]
    if const_cols:
        warnings.append(f"常数列（方差为 0）不参与统计检验：{const_cols}")

    # ---- 5b. 运行模式解析 ----
    # auto：有模型且场景支持 → agent；否则回退 pipeline，并把原因写进 warnings。
    # 重放不需要模型，因此 replay 始终按 agent 处理。
    requested_mode, effective_mode = _resolve_effective_mode(
        request, plan, replay_source, warnings)
    if effective_mode != "agent" and request.max_cost:
        warnings.append("pipeline 模式不调用模型，金额预算（--max-cost）不适用；本次未检查")

    # ---- 6-10. 分析层 ----
    # pipeline：固定顺序，行为与 T1.8 保持一致。
    # agent：在场景白名单内由模型选择工具；数值仍由工具内部的确定性代码产出。
    agent_info: Optional[dict[str, Any]] = None
    agent_tools: tuple[str, ...] = ()
    if effective_mode == "agent":
        if plan.scene_id not in AGENT_SCENES:
            return fail(
                ERR_AGENT_SCENE_UNSUPPORTED,
                f"Agent 模式尚未支持场景 {plan.scene_id}",
                scene=plan.scene_id, supported=list(AGENT_SCENES),
                hint="请改用 --mode pipeline",
            )
        agent_tools = agent_tools_for(plan.scene_id, plan)

        # E2 成本语义：价目表先校验再跑，配置错误不该等到花完 token 才暴露。
        # 未配置时 price_table 为 None，金额字段整体缺失（不写 0 冒充免费）。
        price_table = None
        price_path = request.price_table or cost_mod.price_table_path()
        if price_path:
            try:
                price_table = cost_mod.load_price_table(price_path)
            except cost_mod.PriceTableError as exc:
                return fail(ERR_PRICE_TABLE, str(exc), path=price_path,
                            hint="金额是可选能力；不需要金额时去掉 --price-table / "
                                 f"{cost_mod.ENV_PRICE_TABLE}")
        if request.max_cost and price_table is None:
            # 设了上限却算不出金额，预算永远无法核对；这属于配置错误，跑之前就说清
            return fail(
                ERR_PRICE_TABLE,
                "已设置金额预算（--max-cost），但没有配置价目表，预算无法核对",
                hint=("同时提供 --price-table 或设置 "
                      f"{cost_mod.ENV_PRICE_TABLE}；没有价格就不做金额换算，也不按 0 计价"),
            )
        tool_ctx = ToolContext(clean=clean, plan=plan, adapter=adapter, quality=qrep)
        agent_started = datetime.now().isoformat(timespec="seconds")
        t_agent = time.perf_counter()
        usage_client = None            # 重放不调用模型，因此没有客户端也没有 token
        if replay_source is not None:
            traj = replay_mod.replay_steps(replay_source, tool_ctx)
        else:
            runner = build_agent_runner(
                tool_ctx,
                request.question,
                max_steps=request.agent_max_steps,
                allowed_tools=agent_tools,
                scope_mode=request.agent_scope,
                max_extra_steps=request.agent_max_extra_steps,
                max_tokens=request.agent_max_tokens,
            )
            if runner is None:
                return fail(
                    ERR_AGENT_UNAVAILABLE,
                    "Agent 模式需要模型配置，但当前没有可用的客户端",
                    required_env=["MTSA_LLM_BASE_URL", "MTSA_LLM_API_KEY", "MTSA_LLM_MODEL"],
                    hint="配置环境变量后重试；未配置时请使用 --mode pipeline",
                )
            traj = runner.run()
            usage_client = runner.client
        agent_elapsed = int((time.perf_counter() - t_agent) * 1000)
        agent_info = traj.to_dict()
        states = tool_states(traj, agent_tools)
        agent_info.update({"mode": "agent", "elapsed_ms": agent_elapsed,
                           "max_steps": request.agent_max_steps,
                           "max_extra_steps": request.agent_max_extra_steps,
                           "max_tokens": request.agent_max_tokens,
                           "tool_states": states,
                           "replay_version": replay_mod.REPLAY_VERSION,
                           "coverage": coverage_summary(plan, traj, agent_tools)})
        # 模型 token 用量：服务端未返回 usage 时留空，不用估算值冒充成本。
        usage_fn = getattr(usage_client, "usage_summary", None)
        tokens = usage_fn() if callable(usage_fn) else None
        if tokens:
            agent_info["tokens"] = tokens
        if price_table is not None:
            if tokens:
                try:
                    cost_info = cost_mod.estimate_cost(tokens, price_table)
                except cost_mod.CostError as exc:
                    warnings.append(f"金额未计算：{exc}")
                else:
                    used_model = getattr(usage_client, "model", None)
                    cost_info["model_match"] = cost_mod.model_matches(price_table, used_model)
                    if cost_info["model_match"] is False:
                        warnings.append(
                            f"价目表标注的模型（{price_table.model}）与实际调用的模型"
                            f"（{used_model}）不一致：金额可能偏差，请核对价目表")
                    if request.max_cost:
                        try:
                            cost_info["budget"] = cost_mod.check_budget(
                                cost_info, request.max_cost)
                        except cost_mod.CostError as exc:
                            warnings.append(f"金额预算未检查：{exc}")
                        else:
                            over = cost_info["budget"]
                            if over.get("exceeded"):
                                warnings.append(
                                    f"金额超出预算：{cost_info['currency']} "
                                    f"{cost_info['total']:.4f} > 上限 {over['limit']}，"
                                    f"超出 {over['over_by']}。按配置只标记，未中止运行")
                    agent_info["cost"] = cost_info
            else:
                warnings.append(
                    "已配置价目表，但服务端未返回 usage：本次金额无法计算（不估算）")
        budget = agent_info.get("budget") or {}
        if budget.get("unavailable"):
            warnings.append("token 预算未生效：服务端未返回 usage；本次运行未按预算截断")
        if budget.get("exhausted"):
            precheck = budget.get("precheck") or {}
            if precheck.get("blocked"):
                warnings.append(
                    "token 预算前置拦截（已用 {}/{}，下次调用预计再需 {}，会超限），"
                    "运行被截断；未覆盖的分析见 scope.missing，不能当作完整分析引用".format(
                        budget.get("used"), budget.get("limit"), precheck.get("reserve")))
            else:
                warnings.append(
                    "token 预算已用尽（{}/{}），运行被截断；未覆盖的分析见 scope.missing，"
                    "不能当作完整分析引用".format(budget.get("used"), budget.get("limit")))
        # 哈希只覆盖决策路径；耗时、时间戳、run_id 不参与
        agent_info["trajectory_sha256"] = replay_mod.trajectory_hash(agent_info)
        # 先把轨迹放进结果：即使下面判定为失败，result.json 里也能看到模型做了什么。
        result.data = {"agent": agent_info}

        for step in traj.steps:
            events.append(EventRecord(
                node=step.action,
                started_at=step.started_at or agent_started,
                elapsed_ms=step.elapsed_ms,
                status=("succeeded" if step.outcome == "ok"
                        else "skipped" if step.outcome == "skipped" else "failed"),
                summary={"outcome": step.outcome, "reason": step.reason,
                         "summary": step.summary},
            ))
        events.append(EventRecord(
            node="agent_analysis", started_at=agent_started, elapsed_ms=agent_elapsed,
            status="succeeded",
            summary={"steps": traj.step_count, "terminate_reason": traj.terminate_reason,
                     "tools_run": traj.tools_run, "allowed_tools": list(agent_tools),
                     "replayed": replay_source is not None},
        ))

        if not traj.tools_run:
            return fail(
                ERR_AGENT_NO_RESULT,
                "Agent 没有成功执行任何分析工具，不能生成空报告冒充成功",
                terminate_reason=traj.terminate_reason,
                rejects=traj.rejects[-3:],
            )

        mtab, extra, spectra, tests, anomalies, change_points = _agent_outputs(traj)
        missing = [t for t in agent_tools if states[t] == "not_run"]
        failed = [t for t in agent_tools if states[t] == "failed"]
        skipped = [t for t in agent_tools if states[t] == "skipped"]
        if missing:
            warnings.append(
                "Agent 未执行以下分析工具：" + "、".join(missing)
                + "。对应分析为空，不能解读为「未发现问题」。"
            )
        if failed:
            warnings.append(
                "Agent 执行失败的分析工具：" + "、".join(failed)
                + "。失败不等于没有问题，报告中对应分析为空。"
            )
        if skipped:
            warnings.append(
                "Agent 跳过的分析工具：" + "、".join(skipped)
                + "。跳过表示前置条件不满足，不是执行成功。"
            )
        if "compute_metrics" in missing or "compute_metrics" in failed:
            warnings.append("指标工具未成功执行：报告中的指标表与依赖指标的结论会缺失。")
        if not spectra and "analyze_spectrum" in agent_tools and "analyze_spectrum" not in missing:
            warnings.append("频域分析未产出结果：采样率无法识别或样本长度不足")
    else:
        # ---- 6. 指标 ----
        # 计算必须放进 timer.run：否则 compute_metrics 抛异常时没有失败节点记录，
        # 顶层护栏只能报 node=unknown。
        def _compute_metrics():
            return metrics.compute_metrics(clean, plan), adapter.extra_metrics(clean, plan)

        from .factors import FactorAnalysisError
        try:
            mtab, extra = timer.run("compute_metrics", _compute_metrics)
        except FactorAnalysisError as exc:
            result.data={"plan":plan.model_dump(mode="json"),"quality":qrep.model_dump(mode="json")}
            return fail("FACTOR_ANALYSIS_UNAVAILABLE",str(exc))
        events[-1].summary = {"generic": len(mtab.rows), "scenario": len(extra.rows)}

        # ---- 7. 频域 ----
        spectra = []
        if "spectrum" in plan.analyses:
            spectra = freq.analyze_spectrum(clean, plan)
            if not spectra:
                warnings.append("频域分析未产出结果：采样率无法识别或样本长度不足")
        timer.run("analyze_spectrum", lambda: {"columns": len(spectra)})

        # ---- 8. 统计检验 ----
        tests = stats_tests.run_stat_tests(clean, plan)
        # 场景专属检验（可选钩子）：彩票的号码频率卡方、奇偶/区间分布、窗口同质性等。
        # 与通用检验合并进同一张表，报告第 7 节与 needs 共用同一份 ctx.tests。
        extra_tests_fn = getattr(adapter, "extra_tests", None)
        if callable(extra_tests_fn):
            tests = list(tests) + list(extra_tests_fn(clean, plan))
        timer.run("run_stat_tests", lambda: {"tests": len(tests)})

        # ---- 9. 异常与变化点 ----
        anomalies = anomaly.detect_anomalies(clean, plan) if "anomaly" in plan.analyses else []
        change_points = anomaly.detect_change_points(clean, plan) if "changepoint" in plan.analyses else []
        timer.run("detect_anomalies", lambda: {"anomalies": len(anomalies),
                                               "change_points": len(change_points)})

        # 计划里没选的检测项：这些小节一定是空的。必须显式说「没跑」，
        # 否则读者会把空当成零检出（与 agent 模式的 warnings 同一口径）。
        # 场景显式标记 not_supported 的项（如彩票不做异常/变化点）不算漏跑，不告警。
        _unsupported = set(plan.not_supported or [])
        omitted = [a for a in ("anomaly", "changepoint")
                   if a not in plan.analyses and a not in _unsupported]
        # 极值随 `anomaly` 一起产出，所以只有两者都没选时才算「没做」
        if ("extreme" not in plan.analyses and "anomaly" not in plan.analyses
                and "extreme" not in _unsupported):
            omitted.append("extreme")
        if omitted:
            warnings.append(
                "本次计划未包含以下分析项：" + "、".join(omitted)
                + "。报告中对应小节标注为「未执行」，不能解读为「未发现问题」。"
            )

    # ---- 9c. 结论级异常收敛（A 档改进 1） ----
    # 检测器给全量候选，报告只写「每列严重度前 k」——这是口径变更：
    # `data.anomalies` 仍是检测器全量（检测层评估读它，不能动），
    # `data.conclusion_anomalies` 才是写进报告的集合（结论层评估读它）。
    top_k = int(plan.parameters.get("conclusion_top_k", 8) or 0)
    conclusion_anomalies = anomaly.converge_anomalies(anomalies, top_k)

    # ---- 9b. 绝对极端（描述性；不并入 anomalies，不参与异常判定） ----
    # 由谁决定「算不算」：
    #   - pipeline：计划里要有 `extreme` 或 `anomaly`（极值随异常检测一起产出）；
    #   - agent：工具集里没有独立的极值工具，只要走了 agent 分支就照常算
    #     （维持 D2「与模式无关」的约定）。
    # 曾经是无条件计算，于是模型只选 trend/seasonal 时，报告 8b 照样打印整张极值表，
    # 而 `extreme` 这个计划开关在引擎里没有任何消费者——等于死键，与「计划决定跑什么」矛盾。
    _extreme_allowed = (agent_info is not None
                        or "extreme" in plan.analyses
                        or "anomaly" in plan.analyses)
    if plan.parameters.get("question_focus"):
        _extreme_allowed = "extreme" in plan.analyses
    extremes = anomaly.detect_extremes(clean, plan) if _extreme_allowed else []
    # 段上限截断会让「事件是否被覆盖」失真（D2 的 20→100 教训）。截断就必须说。
    _trunc = sorted({e["column"] for e in extremes if e.get("runs_truncated")})
    if _trunc:
        warnings.append(
            f"极端值段超过上限 {anomaly.EXTREME_MAX_RUNS} 被截断：{_trunc}；"
            "按时间窗口统计的覆盖类指标可能失真")

    # ---- 9c. 预测（仅天气；默认关闭） ----
    # 关闭时不进入分支，data 与报告逐位不变（F5）。重放时若记录里带 forecast，
    # 就重算一次，让重放比对覆盖这个字段。
    want_forecast = request.forecast or bool(
        replay_source is not None and "forecast" in (replay_source.get("data") or {}))
    forecast_res = None
    if want_forecast:
        if plan.scene_id != "weather":
            warnings.append("预测只支持天气场景，已跳过（未写入 data.forecast）")
        else:
            forecast_res = timer.run(
                "forecast", lambda: forecast_mod.build_forecast(
                    clean, plan, request.forecast_horizon))
            events[-1].summary = {"columns": len(forecast_res["columns"]),
                                  "period": forecast_res["period"],
                                  "horizon": forecast_res["horizon"]}
            bad = [c["column"] for c in forecast_res["columns"]
                   if c.get("status") != "ok"]
            if bad:
                warnings.append(f"以下列因样本不足未做预测：{bad}")

    # ---- 10. 未来数据泄漏检查（股票场景） ----
    leak: list[dict] = []
    if plan.scene_id == "stock":
        close_col = plan.parameters.get("close_column")
        leak = stock_scene.check_lookahead(clean.frame, close_col or "close")
        timer.run("check_lookahead", lambda: {"issues": len(leak)})
        if leak:
            return fail(ERR_LOOKAHEAD_VIOLATION,
                        "检测到未来数据泄漏，回测结果不予输出",
                        issues=leak,
                        hint="信号列与次日收益相关系数绝对值超过 0.80，不能使用未来信息构造信号")

    # ---- 11. 图表 ----
    executed_tools = None
    if agent_info is not None:
        executed_tools = set(agent_info.get("tools_run") or [])
    # 判据在结论之前跑：结论要引用命中的规则编号，报告要列同一批命中。
    scene_rules = rules_mod.rules_for(plan.scene_id)
    rule_hits, rule_skipped = rules_mod.evaluate_detailed(plan.scene_id, extra.rows)
    # 行业分组（#75）：财务场景且给了行业映射时，从已落盘的公司比率行汇总同行中位数。
    # 与 extra_metrics 里的中位数指标行同一函数、同一份行 → data.industry 与指标表不会各说各话。
    industry_block = None
    if plan.scene_id == "financial" and (plan.parameters or {}).get("industry_map"):
        industry_block = industry_mod.summarize(extra.rows, plan.parameters["industry_map"])
        if industry_block["unmapped_symbols"]:
            warnings.append(
                "行业映射缺少 %d 家公司：%s；这些公司不参与行业分组与同行中位数"
                % (len(industry_block["unmapped_symbols"]),
                   "、".join(industry_block["unmapped_symbols"][:8])
                   + ("…" if len(industry_block["unmapped_symbols"]) > 8 else "")))
    ctx = ScenarioContext(clean, plan, mtab, spectra, tests, anomalies, change_points, extra, qrep,
                          executed_tools=executed_tools, extremes=extremes,
                          forecast=forecast_res, conclusion_anomalies=conclusion_anomalies,
                          rule_hits=rule_hits, rule_skipped=rule_skipped)
    specs = adapter.figure_specs(plan)
    artifacts, fig_warnings = [], []
    fig_repairs: list[dict] = []
    # 「依校验结果改参重跑」：图表引用了数据里不存在的列（或整张图没产出）时，
    # 摘掉这些列再渲染一次。上限 MAX_RERUN，且修不动就停——不允许空转，
    # 也不允许顺手改阈值或删结论（那属于评估口径变更）。
    for _attempt in range(MAX_RERUN + 1):
        artifacts, fig_warnings = viz_mod.build_figures(ctx, specs, outdir)
        problems = verify_mod.figure_problems(specs, artifacts, clean.frame.columns)
        if not problems:
            break
        repaired, fixes = verify_mod.repair_figure_specs(specs, clean.frame.columns)
        if not fixes["changed"] or _attempt == MAX_RERUN:
            break
        specs = repaired
        fig_repairs.append({"attempt": _attempt + 1, **fixes})
        events.append(EventRecord(
            node="rerun_figures", started_at=datetime.now().isoformat(timespec="seconds"),
            elapsed_ms=0, status="succeeded",
            summary={"reason": "verify: 图表引用了不存在的列，去掉后重渲染", **fixes},
        ))
    if fig_repairs:
        dropped = {}
        for item in fig_repairs:
            dropped.update(item.get("dropped_columns") or {})
        warnings.append(
            "图表 spec 引用了数据中不存在的列，已自动摘除后重渲染："
            + "；".join(f"{k} 去掉 {v}" for k, v in dropped.items())
            + ("；整张图被删除：" + "、".join(
                sid for item in fig_repairs for sid in (item.get("dropped_specs") or []))
               if any(item.get("dropped_specs") for item in fig_repairs) else ""))
    warnings.extend(fig_warnings)
    timer.run("build_figures", lambda: {"artifacts": len(artifacts),
                                        "warnings": len(fig_warnings)})

    # ---- 12. 报告与结论 ----
    conclusions, evidences = adapter.conclusions(ctx)
    # 需求抽取放在结论之后：判定「答没答」必须看实际产出了什么，
    # 而不是计划里写了什么。纯规则，不调模型——同一问题每次得到同一份清单。
    if "factors" in plan.analyses:
        from .factors import factor_conclusions
        factor_claims, factor_evidence = factor_conclusions(ctx)
        conclusions.extend(factor_claims)
        evidences.extend(factor_evidence)
    need_answers, need_unmatched = needs_mod.analyze(
        request.question, plan.scene_id,
        conclusions=conclusions, tests=ctx.tests, analyses=plan.analyses,
        not_supported=plan.not_supported, quality=qrep, metrics=mtab.rows,
        scenario_metrics=extra.rows, executed_tools=ctx.executed_tools)
    clean_art = report_mod.write_clean_csv(ctx, outdir)
    artifacts.append(clean_art)
    # A4：指标表单独导出，供人工复算（报告里只放前 N 行）
    artifacts.extend(report_mod.write_metrics_csv(mtab.rows, extra.rows, outdir))
    dataset_info = {
        "task_id": TASK_ID,
        "run_id": run_id,
        "created_at": result.created_at,
        "input_path": request.input_path,
        "file_hash": raw.file_hash,
        "row_count": raw.row_count,
        "scene_id": plan.scene_id,
        "question": request.question,
        "seed": request.seed,
        "mode": effective_mode,
        "mode_requested": requested_mode,
    }
    # 数据说明：给了才写，没给时 datasets[0] 的字段集合与改动前完全一致。
    if request.dataset_note:
        dataset_info["dataset_note"] = request.dataset_note
    # 天气联网检索（--web-search）：只在显式开启且场景为天气时出现。
    if web_block is not None:
        dataset_info["weather_web"] = web_block
    # 行业分组（#75）：给了映射才有这两个键；不给时报告与数据集字段集不变。
    if industry_block is not None:
        dataset_info["industry"] = industry_block
        dataset_info["industry_map_path"] = request.industry_map_path
    # 只在开启预测时才写这两个键：关闭时 datasets[0] 的字段集合保持不变（F5）
    if forecast_res is not None:
        dataset_info["forecast"] = True
        dataset_info["forecast_horizon"] = forecast_res["horizon"]
    # 显式覆盖分析项（--analyses）：只在用了才写，复现脚本据此带参；没给时字段集不变。
    if request.analyses:
        dataset_info["analyses_override"] = list(request.analyses)
    # 探索性分析：默认关闭。放在固定结论之后、报告之前，产出单独落盘，
    # 不参与 22 项指标——同输入两次可能得到不同代码，混进基线会失真。
    explore_res = None
    if request.explore:
        try:
            explore_res = explore_mod.run_explore(clean.frame, request.question, outdir)
        except Exception as exc:          # noqa: BLE001  探索失败不能拖垮主流程
            explore_res = {
                "status": "failed", "question": request.question,
                "error": {"code": "EXPLORE_INTERNAL",
                          "message": f"{type(exc).__name__}: {exc}"},
            }
        if explore_res.get("status") != "ok":
            detail = (explore_res.get("error") or {}).get("message", "")
            warnings.append(f"探索性分析未产出：{detail}")
    # 结论复核：只读，不改结论也不改数值。放在报告之前，报告里那一节就是它的渲染结果。
    review_block = review_mod.run_review(
        conclusions, evidences,
        metrics=list(mtab.rows) + list(extra.rows), artifacts=artifacts,
        # 报告与复现脚本在本步之后才生成，但它们的 ID 是固定的。
        known_future_artifacts=("art_report_md", "art_script"))
    if review_block["errors"]:
        # 复核不改结果，但错误必须出现在告警里——否则它只躺在第 9 节表格里没人看。
        warnings.append(f"结论复核发现 {review_block['errors']} 条错误"
                        "（结论与引用的证据不一致，见报告第 9 节）")

    rep_art = report_mod.render_report(ctx, artifacts, conclusions, evidences, qrep, profile,
                                       dataset_info, outdir, warnings, agent=agent_info,
                                       explore=explore_res, need_answers=need_answers,
                                       need_unmatched=need_unmatched, review=review_block)
    # 复现脚本要能复现「同一套计划」：rule 原样写；llm 与 cache 都归到 llm
    # （cache 是 LLM 路径的计划缓存）；replay 无法独立复现，不写。
    _ps = plan.plan_source or "rule"
    repro_planner = "rule" if _ps == "rule" else ("llm" if _ps in ("llm", "cache") else None)
    script_art = report_mod.write_repro_script(dataset_info, outdir, planner=repro_planner)
    artifacts.extend([rep_art, script_art])
    timer.run("render_report", lambda: {"conclusions": len(conclusions), "evidence": len(evidences)})

    # ---- 13. 校验：证据 / 图表字段 / 结论数值 ----
    # 前两条是硬判定（error），第三条只做抽查线索（advisory）——结论里的派生值
    # 在 result.json 里没有同名记录，按硬判定处理会把正常运行全部判死。
    issues = (verify_mod.check_no_evidence(conclusions)
              + verify_mod.figure_problems(specs, artifacts, clean.frame.columns))
    # 证据引用的目标视图：`data_refs` 指向这里。先按落盘结构构造一份，
    # 校验就能在写盘前解析引用；落盘时直接展开，避免两处各写一遍。
    evidence_view = {
        "profile": profile.model_dump(mode="json"),
        "quality": qrep.model_dump(mode="json"),
        "plan": plan.model_dump(mode="json"),
        "clean": {
            "rows": len(clean.frame),
            "operations": clean.operations,
            "imputed_cells": clean.imputed_cells,
            "dropped_rows": clean.dropped_rows,
            "unit_conversions": clean.unit_conversions,
        },
        "metrics": [r.model_dump(mode="json") for r in mtab.rows],
        "scenario_metrics": [r.model_dump(mode="json") for r in extra.rows],
        "spectrum": [s.model_dump(mode="json") for s in spectra],
        "tests": [t.model_dump(mode="json") for t in tests],
        "anomalies": [a.model_dump(mode="json") for a in anomalies],
        # 结论级（收敛后）与全量候选分开落盘：评估与报告各读各的，避免口径串台。
        "conclusion_anomalies": [a.model_dump(mode="json") for a in conclusion_anomalies],
        "conclusion_top_k": top_k,
        # 首屏的依据：每个需求项的原文子句、状态与结论编号。报告里那节是它的渲染结果。
        "needs": [a.as_dict() for a in need_answers],
        "needs_unmatched": list(need_unmatched),
        # 判据：只落「跑了哪些规则 + 命中了什么」，规则定义本身在 rules.py。
        # 该场景没有判据时不写这两个键——天气/股票的结果与改动前逐字节一致。
        **({"rules": {"version": rules_mod.REGISTRY_VERSION,
                      "evaluated": [r.rule_id for r in scene_rules],
                      "disabled": [r.rule_id for r in rules_mod.rules_for(
                          plan.scene_id, include_disabled=True) if not r.enabled],
                      "skipped": rule_skipped,
                      "hits": len(rule_hits)},
            "rule_hits": [h.as_dict() for h in rule_hits]}
           if scene_rules else {}),
        "change_points": [c.model_dump(mode="json") for c in change_points],
        "extremes": extremes,
        "lookahead": leak,
        # 行业分组（#75）：只在财务场景且给了行业映射时出现，其余场景不新增键。
        **({"industry": industry_block} if industry_block is not None else {}),
        # 股票场景把泄漏判据一起落盘：结论里写「低于 0.80」，这个 0.80 必须有出处。
        # 只在 stock 场景出现，避免给天气结果平白加一个从未用到的键。
        **({"lookahead_threshold": stock_scene.LOOKAHEAD_CORR_THRESHOLD}
           if plan.scene_id == "stock" else {}),
    }
    if request.strict_verify:
        # 只在显式开启时做：结论里的派生值（差值/占比/周期倒数）在 result.json
        # 里没有同名记录，默认跑会把正常结果刷成一堆提示。
        pool = verify_mod.numeric_pool(
            [mtab, *spectra, *tests, *anomalies, *change_points, extremes, qrep])
        metric_values = {r.metric_id: r.value
                         for r in list(mtab.rows) + list(extra.rows)
                         if r.value is not None}
        issues += verify_mod.check_conclusion_numbers(
            conclusions, evidences, pool, data=evidence_view,
            metric_values=metric_values)
    no_evidence = [i.payload.get("ids", []) for i in issues if i.kind == "no_evidence"]
    errors = [i for i in issues if i.severity == "error"]
    for issue in errors:
        warnings.append(issue.detail)
    summary = {"no_evidence_conclusions": len(no_evidence)}
    if errors or fig_repairs:
        summary.update({"errors": len(errors), "figure_reruns": len(fig_repairs)})
    if request.strict_verify:
        summary["advisory"] = len(issues) - len(errors)
    timer.run("verify", lambda: summary)
    verify_block = None
    if issues or fig_repairs or request.strict_verify:
        # strict 模式即使一条问题都没有也落 coverage——否则「0 问题」和「没检查」
        # 在 result.json 里长得一样。
        verify_block = {
            "passed": not errors,
            "errors": len(errors),
            "advisory": len(issues) - len(errors),
            "issues": [i.to_dict() for i in issues],
            "reruns": fig_repairs,
            "evidence_coverage": verify_mod.evidence_coverage(conclusions, evidences),
            "policy": "只允许调整图表 spec；不改阈值、不删结论",
        }

    result.status = "succeeded"
    data = {
        **evidence_view,
        **({"forecast": forecast_res} if forecast_res is not None else {}),
        **({"weather_web": web_block} if web_block is not None else {}),
        **({"verify": verify_block} if verify_block else {}),
        **({"explore": [explore_res]} if explore_res is not None else {}),
        "review": review_block,
    }
    if agent_info is not None and replay_source is not None:
        recorded = {k: v for k, v in replay_source["data"].items() if k != "agent"}
        diffs = replay_mod.diff_paths(recorded, data)
        source_hash = replay_source.get("trajectory_sha256")
        replay_hash = agent_info["trajectory_sha256"]
        trajectory_match = (source_hash == replay_hash) if source_hash else None
        data_match = not diffs
        match = data_match and trajectory_match is not False
        agent_info["replay"] = {
            "source": replay_source["path"],
            "source_hash": source_hash,
            "replay_hash": replay_hash,
            "trajectory_match": trajectory_match,
            "data_match": data_match,
            "match": match,
            "mismatches": diffs[:10],
        }
        if not match:
            data["agent"] = agent_info
            result.data = data
            return fail(
                ERR_REPLAY_MISMATCH,
                "重放结果与原运行不一致，可复现性未通过",
                source=replay_source["path"],
                trajectory_match=trajectory_match,
                mismatches=diffs[:10],
                hint="先检查工具是否引入了随机源或未固定时间戳，再重新采集轨迹",
            )
    if agent_info is not None:
        data["agent"] = agent_info
    result.data = data
    result.evidence = evidences
    result.datasets = [dataset_info]
    result.artifacts = artifacts
    result.warnings = warnings
    result.events = events
    result.conclusions = conclusions

    from .html_report import render_html_report
    artifacts.append(render_html_report(result,outdir))

    # 落盘
    os.makedirs(outdir, exist_ok=True)
    out_json = os.path.join(outdir, "result.json")
    # 先补哈希再写 result.json：写出去的文件里 sha1 必须已经有值，
    # 否则外部拿到报告却无法核对「是不是这一次跑的产物」。
    io_loaders.fill_artifact_sha1(artifacts)
    with open(out_json, "w", encoding="utf-8") as f:
        f.write(result.model_dump_json(indent=2))
    result.artifacts.append(
        Artifact(artifact_id="art_result_json", kind="table_csv", path=out_json,
                 title="结构化结果", fields=["all"],
                 # result.json 落盘后才能算自己的哈希；它也不可能把自己的哈希写进自己
                 sha1=io_loaders.sha1_of_file(out_json))
    )
    if verbose:
        print(f"完成：run_id={run_id}  场景={plan.scene_id}  置信度={plan.scene_confidence}")
        print(f"产物目录：{os.path.abspath(outdir)}")
    return result
