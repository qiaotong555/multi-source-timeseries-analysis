# -*- coding: utf-8 -*-
"""数据契约：所有输入、输出、错误和证据均通过 Pydantic 校验。

字段命名与取值见 doc/接口与字段.md；已发布字段不得直接改名。
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

# ---------------- 常量 ----------------
TASK_ID = "multi_source_timeseries_analysis"
CAPABILITY_ID = "science.multi_source_timeseries_analysis"
MAX_RERUN = 2
MAX_TOOL_CALLS = 64
NODE_TIMEOUT_SEC = 120
DEFAULT_SEED = 20260927
SCENE_CONFIDENCE_THRESHOLD = 0.34
SUPPORTED_FORMATS = (".csv", ".xlsx", ".xls", ".parquet", ".npy", ".mat", ".h5", ".hdf5")

Status = Literal[
    "queued", "running", "waiting_for_input", "cancel_requested",
    "succeeded", "failed", "cancelled",
]
SceneId = Literal["weather", "stock", "financial", "csi", "lottery"]

ERR_DATA_LOAD_FAILED = "DATA_LOAD_FAILED"
ERR_TIME_AXIS_NOT_FOUND = "TIME_AXIS_NOT_FOUND"
ERR_EMPTY_NUMERIC_COLUMN = "EMPTY_NUMERIC_COLUMN"
ERR_SCENE_NOT_DETECTED = "SCENE_NOT_DETECTED"
ERR_SAMPLING_TOO_COARSE = "SAMPLING_TOO_COARSE"
ERR_LOOKAHEAD_VIOLATION = "LOOKAHEAD_VIOLATION"
ERR_NODE_TIMEOUT = "NODE_TIMEOUT"
ERR_DATASET_TOO_LARGE = "DATASET_TOO_LARGE"
ERR_INTERNAL_ERROR = "INTERNAL_ERROR"
# 用户主动取消：与超时、失败区分开。API 层据此把状态置为 `cancelled`，
# 而不是 `failed`——「我不想要了」和「它出错了」不是一回事。
ERR_CANCELLED = "CANCELLED"
# Agent 模式专用错误。分开定义而不是都塞进 INTERNAL_ERROR：
# 调用方需要区分「环境没配好」「场景不支持」「模型什么都没做」这三种可操作信息。
ERR_AGENT_UNAVAILABLE = "AGENT_UNAVAILABLE"
ERR_AGENT_SCENE_UNSUPPORTED = "AGENT_SCENE_UNSUPPORTED"
ERR_AGENT_NO_RESULT = "AGENT_NO_RESULT"
# 重放专用：源文件不可用，或重放结果与原轨迹不一致
ERR_REPLAY_INVALID = "REPLAY_INVALID"
ERR_REPLAY_MISMATCH = "REPLAY_MISMATCH"
# E2：价目表缺失或非法。不静默按 0 计价，必须让调用方看到。
ERR_PRICE_TABLE = "PRICE_TABLE_INVALID"


class MtsaModel(BaseModel):
    """允许承载 DataFrame 等任意类型的基类配置。"""
    model_config = ConfigDict(arbitrary_types_allowed=True)


# ---------------- 错误 ----------------
class ErrorDetail(MtsaModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


# ---------------- 请求 ----------------
class AnalysisRequest(MtsaModel):
    request_id: str
    input_path: str
    question: str
    scene_id: Optional[SceneId] = None
    time_column: Optional[str] = None
    value_columns: Optional[list[str]] = None
    group_column: Optional[str] = None
    unit: Optional[str] = None
    sampling_interval: Optional[str] = None
    # 数据说明（来源、采集方式、已知缺陷……）。**原样记录，不参与任何计算**，
    # 只写进 `datasets[0].dataset_note` 与报告第 1 节。给调用方一个地方交代
    # 「这份数据是怎么来的」，避免说明只活在提问里、下一手无从追溯。
    dataset_note: Optional[str] = None
    # 行业映射 JSON（仅 financial 场景，#75）：按 SIC 分组、算样本内同行中位数。
    # 组内公司数 ≥20 且该比率有效值 ≥20 才给中位数；schema 见 industry.load_industry_map。
    industry_map_path: Optional[str] = None
    # 覆盖场景适配器给出的计划参数（如 anomaly_threshold）。键必须是计划中已存在的参数，
    # 未知键直接报错——静默忽略会让「调参」变成假象。
    param_overrides: dict[str, Any] = Field(default_factory=dict)
    # 显式覆盖计划的分析项（按给定顺序去重；优先级高于关键词裁剪与模型计划）。
    # 只接受 planner.TOOL_SPECS 内、且不在场景 not_supported 里的名字；未知项 / 不支持项 /
    # 空列表一律失败（reason=invalid_analyses），不静默忽略；与 replay 互斥。
    analyses: Optional[list[str]] = None
    seed: int = DEFAULT_SEED
    output_dir: Optional[str] = None
    # 运行模式。Agent 支持天气与股票场景（见 agent_runtime.AGENT_SCENES）；
    # pipeline 是默认值，保持既有行为不变。
    mode: Literal["pipeline", "agent", "auto"] = "pipeline"
    # 显式开启模型编写代码的分析闭环；与原有工具调度模式分开。
    code_agent: bool = False
    # 由服务端从已保存报告构建，普通提交接口不接收该字段。
    parent_report: Optional[dict[str, Any]] = None
    # 计划器（决定"分析哪些项、哪些目标列"）。与 mode 不是同一个开关：
    #   None（默认）= 跟随环境变量 MTSA_PLANNER（其缺省为 auto）；
    #   "auto"      = 配了模型就用模型出计划，没配就用规则；
    #   "rule"      = 固定规则计划（12 项），与评估口径一致；
    #   "llm"       = 强制模型；配置不全时回退规则并在 warnings 里说明。
    # 请求里给了值就以请求为准——这样 API/CLI 调用方不必改服务端环境变量。
    planner: Optional[Literal["auto", "rule", "llm"]] = None
    # Agent 最大决策步数。默认 8，足以覆盖 5 个工具并留出纠错余量。
    agent_max_steps: int = 8
    # 范围下限模式（T2.11）。guided：关键词下限 + 达标前不得结束 + 最多 1 步扩展；
    # free：范围完全由模型判断（T2.2 原始行为，步数会波动）。
    agent_scope: Literal["guided", "free"] = "guided"
    # 下限之外允许追加的步数，仅 guided 生效。
    agent_max_extra_steps: int = 1
    # Agent 累计 token 上限（0 = 不限制）。只约束模型调用，不约束工具执行。
    # E2 成本语义：价目表路径（也可用环境变量 MTSA_PRICE_TABLE）。
    # 未配置时不做金额换算；配置了但读不到会直接失败，不静默跳过。
    price_table: Optional[str] = None
    # 金额预算上限，币种与价目表 currency 一致（本项目手填表为 CNY）。
    # 语义是「跑完再标记」：超支不中止运行，只写进 warnings 与报告。
    max_cost: Optional[float] = None
    # 校验严格度：默认只报硬错误（缺证据、图表字段缺失）。
    # 打开后额外做「结论数值 vs 已落盘指标」的抽查，结果进 data.verify.advisory。
    strict_verify: bool = False
    agent_max_tokens: int = 0
    # 专项裁剪：按问题关键词把天气/股票分析限制到目标列与分析项（见 doc/专项问题分析.md）。
    # 默认关闭：既有的 22 项规则评估与冒烟用例都按完整规则计划标定，开启会改变这些口径。
    question_focus: bool = False
    # 天气场景联网检索：按问题搜索外部资料，抽取候选因素并与上传数据字段对齐；
    # 只作为候选假设/背景参考，数值结论仍由本地数据计算。默认关闭以保持既有评估口径。
    web_search: bool | None = None
    # 预测（F）：默认关闭，避免改变既有报告；开启后附带 walk-forward 回测。
    forecast: bool = False
    # 探索性分析：默认关闭。开启后由模型写一段受控代码（落盘、静态校验、隔离执行、
    # 二次复算），产出与固定流水线分开，不进 22 项指标。见 `explore.py`。
    explore: bool = False
    forecast_horizon: Optional[int] = None
    # 从一次 agent 运行的 result.json 重放；设置后不调用模型，按记录顺序重跑工具。
    replay_from: Optional[str] = None


# ---------------- 导入与摘要 ----------------
class DatasetSpec(MtsaModel):
    path: str
    format: str
    time_column: Optional[str] = None
    value_columns: Optional[list[str]] = None
    group_column: Optional[str] = None
    unit: Optional[str] = None
    sampling_interval: Optional[str] = None


class RawDataset(MtsaModel):
    frame: pd.DataFrame
    spec: DatasetSpec
    file_hash: str
    row_count: int
    column_dtypes: dict[str, str]


class TimeAxisInfo(MtsaModel):
    column: str
    parse_ratio: float
    start: Optional[str] = None
    end: Optional[str] = None
    is_monotonic: bool
    median_interval_seconds: Optional[float] = None
    duplicated_count: int = 0
    out_of_order_count: int = 0


class SamplingInfo(MtsaModel):
    inferred_freq: Optional[str] = None
    interval_stable: bool
    gap_count: int = 0
    gaps: list[dict[str, Any]] = Field(default_factory=list)


class DatasetProfile(MtsaModel):
    time_axis: Optional[TimeAxisInfo] = None
    numeric_columns: list[str] = Field(default_factory=list)
    categorical_columns: list[str] = Field(default_factory=list)
    group_columns: list[str] = Field(default_factory=list)
    # 真正标识「一个观测对象」的列：多实体长表里常需要多列组合才有唯一性
    # （CSI 的 antenna×subcarrier、彩票的 region×position）。单列足够时就是该列本身；
    # 质量检查、缺口检测、重复判定都按 (实体, 时间) 口径，不能用 group_columns[0] 代替。
    entity_columns: list[str] = Field(default_factory=list)
    sampling: SamplingInfo = Field(default_factory=SamplingInfo)
    row_count: int
    column_count: int


# ---------------- 质量 ----------------
class QualityIssue(MtsaModel):
    code: str
    severity: Literal["error", "warn", "info"]
    column: Optional[str] = None
    group: Optional[str] = None       # 问题所属的分组取值（如站点），多实体数据必填
    row_label: Optional[int] = None   # 触发位置对应的原始行标签，供清洗阶段定位
    start: Optional[str] = None
    end: Optional[str] = None
    count: int = 0
    detail: str = ""
    # 可定位区间：连续段 [{start, end, count}]，按时间排序；多实体时每段额外带 group。
    # 最多保留 MAX_ISSUE_RUNS 段，截断前总段数见 run_count。
    runs: list[dict[str, Any]] = Field(default_factory=list)
    run_count: int = 0
    runs_truncated: bool = False


class QualityReport(MtsaModel):
    issues: list[QualityIssue] = Field(default_factory=list)
    missing_ratio: dict[str, float] = Field(default_factory=dict)
    duplicate_timestamps: int = 0
    # 多实体数据按 (实体, 时间) 判重后的分组计数；空表示无重复或无分组
    duplicate_by_group: dict[str, int] = Field(default_factory=dict)
    out_of_order: int = 0
    gap_count: int = 0
    anomaly_candidate_count: int = 0
    # 判「候选异常」用的稳健 Z 阈值。写进报告是为了让结论里的 5.0 有出处：
    # 它来自 quality.ROBUST_Z_THRESHOLD 这个常量，不落在任何指标行里。
    robust_z_threshold: float = 5.0
    as_of: str = ""


# ---------------- 清洗 ----------------
class CleanDataset(MtsaModel):
    frame: pd.DataFrame
    operations: list[dict[str, Any]] = Field(default_factory=list)
    dropped_rows: int = 0
    imputed_cells: int = 0
    # 被插值填补的采样点：这些点的值来自填补而非观测，不能作为异常点判定依据。
    # 注意这是**行级并集**：任一行只要有任一列被插补就会计入。
    imputed_index: list[str] = Field(default_factory=list)
    # 逐列的插补位置（列名 → 时间戳列表）。行级并集会把「别列的缺失」算到这一列头上：
    # R17 上 61098 行里有 4930+ 个时间戳被别的列连坐，导致 75% 的阵风 p99 观测被误剔除。
    imputed_columns: dict[str, list[str]] = Field(default_factory=dict)
    unit_conversions: list[dict[str, Any]] = Field(default_factory=list)


# ---------------- 分析计划 ----------------
class AnalysisPlan(MtsaModel):
    scene_id: SceneId
    scene_confidence: float
    question: str
    target_columns: list[str]
    group_column: Optional[str] = None
    resample_rule: Optional[str] = None
    analyses: list[str] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)
    not_supported: list[str] = Field(default_factory=list)
    # 计划从哪来：rule（适配器规则）/ llm（模型生成）/ cache（命中缓存）/ mock（测试桩）
    plan_source: str = "rule"
    planner_version: str = "v1"


# ---------------- 结果 ----------------
class MetricRow(MtsaModel):
    metric_id: str
    name: str
    column: str
    group: Optional[str] = None
    value: Optional[float] = None
    unit: Optional[str] = None
    window: Optional[str] = None
    method: str
    formula: str
    # 同比基准（W4）。只有财务比率填这组字段，其余场景保持 None。
    # 基准是**同一公式用截至 t−4 季的数据重算**，不是行业中位数——
    # 本项目没有同业数据，写成「行业对比」是假话。
    baseline: Optional[float] = None
    baseline_note: Optional[str] = None
    direction: Optional[str] = None          # higher_better / lower_better
    beats_baseline: Optional[bool] = None    # 仅表示方向，不表示幅度显著
    baseline_delta: Optional[float] = None   # value − baseline，单位与 value 相同


class MetricTable(MtsaModel):
    rows: list[MetricRow] = Field(default_factory=list)
    generated_by: str
    code_ref: str


class SpectrumResult(MtsaModel):
    column: str
    sampling_rate_hz: Optional[float] = None
    freqs: list[float] = Field(default_factory=list)
    power: list[float] = Field(default_factory=list)
    dominant_freq: Optional[float] = None
    dominant_period: Optional[str] = None
    # 与 `dominant_period` 同源同精度的数值与单位：文本给人看，这两个给证据链核对
    # （结论写「周期 23.27 小时」，`data.spectrum[i].dominant_period_value` 就是 23.27）。
    dominant_period_value: Optional[float] = None
    dominant_period_unit: Optional[str] = None
    band_power: dict[str, float] = Field(default_factory=dict)
    method: str = "welch"


class TestResultRow(MtsaModel):
    test_id: str
    name: str
    column: str
    statistic: Optional[float] = None
    p_value: Optional[float] = None
    critical_value: Optional[float] = None
    reject_null: Optional[bool] = None
    conclusion: str
    assumptions: str = ""
    # 多重检验校正（改进 #63）。family 是同一次运行里同一类检验的标识，
    # family_size 是这一族的总数；两者与 p_adjusted 一起写进报告，
    # 读者能看出「这次一共比了几次、门槛被收紧到多少」。
    family: str = ""
    family_size: Optional[int] = None
    p_adjusted: Optional[float] = None
    # 校正后是否仍落在拒绝域。`None` 表示无法判定（p 缺失或检验跳过）。
    significant: Optional[bool] = None
    # 原始 p 显著、校正后不显著：结论只能写「证据不足」，不能宣称发现。
    abstain_reason: str = ""
    # p 值被检验分辨率截断（KPSS 只输出 0.01–0.10）。这类 p 是区间而不是点值，
    # 乘族大小会得到假的高值，因此不参与 Holm，按统计量与临界值判定。
    p_censored: bool = False
    correction_note: str = ""


class AnomalyPoint(MtsaModel):
    timestamp: str
    index: int
    column: str
    value: float
    score: float
    method: str


class ChangePoint(MtsaModel):
    timestamp: str
    index: int
    column: str
    kind: Literal["mean", "variance", "unit"]
    statistic: float
    before: Optional[float] = None
    after: Optional[float] = None
    confidence: str = "medium"
    # 判定所用的局部窗口（采样点数）。切点定位的不确定度约为 ±window/2，
    # 报告要据此说明「时间戳不是精确时刻」——不加这个字段时，
    # 用户会把 `2024-02-14 15:00:00` 当成突变发生的准确时间（实测偏 9 小时）。
    window: Optional[int] = None


class Artifact(MtsaModel):
    artifact_id: str
    kind: Literal["figure_static", "figure_interactive", "table_csv", "report_md", "report_html", "script"]
    path: str
    title: str
    fields: list[str] = Field(default_factory=list)
    sha1: str = ""


class Evidence(MtsaModel):
    evidence_id: str
    claim: str
    metric_ids: list[str] = Field(default_factory=list)
    artifact_ids: list[str] = Field(default_factory=list)
    # 非指标类证据的定位：指向 `result.data` 里的具体节点，如
    # `data.spectrum[0].dominant_period`、`data.quality.issues[3].count`。
    # 周期、极值、异常点、变化点这些数字不在指标表里（指标表只放可跨场景复用的
    # 统计量），过去只能给空 metric_ids——于是 `verify` 的数值抽查直接跳过它们。
    # 有了 refs，结论里的每个数都能回到一个可复算的节点。
    data_refs: list[str] = Field(default_factory=list)
    code_ref: str
    caveat: str = ""


class Conclusion(MtsaModel):
    conclusion_id: str
    category: str
    text: str
    evidence_ids: list[str] = Field(default_factory=list)
    limitations: str = ""
    # `supported`：证据足以支撑这句话；`abstain`：证据不足，明确不作判定。
    # 与「结论为阴性」不同——abstain 是「不知道」，不是「没有」。
    support: Literal["supported", "abstain"] = "supported"
    support_reason: str = ""


class EventRecord(MtsaModel):
    node: str
    started_at: str
    elapsed_ms: int
    status: Literal["succeeded", "failed", "skipped"]
    summary: dict[str, Any] = Field(default_factory=dict)


class AnalysisResult(MtsaModel):
    request_id: str
    task_id: str = TASK_ID
    run_id: str
    status: Status
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    data: dict[str, Any] = Field(default_factory=dict)
    evidence: list[Evidence] = Field(default_factory=list)
    datasets: list[dict[str, Any]] = Field(default_factory=list)
    artifacts: list[Artifact] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    events: list[EventRecord] = Field(default_factory=list)
    error: Optional[ErrorDetail] = None
    conclusions: list[Conclusion] = Field(default_factory=list)
