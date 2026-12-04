# GitHub 对标调研（2026-12-04）

> 目的：为四条改进方向（财务报表场景、更多分析、报告更针对性、参考相似项目）找可借鉴的设计，
> 并明确哪些**不能**照搬。星标数为调研当日 GitHub API 返回值，会随时间变化。

## 1. 方法与范围

- 检索：GitHub 仓库搜索，按 star 排序；关键词覆盖
  `time series agent llm`、`financial analysis agent`、`SEC filings 10-K analysis`、
  `automated exploratory data analysis llm`、`data analysis agent report generation`、
  `automated data science agent tabular`，以及 `TradingAgents`、`data-formulator`、`pandas-ai` 等按名检索。
- 精读：对 6 个项目读了 README 并提取架构、输出结构、评估方式；其余只做定位判断。
- 筛选标准：**是否能落到本项目的三个约束上**——数值必须由代码计算、结论必须可追溯、同输入必须可复现。

## 2. 三个梯队

| 项目 | 星标 | 定位 | 与本项目的关系 |
| --- | --- | --- | --- |
| [TradingAgents](https://github.com/TauricResearch/TradingAgents) | 124,729 | 终端式金融研究 Agent，主 Agent + 四类专家 Agent + 技能库 | 报告里**每个数字标注来源**、**计划先行**，可直接借 |
| [pandas-ai](https://github.com/sinaptik-ai/pandas-ai) | 23,977 | 自然语言转代码做数据分析 | 反面参照：每次生成代码，结果不可复现 |
| [data-formulator](https://github.com/microsoft/data-formulator) | 17,751 | 交互式 AI 可视化分析 | 强在探索，弱在结论与证据，不适用于本项目的交付形态 |
| [DATAGEN](https://github.com/zi-yue-1129/DATAGEN) | 1,822 | 多智能体研究助手：假设→分析→报告→质量复核 | 借「假设先行 + 质量复核 + 过程记录」 |
| [OpenBB agents](https://github.com/OpenBB-finance/agents-for-openbb) | 416 | 金融数据平台的 Agent 扩展（已归档） | 数据标准化思路，代码不宜直接借 |
| [TimeCopilot](https://github.com/TimeCopilot/timecopilot) | 644 | LLM + 时序基础模型的预测 Agent | 借**输出字段设计**，不借模型层 |
| [microsoft/finnts](https://github.com/microsoft/finnts) | 283 | 财务时序预测框架 | 借分层口径与财务回测，不借 R 实现 |
| [AD-AGENT](https://github.com/USC-FORTIS/AD-AGENT) | 104 | 多智能体异常检测：选择器/资料/生成/审查/评估 | 借**角色分离**，不借代码生成 |
| [financial-risk-agent](https://github.com/siqiwang0712-commits/financial-risk-agent) | 71 | 财报风险分析：确定性计算 + 受约束 LLM + 版本化规则 + 证据链 | **与本项目哲学最接近**，规则与保证门可直接借 |
| [fibooks](https://github.com/TimoKats/fibooks) | 59 | 三大报表与比率库（已归档） | 借比率分类与报表标准化 |

结论：**"LLM + 结构化财报 + 时序"这个交叉点上没有高星标准答案。** 星标最高的是交易决策类，
不是分析报告类；真正能落到本项目约束上的，是 71 星的 FinRisk 和 644 星的 TimeCopilot。

## 3. 五个可借鉴的具体设计

### 3.1 逐句来源标注（TradingAgents）

它的输出里每个数字都带来源标记，末尾附编号来源列表。本项目已有 `Evidence`，但报告正文里的
数字与证据条目是**分开**的——读者要跳到第 9 节才能对上。

**可做**：结论正文里的关键数字加 `[E3]` 标记，第 9 节按编号列出。纯展示层，不改指标。

### 3.2 规则注册表（FinRisk）

它有 68 条版本化规则（43 启用、25 显式禁用），每条有稳定 ID、类别、严重度、显式条件与有界效应；
禁用规则进注册表并写明原因。本项目现在把判据写在代码里（如 `MIN_SNR=3`、`anomaly_threshold`），
能找到，但没有"规则清单"这一层。

**可做**：新增 `rules/` 注册表，先覆盖财务场景的红旗规则（应收增速高于收入增速、OCF/净利润低于 0.8、
毛利率连续三季下滑等），每条给 ID 与阈值。报告引用规则 ID，评估按 ID 统计命中率。

### 3.3 保证门与 ABSTAIN（FinRisk）

它把"分数"与"保证"分开：`risk_score`、`assurance`、`final_decision` 是不同字段，
证据不足时输出 `ABSTAIN`，而不是给一个弱结论。本项目有 `caveat`，但没有"拒绝判定"这个状态。

**可做**：结论增加 `support` 字段：`supported` / `partial` / `abstain`。样本量不足、检验前提不成立、
多方法结论冲突时置 `abstain`，报告里写"无法判定"而不是硬写一句。

### 3.4 假设先行 + 质量复核（DATAGEN / AD-AGENT）

DATAGEN 的流程是「生成假设 → 人选 → 分析/可视化 → 报告 → 质量复核 → 修订」，并有一个记录全过程的
note agent；AD-AGENT 把审查与评估拆成独立角色。本项目现在是「计划 → 执行 → 校验数值」，
缺一个**对推理本身的复核**。

**可做**：报告生成前加一遍确定性复核：结论与检验方向是否一致、异常条数与表格行数是否一致、
需求是否逐条被回答。失败项写进"复核未通过"清单，不静默通过。

### 3.5 输出字段：基线对比与选择理由（TimeCopilot）

它的返回对象固定包含 `is_better_than_seasonal_naive`、`reason_for_selection`、
`cross_validation_results`。本项目有 MASE，但"是否优于朴素基线"不是一个字段。

**可做**：预测结果增加 `beats_baseline`；方法选择（窗口、阈值、模型）增加 `reason` 字段。
财务场景同理：每个比率给出"与上年同期/行业中位数"的对比结论，而不是只报数值。

### 3.6 受控代码生成：可以借，但要换形态

参考项目的代码生成不是"让模型随手写一段"，而是**把生成的脚本当作可重放的记录**：

- data-formulator 的 **Data Thread** 把每一步提问、转换、图表连成一条可回溯的链，可以从任一步分叉；
- pandas-ai 提供 **DockerSandbox**，生成的代码在容器里执行，README 明确把它作为安全边界。

本项目可以借这两点，但必须满足四个条件，否则会破坏"同输入可复现"：

1. **脚本落盘**：生成的代码原样保存为 `explore/xxx.py`，连同输入 sha1、Python/依赖版本、随机种子；
2. **静态闸门**：AST 校验，只允许 `pandas/numpy/scipy.stats/math/datetime`，禁止 `open/exec/eval/__import__/subprocess/os/socket` 与双下划线属性；
3. **隔离执行**：子进程 + 独立临时目录 + 20 秒超时；有 Docker 时用 `--network none --memory 512m`，没有则明确标注"进程级隔离，非安全边界"；
4. **独立复算**：同一脚本跑两次，数值输出必须逐字节一致才允许进报告；不一致则拒绝并记录原因。

产物是一段**探索性分析**，与固定流水线分开：不进 22 项指标、不参与跨运行比较，报告里单独一节并标注"脚本可重放，但非默认路径"。

## 4. 两个明确不借鉴

| 做法 | 出处 | 不借鉴的理由 |
| --- | --- | --- |
| 不落盘、不复算的代码生成 | pandas-ai 的默认用法、DATAGEN | 同输入两次运行可能得到不同代码与不同数字，直接破坏本项目的可复现与证据链；若借，必须按 §3.6 的四个条件改造 |
| 时序基础模型预测 | TimeCopilot、Nixtla | 依赖外部 API/算力，且换模型即换源，与现有 22 项指标不可比 |
| 多智能体辩论决策 | TradingAgents | 成本与延迟高；本项目单 Agent 在 13 个用例里已有 10 次触到步数预算，再加角色只会更早截断 |

## 5. 与本项目现状的差距

| 能力 | 现状 | 参考 | 差距 |
| --- | --- | --- | --- |
| 结论证据 | 四层证据、可定位率 | TradingAgents 逐句标注 | 正文数字与证据条目未内联 |
| 判据管理 | 常量散在代码里 | FinRisk 规则注册表 | 无 ID、无启用/禁用清单 |
| 判定状态 | 有结论、有 caveat | FinRisk ABSTAIN | 缺"证据不足，拒绝判定" |
| 复核 | 数值校验 | DATAGEN 质量复核 | 无推理一致性检查 |
| 基线对比 | 有 MASE | TimeCopilot 字段化 | 未作为显式字段输出 |
| 财务分析 | 无 | fibooks / finnts | 报表标准化与比率字典需新建 |

## 6. 对四周计划的影响

- **W1（报告首屏）**：增加"逐句来源标注"与"需求逐条回答"，两者都只改展示层。
- **W2（财务适配器）**：比率定义直接采用 fibooks 的分类；红旗规则从第一天就按 ID 注册，
  避免又变成散落常量。
- **W3（分析深度）**：Holm 校正之外，增加 `support=abstain` 的判定条件；复核清单落地。
  另起一条**探索通道**（§3.6）：`--explore` 默认关，LLM 生成脚本、落盘、沙箱执行、二次复算，
  不进 22 项指标；工期约 5 天，可与财务适配器并行。
- **W4（收口）**：预测与财务比率补 `beats_baseline` 字段；评估按规则 ID 统计命中。

## 7. 结论

最值得抄的三件事，按性价比排序：

1. **规则 ID 化**（FinRisk）——财务场景要新增几十条判据，没有注册表一定会失控；
2. **ABSTAIN**（FinRisk）——比多写一条弱结论更诚实，也更符合本项目"未执行≠未检出"的口径；
3. **逐句来源标注**（TradingAgents）——改动最小，但读者感知最强。

最不该抄的一件事：**让 LLM 生成代码后不落盘、不复算就直接进报告**。那会把"每个数字都能查到出处"
这条最重要的资产弄丢；按 §3.6 落盘 + 沙箱 + 二次复算，则可以借。
