# -*- coding: utf-8 -*-
"""从 `src/mtsa/rules.py` 生成 `doc/判据注册表.md`。

为什么不手写：阈值一改，文档就过期，而过期的判据表比没有更糟——读者会按旧阈值理解结论。
`tests/test_rules.py::test_doc_is_up_to_date` 会重新生成一遍并与文件比对，改规则忘了生成就红。
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from mtsa import rules  # noqa: E402

OUT = os.path.join(ROOT, "doc", "判据注册表.md")

_OP_TEXT = {"gt": "高于", "ge": "不低于", "lt": "低于", "le": "不高于", "abs_gt": "绝对值超过"}
_SCENE_TEXT = {"financial": "财务报表", "weather": "天气", "stock": "股票"}

# 阈值校准复核说明（#76 阶段 ③）。**不写进 rules.py**：rationale 与 fingerprint 是规则属性，
# 改它们会连带 tests/test_rules.py 与 evals/rule_eval.py（任务书「不做」）。
# 这里只把复核结论附在生成文档的表头，规则本身一个字不动。
CALIBRATION_NOTES = (
    "阈值校准复核（2026-12-20，#76）：FIN-R001 的 20.0% 取自 6 家 444 个观测的 95 分位 20.4pp；",
    "在 AV v2 的 12 家（846 个观测）上 p95 = 17.98pp、超阈 4.14%，阈值仍偏保守，**不重标定**。",
)


def _cell(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def render_doc() -> str:
    snap = rules.snapshot()
    scenes: dict[str, list[dict]] = {}
    for r in snap["rules"]:
        scenes.setdefault(r["scene"], []).append(r)

    lines = [
        "# 判据注册表",
        "",
        "> 本文件由 `scripts/gen_rule_doc.py` 从 `src/mtsa/rules.py` 生成，**请勿手改**。",
        "> 改规则后运行 `python scripts/gen_rule_doc.py`；`tests/test_rules.py` 会检查文档是否过期。",
        "",
        f"注册表版本 **v{snap['version']}**：启用 {snap['enabled']} 条，显式关闭 {snap['disabled']} 条。",
        "",
        "判据只读已落盘指标，不自己算数；命中值就是指标值，可在第 5 节逐项核对。",
        "阈值全部是经验线，**未按行业校准**，命中只作核查线索，不构成定性结论。",
        "",
        *[f"> {line}" for line in CALIBRATION_NOTES],
        "",
    ]

    for scene, items in scenes.items():
        on = [r for r in items if r["enabled"]]
        off = [r for r in items if not r["enabled"]]
        if not on and not off:
            continue
        lines.append(f"## {_SCENE_TEXT.get(scene, scene)}场景")
        lines.append("")
        if on:
            lines.append("### 启用")
            lines.append("")
            lines.append("| 编号 | 名称 | 级别 | 指标 | 条件 | 版本 | 阈值依据 |")
            lines.append("|---|---|---|---|---|---|---|")
            for r in on:
                cond = f"{_OP_TEXT.get(r['op'], r['op'])} {rules.fmt_value(r['threshold'], r['unit'])}"
                lines.append("| " + " | ".join(_cell(x) for x in (
                    r["rule_id"], r["name"], rules.SEVERITY_TEXT.get(r["severity"], r["severity"]),
                    f"`{r['metric']}`", cond, r["version"], r["rationale"] or "—")) + " |")
            lines.append("")
        if off:
            lines.append("### 显式关闭")
            lines.append("")
            lines.append("| 编号 | 名称 | 关闭原因 |")
            lines.append("|---|---|---|")
            for r in off:
                lines.append("| " + " | ".join(_cell(x) for x in (
                    r["rule_id"], r["name"], r["disabled_reason"] or "—")) + " |")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    text = render_doc()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)
    print(f"已生成：{os.path.relpath(OUT, ROOT)}（{len(text.splitlines())} 行）")


if __name__ == "__main__":
    main()
