# -*- coding: utf-8 -*-
"""把 Alpha Vantage 的三张表 JSON 合并成财务场景可用的宽表 CSV。

为什么不用 SEC EDGAR 直连
------------------------
SEC 的 `data.sec.gov` 对本机出口 IP 返回 403（"Undeclared Automated Tool"），
三次实测均如此。Alpha Vantage 的季度报表字段已标准化，可以直接落成同一套列名；
它的数据源仍是上市公司申报，差别只在聚合层。

输入约定（二选一）
------------------
1. 本地文件：`--input-dir DIR`，文件名 `{SYMBOL}_INCOME.json`、
   `{SYMBOL}_BALANCE.json`、`{SYMBOL}_CASHFLOW.json`；
2. 在线拉取：`--symbols AAPL,MSFT --api-key KEY`（免费 key 每天 25 次，
   一家公司 3 次，6 家 18 次）。

输出列与 `fixtures/financial_us_v1.csv` 一致，单位百万美元。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.parse
import urllib.request

import pandas as pd

FIELDS = [
    ("revenue", "totalRevenue"),
    ("gross_profit", "grossProfit"),
    ("operating_income", "operatingIncome"),
    ("net_income", "netIncome"),
    ("total_assets", "totalAssets"),
    ("total_liabilities", "totalLiabilities"),
    ("total_equity", "totalShareholderEquity"),
    ("current_assets", "totalCurrentAssets"),
    ("current_liabilities", "totalCurrentLiabilities"),
    ("inventory", "inventory"),
    ("receivables", "currentNetReceivables"),
    ("operating_cash_flow", "operatingCashflow"),
    ("capex", "capitalExpenditures"),
]

AV = {"income": "INCOME_STATEMENT", "balance": "BALANCE_SHEET", "cashflow": "CASH_FLOW"}
# 每张表只取自己的字段。现金流表也有 netIncome，若一起取会在 merge 时变成
# net_income_x / net_income_y，主列反而消失（实测踩过）。
KIND_FIELDS = {
    "income": {"revenue", "gross_profit", "operating_income", "net_income"},
    "balance": {"total_assets", "total_liabilities", "total_equity", "current_assets",
                "current_liabilities", "inventory", "receivables"},
    "cashflow": {"operating_cash_flow", "capex"},
}


def _num(v):
    try:
        if v in (None, "", "None", "-"):
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def _load(path: str, kind: str) -> pd.DataFrame:
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    reports = doc.get("quarterlyReports") or []
    if not reports:
        raise ValueError(f"{path} 没有 quarterlyReports（kind={kind}）")
    rows = []
    for r in reports:
        period = r.get("fiscalDateEnding")
        if not period:
            continue
        row = {"period": period}
        for out, src in FIELDS:
            if out not in KIND_FIELDS[kind]:
                continue
            if src in r:
                row[out] = _num(r.get(src))
        rows.append(row)
    return pd.DataFrame(rows)


def _fetch(symbol: str, kind: str, api_key: str, outdir: str) -> str:
    params = urllib.parse.urlencode({"function": AV[kind], "symbol": symbol,
                                     "apikey": api_key})
    url = f"https://www.alphavantage.co/query?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "mtsa-financial-import/1.0"})
    with urllib.request.urlopen(req, timeout=40) as resp:
        raw = resp.read()
    path = os.path.join(outdir, f"{symbol}_{kind.upper()}.json")
    with open(path, "wb") as fh:
        fh.write(raw)
    doc = json.loads(raw.decode("utf-8"))
    if "Note" in doc or "Information" in doc:
        raise RuntimeError(f"{symbol}/{kind}: {doc.get('Note') or doc.get('Information')}")
    return path


def merge_symbol(symbol: str, income: str, balance: str, cashflow: str) -> pd.DataFrame:
    parts = [_load(income, "income"), _load(balance, "balance"), _load(cashflow, "cashflow")]
    merged = parts[0]
    for df in parts[1:]:
        cols = [c for c in df.columns if c != "period"]
        merged = merged.merge(df[cols + ["period"]], on="period", how="outer")
    merged["symbol"] = symbol
    merged = merged.sort_values("period").reset_index(drop=True)
    # 资本开支在现金流表里通常是负数（流出），统一取绝对值，比率才有可比性。
    if "capex" in merged:
        merged["capex"] = merged["capex"].abs()
    # Alpha Vantage 用「元」，本项目的指标标签写的是「百万美元」；在这里统一换算。
    money = [f for f, _ in FIELDS]
    scale = merged["revenue"].abs().median() if "revenue" in merged else None
    if scale is not None and scale > 1e7:
        merged[money] = merged[money] / 1e6
    order = ["period", "symbol"] + [f for f, _ in FIELDS]
    return merged[[c for c in order if c in merged.columns]]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Alpha Vantage 财报 JSON → financial CSV")
    ap.add_argument("--input-dir", default=None,
                    help="目录，文件名 {SYMBOL}_INCOME.json / _BALANCE.json / _CASHFLOW.json")
    ap.add_argument("--symbols", default="", help="逗号分隔；与 --api-key 一起用，在线拉取")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-quarters", type=int, default=8,
                    help="少于该季度数的公司直接丢弃（默认 8，TTM+同比至少需要 8 期）")
    ap.add_argument("--as-of", default=None,
                    help="抓取日（ISO 日期）；给出时检查是否有期末晚于它的季度")
    ap.add_argument("--strict", action="store_true",
                    help="发现数据可信度违规即拒绝写出（默认只标记并落盘到 <out>_meta.json）")
    ap.add_argument("--identity-tol", type=float, default=0.01,
                    help="恒等式相对容差（默认 0.01 = 1%% 资产）")
    ap.add_argument("--jump-factor", type=float, default=5.0,
                    help="相邻季收入突变倍数阈值（默认 5）")
    args = ap.parse_args(argv)

    symbols: list[str] = []
    if args.input_dir:
        for name in os.listdir(args.input_dir):
            if name.upper().endswith("_INCOME.JSON"):
                symbols.append(name[: -len("_INCOME.json")])
    if args.symbols:
        symbols += [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    symbols = sorted(set(symbols))
    if not symbols:
        print("没有可处理的 symbol：给 --input-dir 或 --symbols", file=sys.stderr)
        return 2

    frames = []
    for sym in symbols:
        if args.input_dir:
            base = os.path.join(args.input_dir, sym)
            paths = {}
            for kind, suffix in (("income", "INCOME"), ("balance", "BALANCE"),
                                 ("cashflow", "CASHFLOW")):
                for ext in (".json", ".JSON"):
                    p = f"{base}_{suffix}{ext}"
                    if os.path.exists(p):
                        paths[kind] = p
                        break
            if len(paths) != 3:
                print(f"跳过 {sym}：缺文件（找到 {sorted(paths)}）", file=sys.stderr)
                continue
        else:
            if not args.api_key:
                print("在线拉取需要 --api-key", file=sys.stderr)
                return 2
            tmpdir = os.path.dirname(os.path.abspath(args.out)) or "."
            paths = {k: _fetch(sym, k, args.api_key, tmpdir) for k in ("income", "balance", "cashflow")}
        df = merge_symbol(sym, paths["income"], paths["balance"], paths["cashflow"])
        if len(df) < args.min_quarters:
            print(f"跳过 {sym}：只有 {len(df)} 个季度（< {args.min_quarters}）", file=sys.stderr)
            continue
        frames.append(df)
        print(f"{sym}: {len(df)} 季度，{df['period'].min()} ~ {df['period'].max()}")

    if not frames:
        print("没有可输出的公司", file=sys.stderr)
        return 1
    out = pd.concat(frames, ignore_index=True)

    # 导入期数据可信度校验（#76 ③）：默认只标记并落盘，不改数据、不删行。
    # 既有夹具本身含历史脏行（AV v1 181 行恒等式缺口），默认拒绝会挡住重放，所以
    # `--strict` 只用于**新增**数据。
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
    from mtsa.datacheck import check_all  # noqa: E402  延迟导入：脚本可独立运行

    result = check_all(out, as_of=args.as_of,
                       identity_tol=args.identity_tol, jump_factor=args.jump_factor)
    counts = result["counts"]
    print("数据校验：恒等式 %d / 负权益 %d / 净利>收入 %d / 收入突变 %d / 未来期末 %d（共 %d 条，涉及 %d 家）"
          % (counts["identity_gap"], counts["negative_equity"], counts["profit_over_revenue"],
             counts["revenue_jump"], counts["future_period"], result["n_violations"],
             result["n_symbols"]))
    if args.strict and result["n_violations"]:
        print("拒绝写出：--strict 下存在 %d 条数据可信度违规（详见下方明细）"
              % result["n_violations"], file=sys.stderr)
        for v in result["violations"][:20]:
            print("  - [%s] %s %s：%s" % (v["kind"], v["symbol"], v["period"], v["detail"]),
                  file=sys.stderr)
        if result["n_violations"] > 20:
            print("  … 另有 %d 条" % (result["n_violations"] - 20), file=sys.stderr)
        return 3

    out.to_csv(args.out, index=False, encoding="utf-8-sig")
    meta_path = os.path.splitext(args.out)[0] + "_meta.json"
    meta = {
        "schema": 1,
        "dataset": os.path.basename(args.out),
        "n_rows": int(len(out)),
        "n_companies": int(out["symbol"].nunique()),
        "datacheck": {
            "params": result["params"],
            "counts": counts,
            "n_violations": result["n_violations"],
            "n_symbols": result["n_symbols"],
            "by_symbol": result["by_symbol"],
            "violations": result["violations"],
        },
    }
    with open(meta_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    print(f"已写出 {args.out}：{len(out)} 行，{out['symbol'].nunique()} 家")
    print(f"已写出 {meta_path}：{result['n_violations']} 条违规明细")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
