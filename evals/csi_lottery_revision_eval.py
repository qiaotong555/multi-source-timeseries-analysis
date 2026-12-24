"""Offline acceptance: saved generated code, evidence, plots and HTML for CSI/lottery.
Model responses are scripted; all numerical code executes locally twice.
"""
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mtsa.engine import run_analysis
from mtsa.models import AnalysisRequest


class OfflineClient:
    model = "offline-scripted-protocol-check"

    def __init__(self, scene, column):
        code = """def analyze(df):
    s = df[COLUMN].dropna()
    chart = s.iloc[:100] if SCENE == 'csi' else s.value_counts().sort_index()
    x = chart.index.astype(str).tolist()
    return {'metrics': {
        'mean': {'value': float(s.mean()), 'method': 'valid observations arithmetic mean'},
        'std': {'value': float(s.std()), 'method': 'sample standard deviation, ddof=1'},
        'count': {'value': int(len(s)), 'method': 'valid observation count'}},
        'charts': [{'title': 'observed sample' if SCENE == 'csi' else 'historical frequencies',
                    'kind': 'line' if SCENE == 'csi' else 'bar', 'x': x, 'y': chart.tolist(),
                    'x_label': 'time' if SCENE == 'csi' else 'number',
                    'y_label': 'amplitude' if SCENE == 'csi' else 'count'}]}
""".replace("COLUMN", repr(column)).replace("SCENE", repr(scene))
        self.answers = iter([
            {"goal": "Describe the observed series without causal or predictive claims",
             "target_columns": [column], "steps": ["Calculate descriptive evidence and plot"]},
            {"purpose": "Compute actual observations", "code": code},
            {"decision": "finish", "reason": "Descriptive evidence is available",
             "summary": ["The mean is {{s1.metrics.mean}} with standard deviation {{s1.metrics.std}}.",
                         "The valid observation count is {{s1.metrics.count}}; this is a descriptive sample only."],
             "sections": [{"title": "Observed measurements",
                 "paragraph": "The mean is {{s1.metrics.mean}}, the sample standard deviation is {{s1.metrics.std}}, "
                              "and the valid observation count is {{s1.metrics.count}}.",
                 "evidence_refs": ["s1.metrics.mean", "s1.metrics.std", "s1.metrics.count"],
                 "chart_ids": ["s1.chart1"],
                 "chart_reading": "The chart shows observed amplitudes over time." if scene == "csi" else
                                  "The bars compare historical counts. Frequency differences do not predict the next draw.",
                 "limitation": "Synthetic teaching data; this is an offline protocol test, not a real model evaluation."}]}])

    def chat_json(self, system, user):
        return next(self.answers)


def main():
    import pandas as pd
    out = ROOT / "artifacts" / "csi_lottery_revision"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for scene, column in (("csi", "amplitude@A1/SC1"), ("lottery", "number@red/1")):
        source = ROOT / "fixtures" / (scene + "_v1.csv")
        original = source.read_bytes()
        client = OfflineClient(scene, column)
        with patch("mtsa.code_agent.client_from_env", return_value=client):
            result = run_analysis(AnalysisRequest(
                request_id="offline_" + scene, input_path=str(source),
                scene_id=scene, question="Describe observed amplitudes" if scene == "csi" else
                    "Describe historical number frequencies; do not predict",
                dataset_note="Synthetic sample. Offline scripted model responses; local calculations are executed.",
                code_agent=True, mode="agent", output_dir=str(out / scene)), verbose=False)
        assert result.status == "succeeded", result.error
        assert source.read_bytes() == original
        assert result.data["research"]["steps"][0]["replay_match"]
        prepared = pd.read_csv(out / scene / "clean_data.csv")
        actual = result.data["metrics"]
        mean = next(row["value"] for row in actual if row["metric_id"] == "s1.metrics.mean")
        assert abs(mean - float(prepared[column].mean())) < 1e-12
        rows.append({"scene": scene, "status": result.status, "model": client.model,
                     "mean_independent_recheck_error": abs(mean - float(prepared[column].mean())),
                     "report": str(out / scene / "report.html")})
    (out / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
