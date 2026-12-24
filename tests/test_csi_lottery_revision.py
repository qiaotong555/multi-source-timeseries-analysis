"""Regression cases for CSI and lottery statistical correctness."""
import numpy as np
import pandas as pd
import pytest

from mtsa.scenarios.lottery import analyze_lottery
from mtsa.scenarios.csi import phase_calibration, spectrogram_data


def lottery_frame():
    return pd.DataFrame({'number@red/1': np.tile(np.arange(1, 8), 100)},
                        index=pd.date_range('2024-01-01', periods=700))


def test_uniform_odd_support_and_unequal_zones():
    region = analyze_lottery(lottery_frame(), {
        'number_column': 'number', 'entity_roles': ['region', 'position'],
        'number_ranges': {'red': 7}})['regions']['red']
    assert region['odd_p'] == pytest.approx(1)
    assert region['zone_p'] == pytest.approx(1)
    assert [item[3] for item in region['zones']] == pytest.approx([300, 200, 200])


def test_declared_support_keeps_unobserved_largest_number():
    region = analyze_lottery(lottery_frame(), {
        'number_column': 'number', 'entity_roles': ['region', 'position'],
        'number_ranges': {'red': 8}})['regions']['red']
    assert region['k'] == 8 and region['counts'][-1] == 0


def test_unknown_range_does_not_claim_uniformity():
    region = analyze_lottery(lottery_frame(), {
        'number_column': 'number', 'entity_roles': ['region', 'position']})['regions']['red']
    assert not region['range_known']
    assert not np.isfinite(region['chi2_p'])
    assert not np.isfinite(region['odd_p'])


def test_phase_uses_real_numeric_subcarrier_coordinates():
    frame = pd.DataFrame({f'phase@A1/SC{k}': np.full(10, k * 0.1)
                          for k in (1, 2, 10)})
    assert phase_calibration(frame, list(frame))['residual_std_rad'] < 1e-12


def test_spectrogram_keeps_actual_time_after_gap():
    time = pd.date_range('2024-01-01', periods=260, freq='100ms')
    frame = pd.DataFrame({'amplitude@A1/SC1': np.sin(np.arange(260) / 3)}, index=time)
    frame = frame.drop(time[25:65])
    result = spectrogram_data(frame, list(frame))
    assert result['times'][0] > time[65]
    assert result['segment_start'] == str(time[65])
    assert result['fs'] == pytest.approx(10)

from pathlib import Path
import time
from fastapi.testclient import TestClient
from mtsa.engine import run_analysis
from mtsa.web import create_web_app
from .test_code_agent import ScriptedClient


@pytest.mark.parametrize('scene,column', [('csi', 'amplitude@A1/SC1'), ('lottery', 'number@red/1')])
def test_web_generated_code_for_new_scenes(monkeypatch, tmp_path, scene, column):
    import mtsa.api as api
    code = """def analyze(df):
    s = df[COLUMN].dropna()
    shown = s.iloc[:100]
    return {'metrics': {'mean': {'value': float(s.mean()), 'unit': '', 'method': 'sample mean'}},
            'charts': [{'title': 'observations', 'kind': 'line',
                        'x': shown.index.astype(str).tolist(), 'y': shown.tolist()}]}
""".replace('COLUMN', repr(column))
    model = ScriptedClient([
        {'goal': 'Describe data', 'target_columns': [column], 'steps': ['Compute mean and plot']},
        {'purpose': 'Compute sample evidence', 'code': code},
        {'decision': 'finish', 'reason': 'Evidence available',
         'summary': ['The sample mean is {{s1.metrics.mean}}, describing this fixture only.',
                     'The chart shows the observed series; no prediction is made.'],
         'sections': [
          {'title': 'Observed sample', 'paragraph': 'Sample mean is {{s1.metrics.mean}}.',
           'evidence_refs': ['s1.metrics.mean'], 'chart_ids': ['s1.chart1'],
           'chart_reading': 'Horizontal axis is time; vertical axis is observed value.',
           'limitation': 'Descriptive sample only; no prediction or causal conclusion.'}]}])
    monkeypatch.setattr('mtsa.code_agent.client_from_env', lambda: model)
    monkeypatch.setattr(api, 'OUT_ROOT', str(tmp_path/'api'))
    monkeypatch.setattr(api, 'run_with_timeout', lambda req, **kw: run_analysis(req, verbose=False))
    source = Path('fixtures')/(scene+'_v1.csv')
    original = source.read_bytes()
    with TestClient(create_web_app('revision', db_path='off')) as web:
        headers = {'X-API-Token': 'revision'}
        assert 'value="'+scene+'"' in web.get('/').text
        sample = web.get('/web/sample/'+scene, headers=headers)
        assert sample.status_code == 200
        if scene == 'lottery':
            assert 'number_max' in sample.text
        created = web.post('/api/v1/analyses/upload', headers=headers,
            files={'file': (source.name, original, 'text/csv')},
            data={'question': 'Describe data', 'scene_id': scene, 'code_agent': 'true', 'mode': 'agent'})
        assert created.status_code == 202
        urls = created.json()
        deadline = time.monotonic()+100
        while time.monotonic() < deadline:
            state = web.get(urls['status_url'], headers=headers).json()
            if state['status'] not in ('queued', 'running'):
                break
            time.sleep(.05)
        assert state['status'] == 'succeeded', state
        result = web.get(urls['result_url'], headers=headers).json()
        assert result['data']['mode'] == 'code_agent'
        assert result['data']['research']['steps'][0]['replay_match']
        assert source.read_bytes() == original
        base = urls['status_url']+'/artifacts/'
        report = web.get(base+'report.html', headers=headers)
        assert report.status_code == 200 and 'Plotly.newPlot' in report.text
        assert web.get(base+'code_s1.py', headers=headers).status_code == 200
        context = model.requests[0]
        assert context['scene'] == scene and context['scene_rules']['rules']
        if scene == 'lottery':
            assert context['scene_rules']['adapter_parameters']['number_ranges']['red'] == 33


def test_lottery_rejects_fractional_and_conflicting_draws(tmp_path):
    from mtsa.models import AnalysisRequest
    source = pd.read_csv('fixtures/lottery_v1.csv').iloc[:70].copy()
    for name in ('fraction', 'conflict'):
        frame = source.copy()
        if name == 'fraction':
            frame['number'] = frame['number'].astype(float)
            frame.loc[0, 'number'] = 1.5
        else:
            duplicate = frame.iloc[[0]].copy()
            duplicate['number'] = int(duplicate['number'].iloc[0]) % 33 + 1
            frame = pd.concat([frame, duplicate], ignore_index=True)
        path = tmp_path/(name+'.csv')
        frame.to_csv(path, index=False)
        result = run_analysis(AnalysisRequest(request_id=name, input_path=str(path),
            scene_id='lottery', planner='rule', question='Distribution',
            output_dir=str(tmp_path/name)), verbose=False)
        assert result.status == 'failed'


def test_csi_spectrum_does_not_compress_gaps():
    from mtsa.freq import analyze_spectrum
    from mtsa.models import CleanDataset, AnalysisPlan
    time_axis = pd.date_range('2024-01-01', periods=400, freq='100ms')
    frame = pd.DataFrame({'amplitude': np.sin(2*np.pi*np.arange(400)*.1)}, index=time_axis)
    frame = frame.drop(time_axis[30:80])
    plan = AnalysisPlan(scene_id='csi', scene_confidence=1, question='Spectrum',
                        target_columns=['amplitude'], parameters={'nperseg': 128})
    spectra = analyze_spectrum(CleanDataset(frame=frame), plan)
    assert len(spectra) == 1 and str(time_axis[80]) in spectra[0].method
    assert spectra[0].dominant_freq == pytest.approx(1, abs=.06)


def test_lottery_unknown_rules_abstains(tmp_path, monkeypatch):
    from mtsa.models import AnalysisRequest
    import mtsa.viz as viz
    monkeypatch.setattr(viz, '_export_png_batch', lambda *args: (False, 'html only'))
    monkeypatch.setattr(viz, '_export_png', lambda *args: (False, 'html only'))
    source = pd.read_csv('fixtures/lottery_v1.csv').iloc[:700].drop(columns='number_max')
    path = tmp_path/'unknown.csv'
    source.to_csv(path, index=False)
    result = run_analysis(AnalysisRequest(request_id='unknown', input_path=str(path),
        scene_id='lottery', planner='rule', question='Frequencies',
        output_dir=str(tmp_path/'out')), verbose=False)
    assert result.status == 'succeeded', result.error
    frequency = [c for c in result.conclusions if c.category == '\u53f7\u7801\u9891\u7387']
    assert frequency and all(c.support == 'abstain' for c in frequency)


def test_code_worker_preserves_input_numeric_precision():
    from mtsa.code_agent import execute_code
    from .test_code_agent import CODE
    frame = pd.DataFrame({'temperature': [1.123456789012345, 1.567890123456789]})
    result = execute_code(CODE, frame)
    assert abs(result['metrics']['均温']['value'] - frame['temperature'].mean()) < 3e-15


def test_lottery_report_rejects_explicit_number_recommendation(tmp_path):
    from mtsa.code_agent import run_research
    from .test_code_agent import CODE, finish, plan
    reply = finish()
    reply['sections'][0]['paragraph'] = '推荐号码：3。'
    model = ScriptedClient([plan(), {'purpose': 'Describe data', 'code': CODE}, reply, reply, reply])
    trace = run_research(pd.DataFrame({'temperature': [1., 2., 3.]}),
        {'scene': 'lottery', 'numeric_columns': ['temperature']}, model, tmp_path)
    assert trace['terminate_reason'] == 'model_error'
    assert not trace['sections']
    assert '彩票报告不得输出' in trace['error']
