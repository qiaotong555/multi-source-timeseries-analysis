# -*- coding: utf-8 -*-
"""本地网页：复用现有 HTTP 分析接口，不改变计算与结果契约。"""
from pathlib import Path
import json
import os
import re
import secrets
from datetime import date

from fastapi import Header, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response

from .api import create_app


def create_web_app(token=None, **kwargs):
    token = token or secrets.token_urlsafe(32)
    app = create_app(token, **kwargs)
    root = Path.cwd()
    # 只读取固定示例位置，不接受用户指定服务端目录。
    example = root / 'artifacts' / 'defense_agent_02'

    def authorize(value):
        if not value or not secrets.compare_digest(value, token):
            raise HTTPException(401, '本地访问凭证无效，请刷新页面')

    @app.get('/', response_class=HTMLResponse)
    def home():
        content = Path(__file__).with_name('web.html').read_text(encoding='utf-8')
        return HTMLResponse(content.replace('__LOCAL_TOKEN__', json.dumps(token)),
                            headers={'Cache-Control': 'no-store', 'Referrer-Policy': 'no-referrer'})

    @app.get('/web/info')
    def info(x_api_token: str = Header(default='', alias='X-API-Token')):
        authorize(x_api_token)
        return {'model_ready': all(os.environ.get(k) for k in
                                  ('MTSA_LLM_BASE_URL', 'MTSA_LLM_API_KEY', 'MTSA_LLM_MODEL')),
                'model': os.environ.get('MTSA_LLM_MODEL', ''),
                'example_available': (example / 'result.json').is_file()}

    @app.get('/web/sample/{scene}')
    def sample(scene: str, x_api_token: str = Header(default='', alias='X-API-Token')):
        authorize(x_api_token)
        if scene == 'weather':
            from .demo import build_demo_frame
            return Response(build_demo_frame().to_csv(index=False), media_type='text/csv; charset=utf-8')
        name = {'stock': 'stock_v1.csv', 'financial': 'financial_us_v1.csv',
                'csi': 'csi_v1.csv', 'lottery': 'lottery_v1.csv'}.get(scene)
        if name and (root / 'fixtures' / name).is_file():
            return FileResponse(root / 'fixtures' / name, media_type='text/csv')
        raise HTTPException(404, '没有该场景的内置样例')

    @app.get('/web/fetch-weather')
    def fetch_weather_data(lat: float, lon: float, start: str, end: str, station: str = '',
                           x_api_token: str = Header(default='', alias='X-API-Token')):
        """网页端受控取数：按经纬度/日期下载 Open-Meteo 小时天气，返回 CSV 文本供上传分析。"""
        authorize(x_api_token)
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise HTTPException(400, '经纬度超出范围')
        try:
            d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
        except ValueError:
            raise HTTPException(400, '日期格式应为 YYYY-MM-DD') from None
        if d1 < d0 or (d1 - d0).days > 366:
            raise HTTPException(400, '日期范围无效：结束日期需不早于起始日期，单次最多约一年')
        alias = re.sub(r'[^A-Za-z0-9_-]', '', station or '')[:24] or f'{lat:.2f}_{lon:.2f}'.replace('.', 'p')
        csv_path = root / 'artifacts' / 'web_fetch' / f'{alias}_{start}_{end}.csv'
        try:
            from .fetch_weather import fetch_weather
            meta = fetch_weather(lat, lon, start, end, csv_path, station=station or alias)
        except Exception as exc:
            raise HTTPException(502, f'联网取数失败：{type(exc).__name__}: {exc}'[:300]) from None
        units = '、'.join(f'{k}={v}' for k, v in (meta.get('hourly_units') or {}).items()
                         if k in ('temperature_2m', 'relative_humidity_2m', 'surface_pressure',
                                  'wind_speed_10m', 'precipitation'))
        note = (f'Open-Meteo Archive API 抓取快照（{meta["station"]}，{start} 至 {end}，'
                f'时区 {meta["timezone"]}；单位：{units or "见元数据"}；CSV SHA1 {meta["csv_sha1"][:12]}）。')
        return {'filename': csv_path.name, 'csv': csv_path.read_text(encoding='utf-8-sig'),
                'rows': meta['rows'], 'note': note, 'meta': meta}

    @app.get('/web/fetch-stock')
    def fetch_stock_data(symbol: str, start: str, end: str, adjust: str = 'qfq',
                         x_api_token: str = Header(default='', alias='X-API-Token')):
        """网页端受控取数：按股票代码/日期下载 A 股日线，返回 CSV 文本供上传分析。"""
        authorize(x_api_token)
        if adjust not in ('qfq', 'hfq', 'none'):
            raise HTTPException(400, '复权方式仅支持 qfq、hfq、none')
        try:
            d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
        except ValueError:
            raise HTTPException(400, '日期格式应为 YYYY-MM-DD') from None
        if d1 < d0 or (d1 - d0).days > 7305:
            raise HTTPException(400, '日期范围无效：结束日期需不早于起始日期，单次最多约 20 年')
        alias = re.sub(r'[^A-Za-z0-9_-]', '', symbol or '')[:20]
        if not alias:
            raise HTTPException(400, '请填写股票代码')
        csv_path = root / 'artifacts' / 'web_fetch' / f'stock_{alias}_{start}_{end}.csv'
        try:
            from .fetch_stock import fetch_stock
            meta = fetch_stock(symbol, start, end, csv_path, adjust=adjust)
        except ValueError as exc:
            raise HTTPException(400, f'股票取数参数错误：{exc}'[:300]) from None
        except Exception as exc:
            raise HTTPException(502, f'联网取数失败：{type(exc).__name__}: {exc}'[:300]) from None
        note = (f"腾讯证券行情接口 抓取快照（{meta['symbol']}，{start} 至 {end}，"
                f"{meta['adjust_label']}；开高低收：元，成交量：股；CSV SHA1 {meta['csv_sha1'][:12]}）。"
                f"{meta['price_note']}；{meta['disclaimer']}。")
        return {'filename': csv_path.name, 'csv': csv_path.read_text(encoding='utf-8-sig'),
                'rows': meta['rows'], 'note': note, 'meta': meta}

    @app.get('/web/example/result')
    def example_result(x_api_token: str = Header(default='', alias='X-API-Token')):
        authorize(x_api_token)
        path = example / 'result.json'
        if not path.is_file():
            raise HTTPException(404, '本机没有已保存的答辩案例')
        return FileResponse(path, media_type='application/json')

    @app.get('/web/example/artifacts/{name}')
    def example_artifact(name: str, x_api_token: str = Header(default='', alias='X-API-Token')):
        authorize(x_api_token)
        record = example / 'result.json'
        if not record.is_file():
            raise HTTPException(404, '没有已保存案例')
        result = json.loads(record.read_text(encoding='utf-8'))
        if name in ('report.html','report_reading.html') and result.get('status') == 'succeeded':
            path=example/'report.html'
            from .html_report import render_html_report,ensure_readable_report
            if name=='report_reading.html':
                path=Path(ensure_readable_report(result,example).path)
            elif not path.is_file():
                render_html_report(result,example)
            return FileResponse(path,media_type='text/html',headers={'Cache-Control':'no-store'})
        allowed = {Path(a['path']).name for a in result.get('artifacts', [])}
        if name not in allowed or Path(name).name != name or not (example / name).is_file():
            raise HTTPException(404, '没有该产物')
        return FileResponse(example / name)

    @app.get('/web/plotly.js')
    def plotly_script():
        import plotly
        path = Path(plotly.__file__).parent / 'package_data/plotly.min.js'
        return FileResponse(path, media_type='application/javascript',
                            headers={'Cache-Control': 'public, max-age=86400',
                                     'Access-Control-Allow-Origin': '*'})

    return app
