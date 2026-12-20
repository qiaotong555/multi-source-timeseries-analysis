# -*- coding: utf-8 -*-
"""在 PyCharm 中直接运行，启动本地网页；密钥只保留在当前进程环境。"""
import argparse
import getpass
import os
from pathlib import Path
import sys
import threading
import webbrowser

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--no-open', action='store_true')
    parser.add_argument('--no-prompt', action='store_true')
    args = parser.parse_args()
    try:
        import uvicorn
        from mtsa.web import create_web_app
    except ModuleNotFoundError as exc:
        print(f'缺少依赖 {exc.name}。请在项目终端运行：python -m pip install -e ".[api]"')
        return 1
    os.chdir(ROOT)
    if not os.environ.get('MTSA_LLM_API_KEY') and not args.no_prompt:
        print('使用 DeepSeek 官方 API。粘贴密钥后回车；直接回车则仅使用已有成果或固定流水线。')
        key = getpass.getpass('DeepSeek API Key（隐藏输入）：').strip()
        if key:
            os.environ['MTSA_LLM_API_KEY'] = key
            os.environ.setdefault('MTSA_LLM_BASE_URL', 'https://api.deepseek.com')
            os.environ.setdefault('MTSA_LLM_MODEL', 'deepseek-flash')
    os.environ.setdefault('MTSA_LLM_TIMEOUT', '120')
    # 网页按执行模式显式提交llm或rule，不覆盖用户其他入口的环境设置。
    os.environ.setdefault('MTSA_PLANNER', 'auto')
    url = f'http://127.0.0.1:{args.port}'
    print(f'本地界面：{url}\n按 Ctrl+C 停止。Agent由模型理解问题并规划，固定流水线使用规则计划。')
    if not args.no_open:
        threading.Timer(2, lambda: webbrowser.open(url)).start()
    uvicorn.run(create_web_app(), host='127.0.0.1', port=args.port)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
