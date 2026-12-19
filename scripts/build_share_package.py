"""整理当前本地源码分享包，不包含环境、上传数据或运行缓存。"""
import importlib.metadata
import json
from pathlib import Path
import re
import shutil
import sys
from zipfile import ZipFile,ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT.parent/'项目分享'
FOLDERS=('src','doc','spec','tests','fixtures','evals','scripts','config','prices','docker','.github')
EXCLUDED={'__pycache__','raw','test_logs','.venv','.git','.pytest_cache','node_modules'}
ROOT_FILES=('README.md','pyproject.toml','LICENSE','NOTICE','THIRD_PARTY_NOTICES.md','DATA_SOURCES.md',
    'CHANGELOG.md','CONTRIBUTING.md','AGENTS.md','MANIFEST.in','Dockerfile','.dockerignore','.gitignore',
    'conftest.py','run_tests.py','run_web.py','start_web.bat','项目概要.md')
KEY_PATTERN=re.compile(r'sk-[A-Za-z0-9_-]{16,}|AKIA[A-Z0-9]{16}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----')

GUIDE='''多源时序分析 Agent：接收方使用说明

这是2026-12-05当前本地开发版，含天气/股票场景、网页入口、Agent调度和段落式图文报告。
ZIP包含源码和教学/公开样例；不含虚拟环境、上传数据、模型密钥或历史用户任务。

一、只想看成果
打开“演示成果”文件夹，双击天气或股票HTML报告，用Chrome/Edge等浏览器阅读。
这两份报告已包含图表和绘图库，不需要安装Python，也不需要API Key。

二、在Windows运行项目
1. 把整个ZIP解压到普通文件夹，例如 D:\\projects\\timeseries-agent。
2. 安装Python 3.12（本项目当前验证版本为3.12.6），安装时勾选Python Launcher。
3. 双击“1_首次安装.bat”，等待安装依赖完成。这一步需要联网。
4. 双击“2_启动网页.bat”，保持终端打开。
5. 若提示DeepSeek API Key，输入你自己的密钥后回车；不配置模型则直接回车。
6. 浏览器打开 http://127.0.0.1:8765 。选择内置天气/股票样例，输入问题，开始分析。
7. 未配置模型时选择“固定流水线”；配置好模型后才可以选Agent。
8. 在“分析报告”查看图文报告，或下载HTML离线阅读。

示例问题：
天气：温度和湿度是否一起变化？
天气：温度受哪些因素影响？请结合数据检验。
股票：分析收益和最大回撤，不进行策略回测。

三、手动执行（PowerShell或PyCharm终端）
在解压后的项目目录依次执行：
py -3.12 -m venv .venv
.\\.venv\\Scripts\\python.exe -m pip install -r requirements-tested.txt -e ".[api]"
.\\.venv\\Scripts\\python.exe run_web.py

macOS/Linux可在安装Python 3.12后执行：
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-tested.txt -e ".[api]"
.venv/bin/python run_web.py

四、常见情况
- 不要在压缩包预览窗口中直接运行，必须先完整解压。
- 不要复制发送者的.venv；每台电脑分别创建环境。
- 每个人使用自己的模型Key，密钥不要写进代码或发到群里。
- 127.0.0.1指当前电脑，发送者电脑的网址不能直接当作公开网址分享。
- 端口占用时：python run_web.py --port 8766，然后访问对应端口。
- PNG导出依赖本机Chrome/Edge；缺少导出环境时以告警和实际HTML结果为准。
- HTML文件可双击离线阅读；若要PDF，在报告右上角选择打印/保存为PDF。
- 演示成果是已有计算的只读展示，运行新任务的结果会写入本机artifacts。

五、目录提示
src/mtsa：运行代码；fixtures：教学和公开样例；doc：项目说明；tests：离线测试。
requirements-tested.txt：打包机已验证的主要运行依赖版本，不包含API密钥。
本包保留原项目LICENSE和第三方声明；股票输出为统计分析，不构成投资建议。
'''

INSTALL=r'''@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo [1/2] 创建 Python 3.12 虚拟环境...
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 goto failed
)
echo [2/2] 安装本地项目和依赖，请保持网络连接...
".venv\Scripts\python.exe" -m pip install -r requirements-tested.txt -e ".[api]"
if errorlevel 1 goto failed
echo 安装完成。请双击 2_启动网页.bat。
pause
exit /b 0
:failed
echo 安装未完成。请确认已安装 Python 3.12 及 Python Launcher，并查看上方错误。
pause
exit /b 1
'''
START=r'''@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo 请先双击 1_首次安装.bat。
  pause
  exit /b 1
)
".venv\Scripts\python.exe" run_web.py
pause
'''


def main():
    DEST.mkdir(exist_ok=True)
    label='多源时序分析Agent_分享版_20261205'
    candidate=DEST/label
    serial=1
    while candidate.exists() or candidate.with_suffix('.zip').exists():
        serial+=1
        candidate=DEST/(label+f'_{serial}')
    candidate.mkdir()
    root=candidate/'multi-source-timeseries-analysis'
    root.mkdir()
    files=[ROOT/n for n in ROOT_FILES if (ROOT/n).is_file()]
    for name in FOLDERS:
        for p in (ROOT/name).rglob('*'):
            rel=p.relative_to(ROOT)
            if not p.is_file() or any(x in EXCLUDED or x.endswith('.egg-info') for x in rel.parts):
                continue
            if p.name.startswith('.env') or p.suffix.lower() in ('.pyc','.pyo','.key','.pem','.pfx'):
                continue
            if name=='doc' and p.suffix.lower()!='.md':
                continue
            files.append(p)
    for p in files:
        if p.suffix.lower() in ('.py','.md','.txt','.json','.yml','.yaml','.toml','.ps1','.sh','.html'):
            if KEY_PATTERN.search(p.read_text(encoding='utf8',errors='replace')):
                raise RuntimeError('检测到疑似凭据，已停止打包：'+str(p.relative_to(ROOT)))
        target=root/p.relative_to(ROOT)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,target)
    (root/'先读我_接收方使用说明.txt').write_text(GUIDE,encoding='utf-8-sig')
    (root/'1_首次安装.bat').write_text(INSTALL,encoding='utf8',newline='\r\n')
    (root/'2_启动网页.bat').write_text(START,encoding='utf8',newline='\r\n')
    packages=('numpy','pandas','scipy','statsmodels','plotly','kaleido','pydantic','fastapi','starlette','uvicorn','python-multipart')
    versions={name:importlib.metadata.version(name) for name in packages}
    (root/'requirements-tested.txt').write_text('# 已验证的主要运行依赖；由本地源码安装项目\n'+''.join(f'{n}=={v}\n' for n,v in versions.items()),encoding='utf8')
    examples=root/'演示成果'
    examples.mkdir()
    for folder,title in [('weather_real','天气数据_段落式报告.html'),('stock_factors','股票数据_段落式报告.html')]:
        source=ROOT/'artifacts/reasoning_examples_20261204'/folder/'report_reading.html'
        if source.is_file():
            shutil.copy2(source,examples/title)
    for name in ('final_summary.json','batch.json'):
        source=ROOT/'artifacts/narrative_report_validation_20261205'/name
        if source.is_file():
            (root/'验证记录').mkdir(exist_ok=True)
            shutil.copy2(source,root/'验证记录'/name)
    manifest={'label':'2026-12-05本地开发版','python':sys.version.split()[0],
        'runtime_versions':versions,'excluded':['.git','.venv','.env','artifacts/api/uploads','运行缓存','原始下载缓存'],
        'files':len([p for p in root.rglob('*') if p.is_file()])}
    (root/'分享包信息.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
    archive=candidate.with_suffix('.zip')
    with ZipFile(archive,'w',ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(root.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(candidate))
    print(json.dumps({'zip':str(archive),'folder':str(root),'files':manifest['files']+1,
        'zip_mb':round(archive.stat().st_size/1024**2,2)},ensure_ascii=False))


if __name__=='__main__':
    main()
