"""按已保存代码复算成功步骤，不调用模型，不改写原报告和结果。"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))


def replay(result_path):
    import pandas as pd
    from mtsa.code_agent import execute_code
    result_path = Path(result_path).resolve()
    folder = result_path.parent
    result = json.loads(result_path.read_text(encoding='utf8'))
    trace = result['data']['research']
    prepared = folder/'clean_data.csv'
    recorded = next(a['sha1'] for a in result['artifacts'] if a['artifact_id'] == 'clean_data')
    if hashlib.sha1(prepared.read_bytes()).hexdigest() != recorded:
        raise ValueError('准备数据哈希不一致，停止复算')
    frame = pd.read_csv(prepared, index_col=0, parse_dates=True)
    checks = []
    for step in trace['steps']:
        if step['outcome'] != 'ok':
            continue
        code = step['code']
        if hashlib.sha256(code.encode()).hexdigest() != step['code_sha256']:
            raise ValueError('保存的代码哈希不一致')
        output = execute_code(code, frame)
        checks.append({'step': step['id'], 'matches_saved_result': output == step['result']})
    return {'model_called': False, 'checks': checks,
            'ok': bool(checks) and all(c['matches_saved_result'] for c in checks)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result_json')
    args = parser.parse_args()
    result = replay(args.result_json)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
