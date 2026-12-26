"""模型代码执行器：语法/能力白名单、无密钥子进程、超时由父进程控制。

这是本地原型的约束执行器，不是操作系统安全沙箱；不允许导入、文件和网络操作。
"""
import ast
import contextlib
import io
import json
import sys


CALLS = {
    'abs', 'bool', 'dict', 'enumerate', 'float', 'int', 'len', 'list', 'max',
    'min', 'range', 'round', 'sorted', 'str', 'sum', 'zip', 'slice', 'set', 'tuple',
}
METHODS = set('''DataFrame Series concat to_numeric to_datetime Timedelta Timestamp
    array arange linspace ones zeros zeros_like dot unwrap column_stack stack concatenate asarray where
    isnan isfinite nanmean nanstd nanmedian mean median std var min max sum abs sqrt
    log log1p exp sin cos diff quantile percentile nanquantile polyfit polyval corrcoef
    lstsq pearsonr spearmanr linregress ttest_ind mannwhitneyu chi2_contingency
    welch periodogram find_peaks detrend
    copy dropna fillna interpolate resample groupby agg transform rolling expanding
    shift pct_change cumprod cummax cumsum corr cov describe count nunique unique
    sort_index sort_values reset_index set_index rename reindex astype to_numpy
    tolist to_list to_dict items keys values get head tail round clip between
    notna isna eq ne gt ge lt le all any idxmax idxmin rank value_counts
    add sub mul div join merge assign pivot_table melt drop duplicated drop_duplicates
    isin select_dtypes replace squeeze flatten reshape ravel repeat tile total_seconds append
    isocalendar
    iterrows itertuples to_frame to_series sort pop strftime date
    DatetimeIndex date_range ones_like full full_like
    kruskal f_oneway wilcoxon friedmanchisquare shapiro jarque_bera
    ceil floor trunc sign exp expm1 log10 log2 power square arctan2 isclose allclose
    delete
    nanmin nanmax nansum nanvar nanpercentile kendalltau theilslopes
    pinv solve inv svd norm matrix_rank det eigh eig qr cholesky poly1d nan_to_num histogram bincount
    maximum minimum argmax argmin argsort eye diag triu tril
    sf cdf ppf isf pdf pmf t f norm chi2
'''.split())
ATTRS = METHODS | set('iloc loc index columns shape size empty dt hour minute second microsecond '
                      'day month year dayofweek dayofyear quarter week weekofyear isocalendar '
                      'days_in_month days seconds total_seconds linalg statistic pvalue '
                      'slope intercept rvalue stderr iloc name T real imag pi nan inf'.split())
NODES = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign,
    ast.AugAssign, ast.Expr, ast.If, ast.For, ast.IfExp, ast.ListComp, ast.DictComp,
    ast.comprehension, ast.Call, ast.keyword, ast.Name, ast.Load, ast.Store,
    ast.Constant, ast.Attribute, ast.Subscript, ast.Slice, ast.List, ast.Tuple,
    ast.Dict, ast.Set, ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp, ast.JoinedStr,
    ast.FormattedValue, ast.Starred, ast.Continue, ast.Break, ast.Pass,
    ast.GeneratorExp, ast.SetComp,
    ast.operator, ast.unaryop, ast.cmpop, ast.boolop,
)


def check_code(code, columns=()):
    if len(code) > 24000 or len(code.splitlines()) > 300:
        raise ValueError('代码上限为300行、24000字符')
    tree = ast.parse(code)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError('只能定义一个 analyze(df) 函数')
    fn = tree.body[0]
    if (fn.name != 'analyze' or fn.decorator_list or fn.returns or fn.type_params
            or len(fn.args.args) != 1 or fn.args.args[0].arg != 'df'
            or fn.args.args[0].annotation or fn.args.defaults or fn.args.kwonlyargs
            or fn.args.vararg or fn.args.kwarg or fn.args.posonlyargs):
        raise ValueError('函数签名必须是 def analyze(df):')
    column_names = set(columns) | {node.slice.value for node in ast.walk(tree)
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, str)}

    class ColumnAccess(ast.NodeTransformer):
        def visit_Attribute(self, node):
            self.generic_visit(node)
            if not node.attr.startswith('_') and node.attr not in ATTRS and node.attr in column_names:
                return ast.copy_location(ast.Subscript(value=node.value,
                    slice=ast.Constant(node.attr), ctx=node.ctx), node)
            return node

    tree = ast.fix_missing_locations(ColumnAccess().visit(tree))
    fn = tree.body[0]
    helpers = {node.name for node in ast.walk(fn) if isinstance(node, ast.FunctionDef) and node is not fn}
    if any(name.startswith('_') or name == 'analyze' for name in helpers):
        raise ValueError('辅助函数需使用公开名称，不能覆盖analyze')
    for node in ast.walk(tree):
        if not isinstance(node, NODES):
            raise ValueError(f'不允许的语法：{type(node).__name__}')
        if isinstance(node, ast.FunctionDef) and node is not fn:
            if node.decorator_list or node.type_params:
                raise ValueError('辅助函数不允许装饰器或类型参数')
        if isinstance(node, ast.Name) and node.id.startswith('_') and node.id != '_':
            raise ValueError('不允许私有名称')
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and '__' in node.value:
            raise ValueError('不允许双下划线访问')
        if isinstance(node, ast.Attribute) and node.attr not in ATTRS:
            raise ValueError(f'属性不在计算白名单：{node.attr}')
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr in ('agg', 'transform'):
                # pandas 的字符串聚合会动态查找方法，不能借此绕过属性白名单。
                # 支持：'mean' / ['mean','std'] / {'列': ['mean']} / 命名聚合 col=('temperature','mean')。
                safe_aggregates = {'mean', 'sum', 'first', 'last', 'min', 'max', 'std',
                                   'median', 'count', 'size', 'nunique', 'var'}

                def agg_names(value):
                    if isinstance(value, str):
                        return [value]
                    if isinstance(value, dict):
                        out = []
                        for item in value.values():
                            out.extend(agg_names(item))
                        return out
                    if isinstance(value, list):
                        out = []
                        for item in value:
                            out.extend(agg_names(item))
                        return out
                    if isinstance(value, tuple):
                        if len(value) == 2:
                            # (列名, 聚合名或聚合名列表)：只校验聚合名
                            return agg_names(value[1])
                        if all(isinstance(item, str) for item in value):
                            return list(value)
                        out = []
                        for item in value:
                            out.extend(agg_names(item))
                        return out
                    raise ValueError('agg/transform仅接受固定聚合名称')

                names = []
                if node.args:
                    try:
                        aggregate = ast.literal_eval(node.args[0])
                    except (ValueError, SyntaxError):
                        raise ValueError('agg/transform 仅接受字面量聚合（如 mean、[\'mean\',\'std\'] 或 temperature_mean=(\'temperature\',\'mean\')）；不允许 lambda、变量或表达式') from None
                    names.extend(agg_names(aggregate))
                for keyword in node.keywords:
                    if keyword.arg is None:
                        raise ValueError('agg/transform 不接受 ** 展开参数')
                    try:
                        aggregate = ast.literal_eval(keyword.value)
                    except (ValueError, SyntaxError):
                        raise ValueError('agg/transform 仅接受字面量聚合（如 mean、[\'mean\',\'std\'] 或 temperature_mean=(\'temperature\',\'mean\')）；不允许 lambda、变量或表达式') from None
                    names.extend(agg_names(aggregate))
                if not names:
                    raise ValueError('agg/transform 必须指定聚合名称')
                for name in names:
                    if not isinstance(name, str) or name not in safe_aggregates:
                        raise ValueError(f'聚合方法不在白名单：{name!r}')
            if isinstance(node.func, ast.Name):
                if node.func.id not in CALLS | helpers:
                    raise ValueError(f'函数不在白名单：{node.func.id}')
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr not in METHODS:
                    raise ValueError(f'方法不在白名单：{node.func.attr}')
            else:
                raise ValueError('不允许动态调用')
    return tree


def main():
    import os
    import threading
    payload = json.loads(sys.stdin.read())
    # 父分析进程被取消时也能自行退出，避免留下失去父进程超时控制的计算。
    watchdog = threading.Timer(min(float(payload.get('execution_timeout_s', 20)), 20)+1,
                               lambda: os._exit(124))
    watchdog.daemon = True
    watchdog.start()
    import math
    import numpy as np
    import pandas as pd
    from scipy import signal, stats

    frame = pd.read_json(io.StringIO(payload['frame']), orient='split')
    if payload['datetime_index']:
        frame.index = pd.to_datetime(frame.index)
    tree = check_code(payload['code'], frame.columns)
    import builtins
    def library_import(name, globals=None, locals=None, fromlist=(), level=0):
        # NumPy/Pandas的部分日期/线性代数C扩展会从调用者builtins延迟导入。
        # 模型AST仍禁止import和任何私有名称，钩子仅支持计算库内部所需导入。
        if name.split('.')[0] not in {'numpy', 'pandas', 'scipy', 'datetime', 'math',
                                      'time', 'calendar', 'collections', 'numbers', 'functools'}:
            raise ValueError(f'不允许计算库之外的导入：{name}')
        return builtins.__import__(name, globals, locals, fromlist, level)
    scope = {'__builtins__': {k: getattr(builtins, k) for k in CALLS},
             'pd': pd, 'np': np, 'stats': stats, 'signal': signal}
    scope['__builtins__']['__import__'] = library_import
    # 不把模型的 stdout 当作结构化结果，避免混淆协议。
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(tree, '<model-analysis>', 'exec'), scope)
        output = scope['analyze'](frame.copy())

    def scalar(value):
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, (pd.Timestamp, pd.Timedelta)):
            return str(value)
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError('结果含NaN/Infinity，必须说明样本不足或返回null')
        raise TypeError(f'结果必须是JSON类型：{type(value).__name__}')

    encoded = json.dumps(output, ensure_ascii=False, default=scalar, allow_nan=False)
    if len(encoded) > 500000:
        raise ValueError('结果超过500000字符，请汇总或降采样')
    print(encoded)


if __name__ == '__main__':
    # -I 会忽略PYTHONIOENCODING；Windows管道必须显式约定UTF-8。
    sys.stdin.reconfigure(encoding='utf8')
    sys.stdout.reconfigure(encoding='utf8')
    sys.stderr.reconfigure(encoding='utf8')
    try:
        main()
    except Exception as exc:
        print(json.dumps({'worker_error': f'{type(exc).__name__}: {exc}'}, ensure_ascii=False))
        sys.exit(1)
