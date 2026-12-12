"""
第五篇 · 模拟引擎：第四篇 simlib.simulate_fast 加"每次模拟各自的起始星期"（映射表 v1.0 第 2.3 节）

eICU 没有日期和星期。映射表规定：每次模拟为病人独立抽取起始星期（7 天等概率），钟点过当地零点时星期加一。
第四篇的引擎在每个整点对全部模拟只用一个周末值。这里读取第四篇引擎的源代码，只做三处文字替换，生成
simulate_fast_wk：
  1. 函数名与参数：增加 wd0（长度 n 的起始星期数组，0 = 星期一）；wd0 为 None 时与原函数完全相同
  2. 计算每个整点距入科当地日的天数 day_off
  3. 去向模块的输入 weekend：wd0 为 None 时用原来的标量；否则为 ((wd0 + day_off[k]) % 7) >= 5，逐次模拟不同
另有 wk_const（敏感性分析 S3：全部按工作日 / 全部按周末），为 None 时不起作用。
去向模块（C1，L1 查表）本来就支持逐个模拟不同的取值；其他模块不使用周末。随机数的使用顺序完全不变。
等价性在 MIMIC 上核对（17_simulate_and_predict.py --check）：所有模拟取病人实际入院日的星期时，
结果必须与原函数逐位相同。
"""
import inspect
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
P4 = HERE.parent / "09_icu_simulator" / "simulator"
if str(P4) not in sys.path:
    sys.path.insert(0, str(P4))
import simlib as S  # noqa: E402

_src = inspect.getsource(S.simulate_fast)
_REPL = [
    ("def simulate_fast(pat, start, fm, n, rng, maxh=720, skip_first_update=False, never_lose=False):",
     "def simulate_fast_wk(pat, start, fm, n, rng, maxh=720, skip_first_update=False, never_lose=False, wd0=None,"
     " wk_const=None):"),
    ("    clock_all, wkend_all = np.asarray(hours.hour) // 4, np.asarray(hours.dayofweek) >= 5\n",
     "    clock_all, wkend_all = np.asarray(hours.hour) // 4, np.asarray(hours.dayofweek) >= 5\n"
     "    day_off = np.asarray((hours.normalize() - hours[0].normalize()).days)\n"),
    ('"weekend": bool(wkend_all[k0])',
     '"weekend": (bool(wk_const) if wk_const is not None else (bool(wkend_all[k0]) if wd0 is None else '
     '((wd0[idx] + day_off[k0]) % 7) >= 5))'),
]
for a, b in _REPL:
    assert _src.count(a) == 1, f"第四篇引擎源代码与预期不同，替换失败：{a[:60]}"
    _src = _src.replace(a, b)
_ns = dict(vars(S))
exec(compile(_src, "<p5_engine.simulate_fast_wk>", "exec"), _ns)  # noqa: S102
simulate_fast_wk = _ns["simulate_fast_wk"]
SOURCE = _src
