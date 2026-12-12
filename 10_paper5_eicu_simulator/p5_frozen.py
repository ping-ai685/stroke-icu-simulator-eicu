"""
第五篇 · 载入第四篇冻结模型（每次运行都用这里，包括每个并行进程）

做法（实施记录 2026-11-12，第 2.2 节核对的处理）：
  1. 用第四篇代码在 MIMIC 建模集上确定性重建（同一设定、同一种子）。重建只恢复已确定的结构、变量、超参数、
     迭代次数、预处理和校准过程，不重新选择任何东西。
  2. 两个弹性网模块（D2 当前状态 0、3）：saga 求解器在第四篇中没有固定随机种子，重建出的系数与冻结文件有约
     1e-3 的差别。这里把冻结文件中的系数、截距和标准化参数写回模型对象，所以使用的就是第四篇冻结的模型。
     引擎（GenericModule）按引用使用这些对象，写回后引擎同步生效。
  3. 核对：全部 logistic / 弹性网参数与冻结文件差 = 0；LightGBM 模块与冻结文件逐字节相同；直接基线 GBM 逐字节
     相同、GRU 参数逐位相同。任何一项不满足即报错，不返回模型。
设计矩阵信息（patsy，含样条结点）不能序列化，所以不保存模型对象，每次运行重建（约 2–3 分钟）。

注意载入顺序：先 torch，再 LightGBM（与第四篇 51_temporal_validation.py 相同），否则两套 OpenMP 库会死锁。
"""
import sys
from pathlib import Path

import numpy as np
import torch  # noqa: F401  先于 LightGBM 载入
import lightgbm as lgb  # noqa: E402

HERE = Path(__file__).resolve().parent
P4 = HERE.parent / "09_icu_simulator" / "simulator"
if str(P4) not in sys.path:
    sys.path.insert(0, str(P4))
import final_lib as F  # noqa: E402
import simlib as S  # noqa: E402

WORK = P4 / "work"
FROZEN = WORK / "frozen"
_CACHE = {}


def tag_of(name):          # 与第四篇 51_temporal_validation.py 的冻结文件命名规则相同
    return name.split("（")[0].split(" ")[0] + (name[name.find("状态"):-1].replace(" ", "") if "状态" in name else "")


def _lr(mod):
    return mod.mod.m if hasattr(mod, "mod") else mod.m


def _restore_and_check(raw, tmpdir):
    """配置 A：弹性网写回冻结参数；全部模块与冻结文件核对。返回核对记录。"""
    rec = []
    for name, (pick, mod) in raw.items():
        tag = tag_of(name)
        if pick == "L3":
            tmp = Path(tmpdir) / f"_chk_{tag}.txt"
            mod.b.save_model(str(tmp))
            same = tmp.read_bytes() == (FROZEN / f"{tag}_lightgbm.txt").read_bytes()
            tmp.unlink()
            if not same:
                raise RuntimeError(f"{name}：LightGBM 模型与冻结文件不同")
            rec.append((name, pick, "逐字节相同"))
            continue
        z = np.load(FROZEN / f"{tag}_{'elasticnet' if pick == 'L2' else 'logistic'}.npz")
        m = _lr(mod)
        if pick == "L2":
            before = float(np.abs(m.coef_ - z["coef"]).max())
            m.coef_, m.intercept_ = z["coef"].copy(), z["intercept"].copy()
            mod.mu, mod.sd = z["mu"].copy(), z["sd"].copy()
            rec.append((name, pick, f"写回冻结参数（重建差 {before:.2e}）"))
        d = max(float(np.abs(m.coef_ - z["coef"]).max()), float(np.abs(m.intercept_ - z["intercept"]).max()))
        if pick == "L2":
            d = max(d, float(np.abs(mod.mu - z["mu"]).max()), float(np.abs(mod.sd - z["sd"]).max()))
        if d != 0:
            raise RuntimeError(f"{name}：参数与冻结文件差 {d}")
        if pick == "L1":
            rec.append((name, pick, "参数差 0"))
    return rec


def load(config="A", T=None, tmpdir=None):
    """返回 (引擎模块字典, 原始模型字典, 核对记录, 数据表)。config：'A' 冻结配置；'B' 全部 L1。"""
    key = config
    if key in _CACHE:
        return _CACHE[key]
    T = S.load_tables(WORK) if T is None else T
    fm, raw = F.build(config, T)
    import tempfile
    tmpdir = tmpdir or tempfile.mkdtemp(prefix="p5chk_")      # 每个进程各用一个临时目录，避免并行时文件冲突
    if config == "A":
        rec = _restore_and_check(raw, tmpdir)
    else:
        rec = [(n, p, "全部 L1，无冻结文件；确定性已在 09 核对") for n, (p, _) in raw.items()]
    _CACHE[key] = (fm, raw, rec, T)
    return _CACHE[key]


def load_baselines(dev_lm, tmpdir=None):
    """重建直接基线并核对 GBM、GRU 与冻结文件一致。"""
    import baseline_lib as BL
    import pickle
    import selection_lib as L
    spec_b = pickle.load(open(WORK / "baselines_spec.pkl", "rb"))
    torch.manual_seed(L.SEED1)
    base = BL.fit_baselines(dev_lm, spec_b)
    import tempfile
    tmp = Path(tmpdir or tempfile.mkdtemp(prefix="p5chk_")) / "_chk_gbm.txt"
    base["GBM"].b.save_model(str(tmp))
    same = tmp.read_bytes() == (FROZEN / "baseline_GBM_lightgbm.txt").read_bytes()
    tmp.unlink()
    sd_new, sd_old = base["GRU"][0].state_dict(), torch.load(FROZEN / "baseline_GRU.pt")
    same_g = set(sd_new) == set(sd_old) and all(torch.equal(sd_new[k], sd_old[k]) for k in sd_old)
    if not (same and same_g):
        raise RuntimeError(f"直接基线与冻结文件不同：GBM {same}，GRU {same_g}")
    return base
