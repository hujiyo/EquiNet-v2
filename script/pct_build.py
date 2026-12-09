"""为某个快照 run 构建逐轮「当日横截面百分位」。

run 目录约定（`python src/train.py --label <name> --record-snapshots` 产生）：
    out/<label>/snapshots/index.npz
    out/<label>/snapshots/train_logits/epNNN.npy
    out/<label>/snapshots/val_logits/epNNN.npy

本脚本把同一预测日内、同一池子的原始 logits 排序取分位，写成 float32 memmap：
    out/<label>/pct/train_pct.npy   形状 (轮数, 训练池样本数)
    out/<label>/pct/val_pct.npy     形状 (轮数, 验证集保留样本数)

行序与 ``index.npz`` 一致：训练池按池顺序，验证集按 ``val_kept_index``；第 k 行对应
ep{k+1}（轮次必须是连续的 1..N，缺轮直接报错，避免行序与轮次错位）。
取值 [0,1]，跨轮可比；原始 logit 与 sigmoid 概率的绝对值会随训练漂移，不能跨轮比较。

先写临时文件、完成后原子改名，中途中断不会留下「形状正确但内容残缺」的成品；覆盖已有成品前
先确认它可被替换（Windows 下被占用会立刻报错，不白算一遍）。

用法：
    python script/pct_build.py --run out/snap60
"""
import argparse
import os
import sys

import numpy as np


def daily_pct(values, dates):
    """按预测日分组的当日百分位（0~1）；并列按排序位置处理，误差可忽略。"""
    order = np.lexsort((values, dates))
    sd = dates[order]
    starts = np.flatnonzero(np.r_[True, sd[1:] != sd[:-1]])
    counts = np.diff(np.r_[starts, len(order)])
    pos = np.arange(len(order), dtype=np.float64) - np.repeat(starts, counts)
    pct = (pos + 0.5) / np.repeat(counts, counts)
    out = np.empty(len(values), dtype=np.float32)
    out[order] = pct
    return out


def epochs_of(directory):
    """列出 logits 目录里的轮次号，并要求从 1 开始连续，缺轮直接报错。"""
    names = [f for f in os.listdir(directory) if f.startswith('ep') and f.endswith('.npy')]
    nums = sorted(int(f[2:5]) for f in names)
    if nums and nums != list(range(1, len(nums) + 1)):
        missing = [e for e in range(1, nums[-1] + 1) if e not in nums]
        raise ValueError(f'{directory} 的轮次不连续：缺 ep{missing[0]:03d}'
                         f'{" 等" if len(missing) > 1 else ""}；先补齐或清理 logits 再构建')
    return nums


def ensure_replaceable(path):
    """已有成品文件时，构建前先确认它可被替换；Windows 下被占用就立刻失败，不白算一遍。"""
    if os.name != 'nt':
        return
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                     ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p]
    kernel32.CreateFileW.restype = ctypes.c_void_p
    delete_access = 0x00010000           # DELETE：能否删除/改名，正是 os.replace 需要的权限
    share_all = 0x7                      # FILE_SHARE_READ | WRITE | DELETE
    open_existing = 3
    attribute_normal = 0x80
    handle = kernel32.CreateFileW(path, delete_access, share_all, None,
                                  open_existing, attribute_normal, None)
    invalid = ctypes.c_void_p(-1).value
    if handle in (None, invalid):
        err = ctypes.get_last_error()
        raise RuntimeError(f'{path} 当前无法替换（Windows 错误 {err}）；'
                           f'若查看器正在运行，先停服务再重建')
    kernel32.CloseHandle(ctypes.c_void_p(handle))


def build_one(run_dir, which, force):
    snap = os.path.join(run_dir, 'snapshots')
    index = np.load(os.path.join(snap, 'index.npz'))
    if which == 'train':
        dates = index['train_date'].astype(np.int64)
        logit_dir = os.path.join(snap, 'train_logits')
        out_name = 'train_pct.npy'
        n = len(dates)
    else:
        dates = index['val_date'][index['val_kept_index']].astype(np.int64)
        logit_dir = os.path.join(snap, 'val_logits')
        out_name = 'val_pct.npy'
        n = len(dates)

    epochs = epochs_of(logit_dir)
    if not epochs:
        raise FileNotFoundError(f'{logit_dir} 里没有 epNNN.npy，无法构建')

    out_dir = os.path.join(run_dir, 'pct')
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, out_name)
    shape = (len(epochs), n)

    if os.path.exists(out_path) and not force:
        old = np.load(out_path, mmap_mode='r')
        if old.shape != shape:
            raise ValueError(f'{out_path} 形状 {old.shape} 与当前 run 的 {shape} 不一致，用 --force 重建')
        print(f'  {which}: 已存在 {old.shape}，跳过（--force 重建）', flush=True)
        return out_path

    if os.path.exists(out_path):
        ensure_replaceable(out_path)

    print(f'  {which}: {len(epochs)} 轮 × {n:,} 样本 → {out_path}', flush=True)
    tmp_path = out_path + '.tmp.npy'
    pct = np.lib.format.open_memmap(tmp_path, mode='w+', dtype=np.float32, shape=shape)
    try:
        for k, ep in enumerate(epochs):
            path = os.path.join(logit_dir, f'ep{ep:03d}.npy')
            logits = np.load(path).astype(np.float32)
            if logits.shape[0] != n:
                raise ValueError(f'{path} 行数 {logits.shape[0]} 与身份表 {n} 不一致')
            pct[k] = daily_pct(logits, dates)
            if (k + 1) % 10 == 0 or k == 0:
                print(f'    {k + 1}/{len(epochs)} (ep{ep:03d})', flush=True)
        pct.flush()
    except BaseException:
        del pct
        os.unlink(tmp_path)
        raise
    del pct
    try:
        os.replace(tmp_path, out_path)
    except OSError as exc:
        os.unlink(tmp_path)
        raise RuntimeError(f'无法替换 {out_path}：{exc}；若查看器正在运行，先停服务再重建') from exc
    return out_path


def main():
    ap = argparse.ArgumentParser(description='构建快照 run 的逐轮当日百分位')
    ap.add_argument('--run', required=True, help='run 目录，例如 out/snap60')
    ap.add_argument('--which', choices=('both', 'train', 'val'), default='both')
    ap.add_argument('--force', action='store_true', help='已存在时重建（形状不一致必须重建）')
    args = ap.parse_args()

    run_dir = os.path.abspath(args.run)
    if not os.path.exists(os.path.join(run_dir, 'snapshots', 'index.npz')):
        raise FileNotFoundError(f'{run_dir} 不是快照 run：缺 snapshots/index.npz')

    print(f'构建百分位: {run_dir}', flush=True)
    for which in (('train', 'val') if args.which == 'both' else (args.which,)):
        build_one(run_dir, which, args.force)
    print('完成。', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
