"""本地可视化服务：快照 run 的逐轮百分位轨迹 + 日线窗口。

数据源（全部只读）：
  out/<label>/snapshots/index.npz            样本身份（代码、预测日、标签）
  out/<label>/snapshots/*_logits/epNNN.npy   逐轮原始 logits（轮数即轨迹长度）
  out/<label>/pct/{train,val}_pct.npy        逐轮当日横截面百分位（pct_build.py 生成）
  ../equinet-data-manager/data/equinet.db    日线（K 线下边栏）

百分位由 pct_build.py 生成：同一天内把同一池子的 logits 排序取分位，取值 [0,1]，跨轮可比；
原始 logit 与 sigmoid 概率的绝对值跨轮不可比，所以纵轴不用它们。轮次从 logits 目录读出，
pct 的行序与之一一对应（第 k 行 = ep{k+1}），启动时形状对不上会直接报错。

用法：
    python script/snapshot_trajectory_app.py --port 8771
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import os
import sqlite3
import threading
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

from pct_build import epochs_of

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
WORKSPACE = os.path.dirname(REPO)

RUN_ROOT = os.path.join(REPO, 'out')
DB_PATH = os.path.join(WORKSPACE, 'equinet-data-manager', 'data', 'equinet.db')

SPLITS = ('train', 'val')
POOLS = ('all', 'pos', 'neg', 'head99', 'head999', 'hard_pos', 'false_pos', 'lost_pos', 'never_pos')
HI = 0.9           # 强信号区：当日百分位 >= 0.9
EARLY = 4          # 0-based -> ep5
CATEGORY_NAMES = ['easy_pos', 'hard_pos', 'lost_pos', 'never_pos',
                  'easy_neg', 'hard_neg', 'false_pos', 'late_neg']

# 快照窗口：45 根日线，最后一根 = 预测日；标签读其后 1~3 个交易日。
WIN = 45
KLINE_BEFORE = 60
KLINE_AFTER = 60


class Split:
    """一个池子的样本身份表。"""

    def __init__(self, codes, stock_idx, start_idx, dates, labels, returns):
        self.codes = codes
        self.stock_idx = stock_idx
        self.start_idx = start_idx
        self.dates = dates
        self.labels = labels
        self.returns = returns
        self.n = len(dates)
        self.fingerprint = hashlib.sha1(
            stock_idx.tobytes() + start_idx.tobytes() + dates.tobytes()).hexdigest()


class Run:
    """一次训练 run 的全部只读数据。"""

    def __init__(self, label, run_dir):
        self.label = label
        self.dir = run_dir
        snap = os.path.join(run_dir, 'snapshots')
        idx = np.load(os.path.join(snap, 'index.npz'))
        self.splits = {
            'train': Split(idx['train_codes'], idx['train_stock_idx'], idx['train_start_idx'],
                           idx['train_date'], idx['train_label'], idx['train_return']),
            'val': Split(idx['val_codes'],
                         idx['val_stock_idx'][idx['val_kept_index']],
                         idx['val_start_idx'][idx['val_kept_index']],
                         idx['val_date'][idx['val_kept_index']],
                         idx['val_label'][idx['val_kept_index']],
                         idx['val_return'][idx['val_kept_index']]),
        }
        self.pct = {}
        self.epochs = {}
        for split in SPLITS:
            logit_dir = os.path.join(snap, f'{split}_logits')
            path = os.path.join(run_dir, 'pct', f'{split}_pct.npy')
            has_pct = os.path.exists(path)
            if not os.path.isdir(logit_dir):
                if has_pct:
                    raise RuntimeError(f'{label}/{split} 有 pct 但缺少 {logit_dir}，无法核对轮次')
                epochs = []
            else:
                try:
                    epochs = epochs_of(logit_dir)
                except ValueError as exc:
                    raise RuntimeError(f'{label}/{split}: {exc}') from exc
                if has_pct and not epochs:
                    raise RuntimeError(f'{label}/{split} 有 pct 但 {logit_dir} 里没有 epNNN.npy，无法核对轮次')
            if has_pct:
                mm = np.load(path, mmap_mode='r')
                expected = (len(epochs), self.splits[split].n)
                if mm.shape != expected:
                    raise RuntimeError(
                        f'{label}/{split} 的 pct 形状 {mm.shape} 与 logits/样本身份 {expected} 不一致；'
                        f'重建：python script/pct_build.py --run {run_dir} --which {split} --force')
                self.pct[split] = mm
            else:
                self.pct[split] = None
            self.epochs[split] = epochs
        self.mtime = os.path.getmtime(os.path.join(snap, 'index.npz'))

    def has_pct(self, split):
        return self.pct[split] is not None

    def n_epochs(self, split):
        return len(self.epochs[split]) if self.has_pct(split) else 0

    def early_index(self, split):
        """ep5 在 pct 里的行号；轮数不足时报错，而不是退化成别的轮次。"""
        if EARLY + 1 > len(self.epochs[split]):
            raise ValueError(f'{self.label}/{split} 只有 {len(self.epochs[split])} 轮，'
                             f'分类口径需要 ep{EARLY + 1}')
        return EARLY

    def describe(self):
        return {
            'label': self.label,
            'mtime': self.mtime,
            'n_train': self.splits['train'].n,
            'n_val': self.splits['val'].n,
            'n_epochs': {s: self.n_epochs(s) for s in SPLITS},
            'has_pct': {s: self.has_pct(s) for s in SPLITS},
        }


class Store:
    """run 注册表 + 分类缓存。"""

    def __init__(self) -> None:
        self.runs: dict[str, Run] = {}
        for name in sorted(os.listdir(RUN_ROOT)):
            run_dir = os.path.join(RUN_ROOT, name)
            if os.path.isfile(os.path.join(run_dir, 'snapshots', 'index.npz')):
                self.runs[name] = Run(name, run_dir)
        if not self.runs:
            raise RuntimeError(f'{RUN_ROOT} 下没有快照 run（缺 snapshots/index.npz）')
        self.order = sorted(self.runs)
        self.lock = threading.Lock()
        self._cat: dict[tuple[str, str], np.ndarray] = {}

    def default_run(self) -> str:
        for label in self.order:
            if self.runs[label].has_pct('train') and self.runs[label].has_pct('val'):
                return label
        return self.order[0]

    def other_run(self, label: str, split: str) -> str | None:
        """与给定 run 样本身份完全一致、轮数相同且百分位可用的另一个 run（用于虚线对照）。"""
        base = self.runs[label].splits[split].fingerprint
        for cand in self.order:
            if cand == label:
                continue
            run = self.runs[cand]
            if run.has_pct(split) and run.splits[split].fingerprint == base \
                    and run.splits[split].n == self.runs[label].splits[split].n \
                    and run.n_epochs(split) == self.runs[label].n_epochs(split):
                return cand
        return None

    def get(self, label: str) -> Run:
        if label not in self.runs:
            raise ValueError(f'没有这个 run: {label}（可用: {", ".join(self.order)}）')
        return self.runs[label]

    def categories(self, label: str, split: str) -> np.ndarray:
        key = (label, split)
        if key not in self._cat:
            run = self.runs[label]
            pct = run.pct[split]
            if pct is None:
                raise ValueError(f'{label}/{split} 没有百分位')
            early = run.early_index(split)
            zone_e = np.asarray(pct[early]) >= HI
            zone_f = np.asarray(pct[-1]) >= HI
            pos = run.splits[split].labels >= 0.5
            cat = np.empty(pos.shape, dtype=np.int8)
            cat[pos & zone_e & zone_f] = 0
            cat[pos & ~zone_e & zone_f] = 1
            cat[pos & zone_e & ~zone_f] = 2
            cat[pos & ~zone_e & ~zone_f] = 3
            cat[~pos & ~zone_e & ~zone_f] = 4
            cat[~pos & zone_e & ~zone_f] = 5
            cat[~pos & zone_e & zone_f] = 6
            cat[~pos & ~zone_e & zone_f] = 7
            self._cat[key] = cat
        return self._cat[key]

    def pool_candidates(self, label: str, split: str, pool: str) -> np.ndarray:
        run = self.runs[label]
        sp = run.splits[split]
        if pool == 'all':
            return np.arange(sp.n, dtype=np.int64)
        if pool == 'pos':
            return np.flatnonzero(sp.labels > 0.5)
        if pool == 'neg':
            return np.flatnonzero(sp.labels <= 0.5)
        final = np.asarray(run.pct[split][-1])
        if pool == 'head99':
            return np.flatnonzero(final >= 0.99)
        if pool == 'head999':
            return np.flatnonzero(final >= 0.999)
        if pool in ('hard_pos', 'false_pos', 'lost_pos', 'never_pos'):
            return np.flatnonzero(self.categories(label, split) == CATEGORY_NAMES.index(pool))
        raise ValueError(f'未知抽样池: {pool}')

    def column(self, label: str, split: str, indices: np.ndarray) -> np.ndarray:
        mm = self.runs[label].pct[split]
        rows = [np.asarray(mm[k, indices], dtype=np.float32) for k in range(mm.shape[0])]
        return np.stack(rows, axis=1)


STORE: Store | None = None

_DB: sqlite3.Connection | None = None
_DB_LOCK = threading.Lock()


def open_db() -> None:
    global _DB
    _DB = sqlite3.connect(f'file:{DB_PATH}?mode=ro', uri=True, check_same_thread=False)
    _DB.execute('pragma query_only=1')


def load_kline(label: str, split: str, row: int) -> dict:
    """取该样本的日线：窗口前 60 根 + 45 根窗口 + 窗口后 60 根。"""
    assert STORE is not None and _DB is not None
    run = STORE.get(label)
    if split not in SPLITS:
        raise ValueError(f'未知数据池: {split}')
    sp = run.splits[split]
    if not 0 <= row < sp.n:
        raise ValueError(f'样本下标越界: {row}')
    if not run.has_pct(split):
        raise ValueError(f'{label} 的 {split} 还没有百分位：先跑 python script/pct_build.py --run out/{label}')
    code = str(sp.codes[sp.stock_idx[row]])
    anchor = int(sp.dates[row])

    with _DB_LOCK:
        rows = _DB.execute(
            'select date, open_adj, high_adj, low_adj, close_adj, volume '
            'from stock_daily where stock_code=? order by date', (code,)
        ).fetchall()

    if not rows:
        raise ValueError(f'行情库中没有 {code} 的日线')
    dates = [r[0] for r in rows]
    pos = bisect.bisect_left(dates, anchor)
    if pos >= len(dates) or dates[pos] != anchor:
        raise ValueError(f'{code} 在 {anchor} 没有日线，无法对齐快照窗口')

    win_start = pos - WIN + 1
    if win_start < 0:
        raise ValueError(f'{code} 在 {anchor} 之前的日线不足 {WIN} 根，与模型输入窗口不一致')
    a = max(0, win_start - KLINE_BEFORE)
    b = min(len(rows), pos + KLINE_AFTER + 1)
    picked = rows[a:b]
    for r in picked:
        if any(r[j] is None for j in (1, 2, 3, 4, 5)):
            raise ValueError(f'{code} 在 {r[0]} 的复权行情或成交量有空值，无法绘制 K 线')
    candles = [[int(r[0]), round(float(r[1]), 3), round(float(r[2]), 3),
                round(float(r[3]), 3), round(float(r[4]), 3), round(float(r[5]), 0)]
               for r in picked]

    return {
        'run': label,
        'code': code,
        'date': anchor,
        'label': int(sp.labels[row] > 0.5),
        'cat': CATEGORY_NAMES[int(STORE.categories(label, split)[row])],
        'candles': candles,
        'win': [win_start - a, pos - a],
    }


def build_batch(label: str, split: str, pool: str, n: int, salt: int) -> dict:
    assert STORE is not None
    run = STORE.get(label)
    if not run.has_pct(split):
        raise ValueError(f'{label} 的 {split} 还没有百分位：先跑 python script/pct_build.py --run out/{label}')
    cand = STORE.pool_candidates(label, split, pool)
    take = min(n, len(cand))
    rng = np.random.default_rng(salt)
    picked = np.sort(cand[rng.choice(len(cand), size=take, replace=False)])
    other = STORE.other_run(label, split)
    with STORE.lock:
        pct = STORE.column(label, split, picked)
        pct_other = STORE.column(other, split, picked) if other else None
    cat_table = STORE.categories(label, split)
    sp = run.splits[split]

    items = []
    for r, gi in enumerate(picked.tolist()):
        traj = pct[r]
        items.append({
            'i': gi,
            'code': str(sp.codes[sp.stock_idx[gi]]),
            'date': int(sp.dates[gi]),
            'label': int(sp.labels[gi] > 0.5),
            'cat': CATEGORY_NAMES[int(cat_table[gi])],
            'final': round(float(traj[-1]), 4),
            'pct': [round(float(v), 4) for v in traj],
            'pct_other': [round(float(v), 4) for v in pct_other[r]] if pct_other is not None else None,
        })
    return {
        'run': label,
        'other_run': other,
        'split': split,
        'pool': pool,
        'pool_size': int(len(cand)),
        'n': len(items),
        'epochs': run.epochs[split],
        'categories': CATEGORY_NAMES,
        'items': items,
    }


HTML_PATH = os.path.join(HERE, 'trajectory_app.html')


class Handler(BaseHTTPRequestHandler):
    server_version = 'snapview/2.0'

    def log_message(self, fmt, *args):  # 安静模式：只记录 4xx/5xx
        if args and str(args[1])[:1] in ('4', '5'):
            print(f'[snapview] {fmt % args}', flush=True)

    def _send(self, status, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status, payload) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode()
        self._send(status, body, 'application/json; charset=utf-8')

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        q = parse_qs(parsed.query)
        if parsed.path in ('/', '/index.html'):
            with open(HTML_PATH, 'rb') as f:
                self._send(HTTPStatus.OK, f.read(), 'text/html; charset=utf-8')
            return

        try:
            if parsed.path == '/api/runs':
                payload = {
                    'default': STORE.default_run(),
                    'runs': [STORE.runs[l].describe() for l in STORE.order],
                    'categories': CATEGORY_NAMES,
                }
            elif parsed.path == '/api/batch':
                label = q.get('run', [STORE.default_run()])[0]
                split = q.get('split', ['train'])[0]
                pool = q.get('pool', ['all'])[0]
                n = max(1, min(1000, int(q.get('n', ['100'])[0])))
                salt = int(q.get('salt', ['0'])[0])
                if split not in SPLITS:
                    raise ValueError(f'未知数据池: {split}')
                if pool not in POOLS:
                    raise ValueError(f'未知抽样池: {pool}')
                payload = build_batch(label, split, pool, n, salt)
            elif parsed.path == '/api/kline':
                label = q.get('run', [STORE.default_run()])[0]
                split = q.get('split', ['train'])[0]
                row = int(q.get('i', ['-1'])[0])
                if split not in SPLITS:
                    raise ValueError(f'未知数据池: {split}')
                payload = load_kline(label, split, row)
            elif parsed.path == '/api/health':
                payload = {
                    'ok': True,
                    'runs': STORE.order,
                    'n_train': STORE.runs[STORE.default_run()].splits['train'].n,
                    'n_val': STORE.runs[STORE.default_run()].splits['val'].n,
                }
            else:
                self._send(HTTPStatus.NOT_FOUND, b'not found', 'text/plain; charset=utf-8')
                return
        except ValueError as exc:  # 参数/数据问题：显式报错给前端，不静默降级
            self._json(HTTPStatus.BAD_REQUEST, {'error': str(exc)})
            return
        except Exception as exc:  # 服务端自身缺陷：不能伪装成客户端错误
            traceback.print_exc()
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {'error': f'内部错误: {exc}'})
            return
        self._json(HTTPStatus.OK, payload)


def main() -> None:
    global STORE, DB_PATH, RUN_ROOT
    ap = argparse.ArgumentParser(description='快照 run 的百分位轨迹 + 日线窗口查看器')
    ap.add_argument('--port', type=int, default=8771)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--runs-dir', default=RUN_ROOT, help='快照 run 的根目录（默认 out/）')
    ap.add_argument('--db', default=DB_PATH, help='行情库路径')
    args = ap.parse_args()
    RUN_ROOT = args.runs_dir
    DB_PATH = args.db

    print(f'[snapview] 扫描 run: {RUN_ROOT}', flush=True)
    STORE = Store()
    for label in STORE.order:
        d = STORE.runs[label].describe()
        flags = '/'.join(f'{s}={"ok" if d["has_pct"][s] else "缺"}' for s in SPLITS)
        print(f'  {label}: train {d["n_train"]:,} 行 · val {d["n_val"]:,} 行 · pct {flags}', flush=True)
    open_db()
    print(f'[snapview] 行情库就绪（{DB_PATH}）', flush=True)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f'[snapview] http://{args.host}:{args.port}/  默认 run: {STORE.default_run()}', flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
