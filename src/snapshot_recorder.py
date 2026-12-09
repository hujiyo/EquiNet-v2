"""
训练快照记录（实验用）：每轮结束把权重与该轮全样本打分落盘。

产物在 ``<run_dir>/snapshots/``：
- ``epoch_XXX.pth``：该轮权重（CPU state_dict）
- ``train_logits/epXXX.npy`` / ``val_logits/epXXX.npy``：原始 logits，float16，sigmoid 前
- ``sampled_indices/epXXX.npy``：该轮进 batch 的池索引，int32（时间顺序采样时不落盘）
- ``index.npz``：样本身份；``epochs.csv``：逐轮指标；``meta.json``：形状与开关

行序：训练池按池顺序，验证集按 ``index.npz`` 的 ``val_kept_index``。
"""

import csv
import json
import os
from datetime import datetime

import numpy as np
import torch

from config import DataConfig
from training_utils import _get_amp_context


def score_logits(model, inputs, device, batch_size=2048):
    """批量前向，返回 sigmoid 前的原始 logits（float32）。"""
    model.eval()
    n = len(inputs)
    out = np.empty(n, dtype=np.float32)
    amp_ctx = _get_amp_context(device)
    with torch.no_grad():
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            batch = torch.from_numpy(np.asarray(inputs[s:e], dtype=np.float32)).to(device, non_blocking=True)
            with amp_ctx:
                logits = model(batch)
            logits = logits.float().flatten()
            out[s:e] = logits.cpu().numpy()
            del batch, logits
    return out


def build_index_payload(
    *,
    train_stock_info,
    train_keys,
    pool_targets,
    pool_returns,
    val_stock_info,
    val_keys,
    val_targets,
    val_returns,
    val_day_indices,
    val_tradeable_mask,
):
    """拼出可直接 np.savez 的索引字典；预测日 = start_idx + CONTEXT_LENGTH - 1 的时间戳。"""
    context_length = DataConfig.CONTEXT_LENGTH

    train_keys = list(train_keys)
    n_train = len(train_keys)
    train_stock_idx = np.empty(n_train, dtype=np.int32)
    train_start_idx = np.empty(n_train, dtype=np.int32)
    train_date = np.empty(n_train, dtype=np.int32)
    for i, (stock_idx, start_idx) in enumerate(train_keys):
        times = train_stock_info[stock_idx]['times']
        train_stock_idx[i] = stock_idx
        train_start_idx[i] = start_idx
        train_date[i] = int(times[start_idx + context_length - 1])

    val_keys = list(val_keys)
    n_val = len(val_keys)
    val_stock_idx = np.empty(n_val, dtype=np.int32)
    val_start_idx = np.empty(n_val, dtype=np.int32)
    val_date = np.empty(n_val, dtype=np.int32)
    for i, (stock_idx, start_idx) in enumerate(val_keys):
        times = val_stock_info[stock_idx]['times']
        val_stock_idx[i] = stock_idx
        val_start_idx[i] = start_idx
        val_date[i] = int(times[start_idx + context_length - 1])

    payload = {
        'train_stock_idx': train_stock_idx,
        'train_start_idx': train_start_idx,
        'train_date': train_date,
        'train_label': np.asarray(pool_targets, dtype=np.float32),
        'train_return': np.asarray(pool_returns, dtype=np.float32),
        'train_codes': np.array([s['file_name'] for s in train_stock_info], dtype=np.str_),
        'val_stock_idx': val_stock_idx,
        'val_start_idx': val_start_idx,
        'val_date': val_date,
        'val_label': np.asarray(val_targets, dtype=np.float32),
        'val_return': np.asarray(val_returns, dtype=np.float32),
        'val_day_index': np.asarray(val_day_indices, dtype=np.int32),
        'val_kept_index': np.where(np.asarray(val_tradeable_mask, dtype=bool))[0].astype(np.int32),
        'val_codes': np.array([s['file_name'] for s in val_stock_info], dtype=np.str_),
    }
    if len(train_date) != len(payload['train_label']):
        raise ValueError(f'训练池索引 {len(train_date)} 与标签 {len(payload["train_label"])} 长度不一致')
    if n_val != len(payload['val_label']):
        raise ValueError(f'验证集索引 {n_val} 与标签 {len(payload["val_label"])} 长度不一致')
    return payload


class SnapshotRecorder:
    """逐轮写 checkpoint 与 logits 矩阵的落盘器（只做 IO，不改训练逻辑）。"""

    def __init__(self, run_dir, epochs_budget, *, index_payload, meta):
        self.dir = os.path.join(run_dir, 'snapshots')
        self.train_dir = os.path.join(self.dir, 'train_logits')
        self.val_dir = os.path.join(self.dir, 'val_logits')
        self.sampled_dir = os.path.join(self.dir, 'sampled_indices')
        for d in (self.dir, self.train_dir, self.val_dir, self.sampled_dir):
            os.makedirs(d, exist_ok=True)

        np.savez(os.path.join(self.dir, 'index.npz'), **index_payload)

        self.meta = dict(meta)
        self.meta['epochs_budget'] = int(epochs_budget)
        self.meta['created_at'] = datetime.now().isoformat(timespec='seconds')
        self.meta['n_train'] = int(len(index_payload['train_stock_idx']))
        self.meta['n_val_kept'] = int(len(index_payload['val_kept_index']))
        self.meta['n_epochs'] = 0
        self._write_meta()

        self._csv_path = os.path.join(self.dir, 'epochs.csv')
        self._csv_file = open(self._csv_path, 'w', newline='', encoding='utf-8')
        self._csv = None
        self.n_epochs = 0

    def _write_meta(self):
        with open(os.path.join(self.dir, 'meta.json'), 'w', encoding='utf-8') as f:
            json.dump(self.meta, f, ensure_ascii=False, indent=2)

    def record_epoch(self, epoch, *, train_logits, val_logits, sampled_indices, row):
        """写第 epoch 轮（1-based）的 logits 与元数据行。"""
        train_logits = np.asarray(train_logits, dtype=np.float16)
        val_logits = np.asarray(val_logits, dtype=np.float16)
        if train_logits.shape != (self.meta['n_train'],):
            raise ValueError(f'训练池 logits 形状 {train_logits.shape} 应为 ({self.meta["n_train"]},)')
        if val_logits.shape != (self.meta['n_val_kept'],):
            raise ValueError(f'验证集 logits 形状 {val_logits.shape} 应为 ({self.meta["n_val_kept"]},)')

        np.save(os.path.join(self.train_dir, f'ep{epoch:03d}.npy'), train_logits)
        np.save(os.path.join(self.val_dir, f'ep{epoch:03d}.npy'), val_logits)
        if sampled_indices is not None:
            np.save(os.path.join(self.sampled_dir, f'ep{epoch:03d}.npy'),
                    np.asarray(sampled_indices, dtype=np.int32))

        if self._csv is None:
            self._csv = csv.DictWriter(self._csv_file, fieldnames=list(row.keys()))
            self._csv.writeheader()
        self._csv.writerow(row)
        self._csv_file.flush()
        self.n_epochs = max(self.n_epochs, int(epoch))

    def save_checkpoint(self, epoch, model, extra):
        """保存该轮 CPU state_dict；不复用训练显存上的张量。"""
        state_dict = {k: v.detach().to('cpu').clone() for k, v in model.state_dict().items()}
        payload = {
            'epoch': int(epoch),
            'state_dict': state_dict,
            'model_arch': {
                'input_dim': model.embed_proj.in_features,
                'd_model': model.embed_proj.out_features,
                'nhead': model.layers[0].attn.nhead,
                'num_layers': len(model.layers),
                'output_dim': model.output_projection.out_features,
                'context_length': DataConfig.CONTEXT_LENGTH,
            },
            **extra,
        }
        torch.save(payload, os.path.join(self.dir, f'epoch_{epoch:03d}.pth'))

    def finalize(self):
        """训练结束后收尾：记录实际轮数、关闭 CSV。"""
        self.meta['n_epochs'] = int(self.n_epochs)
        self.meta['finished_at'] = datetime.now().isoformat(timespec='seconds')
        self._write_meta()
        self._csv_file.close()
        print(f'✓ 快照记录完成: {self.dir}（{self.n_epochs} 轮，'
              f'训练池 {self.meta["n_train"]:,}，验证集 {self.meta["n_val_kept"]:,}）')
