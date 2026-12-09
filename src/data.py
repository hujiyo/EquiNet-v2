"""
EquiNet 数据处理模块

包含所有数据相关的功能：
- 数据加载和预处理
- 样本生成
- 时间顺序采样器
- 评估数据集创建
- 预测函数
- 特征归一化模块
"""

import os
import sys
import random
import pickle
import json
import numpy as np
import pandas as pd
from config import (
    DataConfig, ModelConfig, generate_label, calculate_returns,
    SAMPLING, SAMPLE_COLUMNS, SAMPLE_SELECT_SQL, CLOSE_RAW_IDX, MAX_WORKERS,
    CURRENT_POOL, INFORMATIONAL_ISSUE_TYPES, pool_join_sql, load_stock_codes,
)
# 极端行情日的判定与生成端共用同一个函数，避免「生成时按一套口径、加载时按另一套」
# 导致 JSON 里的交易日与训练实际剔除的交易日不一致。
from market_index import extreme_market_side
from multiprocessing import Pool, cpu_count
from concurrent.futures import ThreadPoolExecutor
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from typing import Dict, List, Set, Optional


def _stratified_random_pick(n: int, k: int, rng: np.random.RandomState) -> np.ndarray:
    """在 n 个有序位置上时间分层地取 k 个（返回升序下标）

    把 [0, n) 切成 k 个等宽箱，每箱内随机取一个位置。
    - 箱保证样本沿时间轴均匀铺开，不会扎堆在某一小段行情；
    - 箱内随机保证没有固定相位，不会与星期几/月初月末/季度等日历周期对齐；
    - 相邻被选位置间距在 [1, 2*n/k] 之间随机波动（受箱边界约束），
      比固定步长更适合处理「相邻窗口 44/45 天重叠」的冗余。

    k >= n 时直接返回全部位置（升序），k <= 0 时返回空数组。
    """
    if k <= 0:
        return np.empty(0, dtype=np.intp)
    if k >= n:
        return np.arange(n, dtype=np.intp)

    # 箱边界：用整数除法保证 k 个箱严格递增、且覆盖到 n（k<n 时每箱至少 1 宽）
    edges = (np.arange(k + 1) * n) // k
    widths = np.diff(edges)
    # 每箱内随机取一点。k 可达数千、股票可达数千只，逐箱调用 randint 太慢，
    # 用连续均匀数取整（偏差在 1e-15 量级，可忽略）。
    picks = edges[:-1] + (rng.random_sample(k) * widths).astype(np.intp)
    return picks.astype(np.intp)


class FeatureNormalizer:
    """
    特征归一化器 - 两阶段归一化

    阶段1: QuantileTransformer → 处理偏态和集中度问题
    阶段2: StandardScaler → 确保均值0方差1

    使用方法：
        # 训练阶段
        normalizer = FeatureNormalizer()
        normalizer.fit(train_stock_info)
        normalizer.save('normalizer.pkl')

        # 推理阶段
        normalizer = FeatureNormalizer.load('normalizer.pkl')
        normalized_data = normalizer.transform(raw_data)
    """

    @staticmethod
    def _get_feature_groups():
        """返回特征组定义 [(名称, 列切片), ...]，供校验使用"""
        return [
            ('open',          slice(0, 1)),
            ('high',          slice(1, 2)),
            ('low',           slice(2, 3)),
            ('close',         slice(3, 4)),
            ('vwap',          slice(4, 5)),
            ('volume',        slice(5, 6)),
            ('m5',            slice(6, 7)),
            ('m10',           slice(7, 8)),
            ('m20',           slice(8, 9)),
            ('dif',           slice(9, 10)),
            ('dea',           slice(10, 11)),
            ('macd_hist',     slice(11, 12)),
            ('macd_hist_diff',slice(12, 13)),
            ('bb_upper',      slice(13, 14)),
            ('bb_lower',      slice(14, 15)),
            ('wick_up',       slice(15, 16)),
            ('wick_dn',       slice(16, 17)),
            ('body_ratio',    slice(17, 18)),
        ]

    def __init__(self,
                 output_distribution='normal',
                 n_quantiles=1000,
                 random_state=42,
                 subsample=None):
        """
        Args:
            output_distribution: 'normal' 或 'uniform'
                - 'normal': 输出符合标准正态分布（推荐）
                - 'uniform': 输出符合 [0, 1] 均匀分布
            n_quantiles: 分位数数量，越多越精确但越慢
            random_state: 随机种子
            subsample: QuantileTransformer 的 subsample。None = 用传入的全部值
                估分位；整数则会在拟合时再随机抽这么多个「值」，上层按时间分层
                的窗口抽样会被这层二次随机洗掉，故默认 None。
        """
        self.output_distribution = output_distribution
        self.n_quantiles = n_quantiles
        self.random_state = random_state
        self.subsample = subsample

        # 特征组定义：(名称, 列切片)
        # 每个维度各自独立拟合分位数映射，互不污染
        self._feature_groups = self._get_feature_groups()

        # 为每个特征组创建独立的 pipeline
        self.pipelines = {name: self._create_pipeline() for name, _ in self._feature_groups}

        self.is_fitted = False

    def _create_pipeline(self):
        """
        创建两阶段归一化 pipeline

        为什么需要 StandardScaler？
        - QuantileTransformer 的输出虽然是正态分布，但均值和方差可能不是 0 和 1
        - StandardScaler 确保最终输出严格满足：均值=0，标准差=1
        """
        from sklearn.pipeline import Pipeline

        return Pipeline([
            ('quantile', QuantileTransformer(
                output_distribution=self.output_distribution,
                n_quantiles=self.n_quantiles,
                random_state=self.random_state,
                subsample=self.subsample
            )),
            ('scaler', StandardScaler())
        ])

    def _collect_training_features(self, train_stock_info: List[Dict]) -> Dict[str, List[np.ndarray]]:
        """
        从训练集收集所有特征值（避免数据泄漏）
        关键：只使用每只股票的训练集部分（train_end_idx 之前）
        使用向量化批处理进行粗处理，确保与训练时的数据处理逻辑完全一致

        抽样口径：全池、按每只股票的训练窗口数比例分层，时间轴上均匀铺开。

        具体做法（时间分层 + 箱内随机）：
        1. 先只读索引元数据统计全池可用窗口总量，定出全池统一的「每只股票取几个」
           的比例 p = 预算 / 全池可用窗口，于是每只股票的目标数 k_i ≈ p × n_i，
           长历史股票多取、短历史股票少取，保底 1 个；
        2. 把这 k_i 个名额铺在时间轴上：把该股票的有效窗口切成 k_i 个等宽的箱，
           **每个箱内随机取一个窗口**。
        第 2 步是关键——箱保证窗口在时间上均匀铺开（不会扎堆在某一段行情），
        箱内随机则保证不存在固定的相对相位，因此不会与任何日历周期（星期几、
        月初月末、季度）对齐；即便池子增删股票，也不会让某只股票的样本相位整体平移。

        Returns:
            {name: [chunk, ...]}：每个特征组按股票切分的展平值分片，由调用方
            逐组拼接以控制内存峰值（见 fit）。
        """
        context_length = DataConfig.CONTEXT_LENGTH
        n_features = ModelConfig.INPUT_DIM
        window_bytes = context_length * n_features * 4

        # 预算 = min(配置窗口数, 内存上限能装下的窗口数)。
        # 峰值约为采集量的 1.5 倍：逐组拼接结果 + QuantileTransformer 内部 float64 拷贝。
        mem_cap = int(DataConfig.NORMALIZER_FIT_MEMORY_GB * (1024 ** 3) / (window_bytes * 1.5))
        max_windows = min(int(DataConfig.NORMALIZER_FIT_WINDOWS), mem_cap)

        # 第一遍只读索引元数据（不碰行情数组）：筛掉训练段太短的股票，
        # 并统计全池可用窗口总量，用来定全池统一的抽样比例。
        eligible = []
        total_available = 0
        for stock in train_stock_info:
            train_start_idx = stock.get('train_start_idx', 1)
            train_end_idx = stock.get('train_end_idx', len(stock['data']))
            range_min = max(1, train_start_idx + 1)
            range_max = train_end_idx - context_length
            if range_max < range_min:
                continue
            available = range_max - range_min + 1
            eligible.append((stock, range_min, range_max))
            total_available += available

        ratio = max_windows / max(1, total_available)
        rng = np.random.RandomState(self.random_state)

        buckets = {name: [] for name, _ in self._feature_groups}
        total_windows = 0
        used_stocks = 0
        per_stock = []

        for stock_idx, (stock, range_min, range_max) in enumerate(eligible):
            # 向量化处理：只做粗归一化，不需要标签、收益和未来数据
            inputs, _, _, _, _, _, _ = _vectorized_process_stock(
                stock, stock_idx,
                context_length,
                DataConfig.FUTURE_DAYS,
                context_length,        # required_length=context_length（不检查未来窗口）
                DataConfig.MA_WINDOW,
                DataConfig.LIMIT_THRESHOLD,
                DataConfig.FILTER_CONTEXT_LAST_DAY_LIMIT_UP,
                DataConfig.LABEL_DAY1_USE_OPEN,
                generate_label, calculate_returns,
                check_limit_up=False,
                require_full_future=False,
                compute_labels=False,
                compute_returns=False,
                start_min_override=range_min,
                start_max_override=range_max,
            )

            if inputs is None or len(inputs) == 0:
                continue

            n = len(inputs)
            # 该股票的名额：按自身训练窗口数等比，保底 1 个（不足预算时全取）
            k = max(1, int(round(n * ratio)))
            k = min(k, n)
            pick = _stratified_random_pick(n, k, rng)
            inputs = inputs[pick]
            if len(inputs) == 0:
                continue

            total_windows += len(inputs)
            used_stocks += 1
            per_stock.append(len(inputs))

            for name, col_slice in self._feature_groups:
                buckets[name].append(inputs[:, :, col_slice].flatten())

        print(f"[FeatureNormalizer] 收集到的训练数据 ({total_windows} 个窗口 "
              f"× {context_length} 天 = {total_windows * context_length:,} 个值/特征):")
        uncovered = len(eligible) - used_stocks
        if ratio < 1:
            ratio_str = f"抽样比例 {ratio:.4f}（约每 {1/ratio:.1f} 个窗口取 1 个）"
        else:
            ratio_str = "预算大于全池可用窗口，全部窗口参与拟合"
        print(f"  覆盖 {used_stocks}/{len(eligible)} 只，{ratio_str}，"
              f"单股窗口 {min(per_stock) if per_stock else 0}~"
              f"{max(per_stock) if per_stock else 0} 个；"
              f"未覆盖 {uncovered} 只（训练段内无合法窗口）")

        # 返回 {name: [chunk, ...]} 而非拼好的整组：由 fit() 逐组 pop 出去拼接、
        # 拟合、释放，任一时刻只有一个特征组的完整数组存活。若在这里把 18 组
        # 全拼好，分片与结果会同时驻留，峰值约为采集量的 2 倍。
        return buckets

    def fit(self, train_stock_info: List[Dict]):
        """
        在训练集上拟合归一化器

        ⚠️ 重要：此函数必须在训练集上调用，且只能调用一次
        测试集不能调用此函数，否则会导致数据泄漏

        Args:
            train_stock_info: 训练集股票信息列表
        """
        print("\n[FeatureNormalizer] 开始拟合归一化器...")
        print(f"  输出分布: {self.output_distribution}")
        print(f"  分位数数量: {self.n_quantiles}")
        print(f"  subsample: {self.subsample if self.subsample is not None else 'None（用全部收集到的值）'}")

        # 收集训练数据：返回的是 {name: [chunk, ...]}，逐组拼接后立即拟合并释放
        buckets = self._collect_training_features(train_stock_info)

        print("\n[FeatureNormalizer] 拟合每个特征的 pipeline...")
        print("\n[FeatureNormalizer] 变换后的统计信息:")
        max_stat_values = 2_000_000
        for name, _ in self._feature_groups:
            chunks = buckets.pop(name, [])
            if not chunks:
                raise RuntimeError(f"特征组 {name!r} 没有收集到任何值")
            values = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
            del chunks
            self.pipelines[name].fit(values.reshape(-1, 1))
            print(f"  {name.upper()}: {len(values):,} 个值")

            # 在释放前顺手算展示统计（只取至多 200 万个值，避免额外的大数组）
            sample = values if len(values) <= max_stat_values else \
                values[::(len(values) // max_stat_values + 1)]
            transformed = self.pipelines[name].transform(sample.reshape(-1, 1)).flatten()
            print(f"    均值: {transformed.mean():.6f}")
            print(f"    标准差: {transformed.std():.6f}")
            print(f"    范围: [{transformed.min():.6f}, {transformed.max():.6f}]")
            del values, sample, transformed
        self.is_fitted = True
        del buckets

        print("\n[FeatureNormalizer] ✓ 拟合完成！")

    def transform(self, input_seq: np.ndarray) -> np.ndarray:
        """
        对单个样本应用归一化

        Args:
            input_seq: [context_length, 18] 原始输入序列

        Returns:
            normalized_seq: [context_length, 18] 归一化后的序列
        """
        if not self.is_fitted:
            raise RuntimeError("归一化器未拟合！请先调用 fit() 方法")

        normalized = np.empty_like(input_seq, dtype=np.float32)

        for name, col_slice in self._feature_groups:
            flat = input_seq[:, col_slice].flatten()
            transformed = self.pipelines[name].transform(flat.reshape(-1, 1)).flatten()
            normalized[:, col_slice] = transformed.reshape(input_seq[:, col_slice].shape)

        return normalized

    def transform_batch(self, input_seqs: np.ndarray, chunk_size: int = 100000,
                        out: np.ndarray = None, workers: int = None) -> np.ndarray:
        """
        批量归一化多个样本（比逐个调用transform高效10-100倍）

        内部将所有样本的特征展平后送入sklearn pipeline。为避免大评估集（如 run.py
        的 --begin 多年回测，样本数可达数百万）一次性展平导致内存爆炸（QuantileTransformer
        内部 np.interp 会再分配等大数组），按 chunk_size 分块处理，峰值内存仅与单块大小相关。

        每个样本的每个特征都是独立的逐元素映射，所以把「分块 × 特征组」拆成互不重叠
        的任务并发执行，与逐块串行计算逐位相同（处理的先后不改变任何一个元素的结果）。

        Args:
            input_seqs: [batch_size, context_length, 18] 原始输入序列
            chunk_size: 每块处理的样本数（默认 10万，单块峰值内存约数百MB）
            out: 结果写入的数组。None 时新建同形状 float32 数组；传 input_seqs 本身
                即原地归一化（大数组时省下一份等大的临时数组）
            workers: 并发线程数。None 时用 DataConfig.NORMALIZE_WORKERS

        Returns:
            [batch_size, context_length, 18] 归一化后的序列（即 out）
        """
        if not self.is_fitted:
            raise RuntimeError("归一化器未拟合！请先调用 fit() 方法")

        total = input_seqs.shape[0]
        if out is None:
            out = np.empty_like(input_seqs, dtype=np.float32)

        workers = max(1, DataConfig.NORMALIZE_WORKERS if workers is None else int(workers))
        blocks = [(start, min(start + chunk_size, total), name, col_slice)
                  for start in range(0, total, chunk_size)
                  for name, col_slice in self._feature_groups]

        if workers == 1 or len(blocks) <= 1:
            for block in blocks:
                self._transform_block(out, input_seqs, *block)
        else:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                for _ in executor.map(
                        lambda block: self._transform_block(out, input_seqs, *block), blocks):
                    pass

        return out

    def _transform_block(self, out: np.ndarray, input_seqs: np.ndarray,
                         start: int, end: int, name: str, col_slice: slice):
        """把 [start, end) 这段样本的单个特征组归一化，写进 out 的同一列切片"""
        block = input_seqs[start:end, :, col_slice]
        out[start:end, :, col_slice] = self.pipelines[name].transform(
            block.reshape(-1, 1)
        ).reshape(block.shape)

    def fit_transform(self, train_stock_info: List[Dict]) -> 'FeatureNormalizer':
        """
        拟合并返回归一化器（链式调用）

        Args:
            train_stock_info: 训练集股票信息列表

        Returns:
            self: 拟合后的归一化器
        """
        self.fit(train_stock_info)
        return self

    def save(self, path: str):
        """
        保存归一化器到文件

        Args:
            path: 保存路径（例如: './normalizer.pkl'）
        """
        if not self.is_fitted:
            raise RuntimeError("无法保存未拟合的归一化器")

        with open(path, 'wb') as f:
            pickle.dump({
                'pipelines': self.pipelines,
                'is_fitted': self.is_fitted,
                'output_distribution': self.output_distribution,
                'n_quantiles': self.n_quantiles,
                'random_state': self.random_state,
                'subsample': self.subsample,
            }, f)

        print(f"[FeatureNormalizer] ✓ 归一化器已保存到: {path}")

    @classmethod
    def load(cls, path: str) -> 'FeatureNormalizer':
        """
        从文件加载归一化器

        Args:
            path: 归一化器文件路径

        Returns:
            加载的归一化器实例
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"归一化器文件不存在: {path}")

        with open(path, 'rb') as f:
            data = pickle.load(f)

        # 特征格式校验：对比文件中的 pipelines 键名与当前代码的 _feature_groups
        stored_keys = set(data.get('pipelines', {}).keys())
        expected_keys = set(name for name, _ in cls._get_feature_groups())
        if stored_keys != expected_keys:
            raise RuntimeError(
                f"归一化器特征格式不匹配！\n"
                f"  文件包含: {sorted(stored_keys)}\n"
                f"  当前代码: {sorted(expected_keys)}\n"
                f"请用当前代码重新拟合归一化器。")

        # 创建新实例（__init__ 会创建空的 pipelines，直接覆盖）
        normalizer = cls(
            output_distribution=data['output_distribution'],
            n_quantiles=data['n_quantiles'],
            random_state=data['random_state'],
            subsample=data.get('subsample')   # 旧 pkl 无此键：其 pipeline 已自带 subsample
        )

        normalizer.pipelines = data['pipelines']
        normalizer.is_fitted = data['is_fitted']

        print(f" ✓ 归一化器已从 {path} 加载")

        return normalizer

def process_single_file(args):
    (stock_code, data, times, train_start_date, train_end_date,
     val_start_date, val_end_date, test_start_date, test_end_date) = args
    """
    处理预加载的股票数据，返回包含训练、验证和测试数据的字典

    由 load_and_preprocess_data 预加载全部数据后调用，
    不再自行连接数据库，避免多进程重复连接开销。

    Args:
        stock_code: 股票代码
        data: 预加载的行情数据 numpy 数组 (N, 16)
        times: 预加载的日期数组 (N,)
        train_start_date: 训练集起始日期 (YYYYMMDD)
        train_end_date: 训练集截止日期 (YYYYMMDD)
        val_start_date: 验证集起始日期 (YYYYMMDD)，0表示无验证集
        val_end_date: 验证集截止日期 (YYYYMMDD)
        test_start_date: 测试集起始日期 (YYYYMMDD)
        test_end_date: 测试集截止日期 (YYYYMMDD)，0/None = 到数据末尾。
            这里只接收不使用：测试窗末界由 create_fixed_evaluation_dataset 的
            end_date 负责（预测日与标签窗口都不得越过该日），在数据数组上截断
            保证不了标签不越界。

    Returns:
        dict or None: 包含股票信息的字典，数据不足时返回None
    """
    try:
        data_length = len(data)
        required_length = DataConfig.REQUIRED_LENGTH

        # 找到测试集起始位置
        test_indices = np.where(times >= test_start_date)[0]
        if len(test_indices) == 0:
            return None
        test_split_point = test_indices[0]

        # 测试窗上界不在这里切数据：划分只决定各段的起始位置，末界由
        # create_fixed_evaluation_dataset 的 end_date 按「标签窗口也不越过 end_date」
        # 处理（见该函数的 end_date 分支）。在数据数组上截断只能保证预测日不越界，
        # 标签/收益仍会读到 TEST_END_DATE 之后，正是旧 test_end_point 失效的方式。

        # 找到验证集起始位置（如果配置了验证集）
        if val_start_date > 0:
            val_start_indices = np.where(times >= val_start_date)[0]
            val_split_point = val_start_indices[0] if len(val_start_indices) > 0 else test_split_point

            val_end_indices = np.where(times <= val_end_date)[0]
            val_end_point = val_end_indices[-1] + 1 if len(val_end_indices) > 0 else val_split_point
        else:
            val_split_point = test_split_point
            val_end_point = test_split_point

        # 找到训练集起始位置
        train_start_indices = np.where(times >= train_start_date)[0]
        if len(train_start_indices) == 0:
            train_start_idx = 0
        else:
            train_start_idx = train_start_indices[0]

        # 找到训练集截止位置（train_end_date当天最后一条数据的下一位）
        train_end_indices = np.where(times <= train_end_date)[0]
        if len(train_end_indices) == 0:
            return None
        # train_end_idx: 训练集可用数据的末尾索引（不含），需留出 REQUIRED_LENGTH 的余量
        train_end_boundary = train_end_indices[-1] + 1
        # 训练集截止不能超过验证集起始（确保训练/验证无重叠）
        train_end_idx = min(train_end_boundary, val_split_point) - required_length

        if train_start_idx >= train_end_idx:
            return None

        train_length = train_end_idx - train_start_idx
        if train_length < required_length:
            return None

        train_data = data.copy()
        test_data = data.copy()

        stock_info = {
            'file_name': stock_code,
            'data_length': data_length,
            'train_data': train_data,
            'test_data': test_data,
            'train_start_idx': train_start_idx,
            'train_end_idx': train_end_idx,
            'train_length': train_length,
            'val_split_point': val_split_point,
            'val_end_point': val_end_point,
            'test_split_point': test_split_point,
            'times': times
        }

        return stock_info
    except Exception as e:
        print(f"处理股票 {stock_code} 时出错: {e}")
        return None

def load_pool_gap_ranges(db_path=None):
    """
    池区间之间的断档：池按日期区间 JOIN，落在区间外的行不进内存，序列因此首尾相接。

    返回 {股票代码: [(前段最后一天, 后段第一天), ...]}，两者之间的行情行曾被池剔除过。

    只有 pit 池有区间概念；selected 池整段历史全取，不存在断档。
    """
    if CURRENT_POOL != 'pit':
        return {}
    import sqlite3
    db_path = db_path or DataConfig.DB_PATH
    con = sqlite3.connect(f'file:{db_path.replace(chr(92), "/")}?mode=ro', uri=True)
    try:
        # 同一只股票按开始日期排序，前一段的结束日 < 后一段的开始日 就是接缝；
        # 之间的行情行被池区间过滤掉了，数组里前后两段会直接相邻。
        rows = con.execute(
            "SELECT stock_code, prev_end, start_date FROM ("
            "    SELECT stock_code, start_date,"
            "           LAG(end_date) OVER ("
            "               PARTITION BY stock_code ORDER BY start_date"
            "           ) AS prev_end"
            "    FROM pool_membership WHERE start_date > 0"
            ") WHERE prev_end IS NOT NULL AND prev_end < start_date"
        ).fetchall()
    finally:
        con.close()

    out = {}
    for code, prev_end, start in rows:
        out.setdefault(code, []).append((int(prev_end), int(start)))
    return out


def load_and_preprocess_data(db_path=DataConfig.DB_PATH,
                             train_start_date=DataConfig.TRAIN_START_DATE,
                             train_end_date=DataConfig.TRAIN_END_DATE,
                             val_start_date=DataConfig.VAL_START_DATE,
                             val_end_date=DataConfig.VAL_END_DATE,
                             test_start_date=DataConfig.TEST_START_DATE,
                             test_end_date=DataConfig.TEST_END_DATE,
                             max_stocks=None,
                             num_workers=None):
    """
    数据加载和预处理，使用多进程并行加载

    从 SQLite 数据库一次性加载训练池(selected)中的全部股票数据，
    再分发给 worker 做纯计算（索引切分等），避免多进程重复 DB 连接。

    采样边界设计：
    - 训练集：TRAIN_START_DATE ~ TRAIN_END_DATE
    - 验证集：VAL_START_DATE ~ VAL_END_DATE（训练时用于模型选择）
    - 测试集：TEST_START_DATE ~ TEST_END_DATE（0/None 时到数据最新日期，训练结束后仅评估一次）

    Args:
        max_stocks: 只加载训练池中代码最小的 N 只股票。None = 全量（默认，训练用）。
            用于**低内存冒烟验证**：全量加载 678 万行时父进程峰值可达数 GB，
            子集模式下可压到几十 MB。
        num_workers: 并行进程数。None = contract.MAX_WORKERS（默认）。
            内存受限时显式传更小的值（如 2）。
    """
    import sqlite3

    conn = sqlite3.connect(db_path)
    # 列语义（哪一列是复权价、哪一列是不复权收盘价）的唯一来源是
    # contract.SAMPLE_COLUMNS / SAMPLE_SELECT_SQL —— SELECT 由契约生成，
    # 因此不存在「改了 SELECT 忘了改 cols」这种会让模型静默读错列的错位。
    # 价格取**后复权**：除权日不再产生虚假跳空，涨跌幅/MA 偏离度/标签全部
    # 基于连续序列。`close_raw` 仅供高价股过滤，不进入模型输入。
    # 后复权机制见 equinet_data_manager/adjust_factor.py。
    #
    # 池口径的唯一来源是 contract.CURRENT_POOL（训练与审计必须同一个池）。
    # 历史上这里是一段写死的 SQL，与审计的 CLI 默认值各说各话 —— 切换池时
    # 审计覆盖不到的股票会静默失去质量筛查。
    pool_filter = pool_join_sql('sd')
    params = []
    if max_stocks:
        # 低内存冒烟验证：取池内代码最小的 N 只，保证可复现
        subset = sorted(load_stock_codes(db_path, CURRENT_POOL))[:int(max_stocks)]
        if not subset:
            raise RuntimeError(f'池 {CURRENT_POOL!r} 为空，无法加载数据')
        pool_filter = f"WHERE sd.stock_code IN ({','.join('?' * len(subset))})"
        params = list(subset)

    query = f"""SELECT sd.stock_code, sd.date, {SAMPLE_SELECT_SQL}
               FROM stock_daily sd
               {pool_filter}
               ORDER BY sd.stock_code, sd.date ASC"""
    df = pd.read_sql_query(query, conn, params=params)
    conn.close()

    cols = list(SAMPLE_COLUMNS)
    stock_codes = []
    stock_data_arrays = []
    stock_times_arrays = []
    for stock_code, group in df.groupby('stock_code', sort=False):
        stock_codes.append(stock_code)
        stock_data_arrays.append(group[cols].values)
        stock_times_arrays.append(group['date'].values)
    del df

    print(f"总共 {len(stock_codes)} 只股票 (池={CURRENT_POOL})")
    print(f"- 训练集: {train_start_date} ~ {train_end_date}")
    print(f"- 验证集: {val_start_date} ~ {val_end_date}")
    print(f"- 测试集: {test_start_date} ~ {test_end_date if test_end_date else '最新'}")

    file_args = list(zip(stock_codes, stock_data_arrays, stock_times_arrays,
                         [train_start_date] * len(stock_codes),
                         [train_end_date] * len(stock_codes),
                         [val_start_date] * len(stock_codes),
                         [val_end_date] * len(stock_codes),
                         [test_start_date] * len(stock_codes),
                         [test_end_date] * len(stock_codes)))

    # 并行度：内存敏感。上限来自 contract.MAX_WORKERS（本机 31.7 GB 且与用户共用，
    # 按核数定的 min(cpu_count(), 8) 曾把机器压死过一次）。
    # 每个 worker 会收到一份 pickle 后的股票数据，内存紧张时显式传更小的值。
    if num_workers is None:
        num_workers = MAX_WORKERS
    num_workers = max(1, int(num_workers))

    with Pool(num_workers) as pool:
        all_stock_info = [r for r in pool.map(process_single_file, file_args) if r is not None]

    discarded_count = len(stock_codes) - len(all_stock_info)
    print(f"有效股票: {len(all_stock_info)} 只，丢弃: {discarded_count} 只")

    train_stock_info = []
    val_stock_info = []
    test_stock_info = []

    # 池区间断档：区间外的行被 JOIN 过滤掉，序列会拼接，跨越接缝的窗口必须丢弃。
    # max_stocks 冒烟模式退化成「按代码取 N 只 + 全历史」，数组里没有拼接，不能套这层过滤。
    pool_gaps = {} if max_stocks else load_pool_gap_ranges(db_path)
    n_gap_stocks = sum(1 for c in stock_codes if c in pool_gaps)
    print(f"池区间断档: {n_gap_stocks} 只股票有接缝（这些股票跨越接缝的窗口会被丢弃）")

    for stock_info in all_stock_info:
        gaps = pool_gaps.get(stock_info['file_name'], ())
        train_stock_info.append({
            'file_name': stock_info['file_name'],
            'data': stock_info['train_data'],
            'data_length': stock_info['data_length'],
            'train_start_idx': stock_info['train_start_idx'],
            'train_end_idx': stock_info['train_end_idx'],
            'times': stock_info['times'],
            'pool_gap_ranges': gaps,
        })

        # 只有当验证集有数据时才添加（val_split_point < test_split_point）
        val_sp = stock_info.get('val_split_point', stock_info['test_split_point'])
        test_sp = stock_info['test_split_point']
        if val_sp < test_sp:
            val_stock_info.append({
                'file_name': stock_info['file_name'],
                'data': stock_info['test_data'],
                'data_length': stock_info['data_length'],
                'val_split_point': val_sp,
                'test_split_point': test_sp,
                'times': stock_info['times'],
                'pool_gap_ranges': gaps,
            })

        test_stock_info.append({
            'file_name': stock_info['file_name'],
            'data': stock_info['test_data'],
            'data_length': stock_info['data_length'],
            'test_split_point': stock_info['test_split_point'],
            'times': stock_info['times'],
            'pool_gap_ranges': gaps,
        })

    print(f"训练集: {len(train_stock_info)} 只股票")
    print(f"验证集: {len(val_stock_info)} 只股票")
    print(f"测试集: {len(test_stock_info)} 只股票")

    return train_stock_info, val_stock_info, test_stock_info

def compute_label_distance_exclusions(stock_info_list, distance=None):
    """
    计算正样本距离保护区域（向量化版，结果与逐位置 Python 循环严格等价）

    规则：如果位置i是正样本，则i-distance到i-1的负样本不参与训练（被排除）
    distance=0时不排除任何样本（等价于原始行为）
    只对训练集生效，不影响评估集

    原理：
    滑动窗口生成样本时，正样本左侧的样本特征高度重叠（29/30天相同），
    但因3天预测窗口的硬边界，标签从1翻转为0。
    排除这些"矛盾负样本"，让模型不被"前一天还不该买、后一天就该买了"的矛盾信号干扰。

    Args:
        stock_info_list: 训练集股票信息列表
        distance: 保护距离（默认使用 DataConfig.LABEL_DISTANCE）
    """
    if distance is None:
        distance = DataConfig.LABEL_DISTANCE
    if distance <= 0:
        for stock_info in stock_info_list:
            stock_info['excluded_positions'] = set()
        return

    context_length = DataConfig.CONTEXT_LENGTH
    future_days = DataConfig.FUTURE_DAYS
    use_open = DataConfig.LABEL_DAY1_USE_OPEN
    label_batch = getattr(generate_label, 'batch', None)

    total_positive = 0
    total_excluded = 0

    for stock_info in stock_info_list:
        data = stock_info['data']
        T = len(data)
        train_start = stock_info.get('train_start_idx', 0)
        train_end = stock_info.get('train_end_idx', len(data))

        # 候选位置 = 原循环 range(max(1, ts+1), train_end+1) ∩
        # 守卫 pos+context_length+future_days <= len(data)
        lo = max(1, train_start + 1)
        hi = min(train_end, T - context_length - future_days)
        if hi < lo:
            stock_info['excluded_positions'] = set()
            continue

        pos = np.arange(lo, hi + 1, dtype=np.int64)
        fs = pos + context_length
        # closes[p] = [T, T+1, T+2, T+3] 收盘（与原循环 data[fs-1 : fs+F] 同切片）
        close_col = data[:, 3]
        close_idx = (fs[:, None] - 1) + np.arange(future_days + 1, dtype=np.int64)[None, :]
        closes = close_col[close_idx]                       # [P, F+1]

        # 原守卫 any(c <= 0) → continue：取反得有效掩码
        # （NaN 与原语义一致：NaN<=0 为 False → 不跳过，标签计算得 NaN → 标签0）
        valid = ~np.any(closes <= 0, axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            if use_open:
                t1_open = data[:, 0][fs]
                valid &= ~(t1_open <= 0)    # 原守卫 t1_open <= 0 → continue
                day1 = (closes[:, 1] - t1_open) / t1_open
            else:
                day1 = (closes[:, 1] - closes[:, 0]) / closes[:, 0]
            day2 = (closes[:, 2] - closes[:, 1]) / closes[:, 1]
            day3 = (closes[:, 3] - closes[:, 2]) / closes[:, 2]

        if label_batch is not None:
            lbl = label_batch(day1, day2, day3).astype(bool)
        else:
            lbl = np.array([generate_label(d1, d2, d3) == 1
                            for d1, d2, d3 in zip(day1, day2, day3)], dtype=bool)

        # 排除：p 为有效负样本，且 p+1..p+distance 内存在有效正样本
        # （等价于原"正样本位置向左 distance 逐个查 labels dict"）
        pos_is_one = valid & lbl
        near_pos = pos_is_one.copy()
        for d in range(1, distance + 1):
            if d < len(pos_is_one):
                near_pos[:-d] |= pos_is_one[d:]
        excluded_mask = valid & ~lbl & near_pos

        total_positive += int(pos_is_one.sum())
        excluded = set(int(p) for p in pos[excluded_mask])
        stock_info['excluded_positions'] = excluded
        total_excluded += len(excluded)

    print(f"  正样本距离保护(distance={distance}): "
          f"{total_positive}个正样本, 排除{total_excluded}个负样本")

def load_data_issue_dates(db_path=None, only_types=None):
    """加载质量审计产出的「问题日」，按股票分组

    来源：`python -m equinet_data_manager.audit --write` 写出的 `data_issues` 表。
    **不加载任何预先展开好的区间** —— 展开是索引空间的事，只在本模块做一次。
    历史上审计侧也展开一遍并落成 `sample_exclusion`，两份表达最终不一致：
    审计侧把序号空间的 ±4/±44 加在日期整数上，导致 74.5% 的污染采样位置漏排，
    且 3961/3961 个区间日期非法。同一个语义两处表达，必然分叉。

    Args:
        only_types: 只取这些 issue_type（None = 全部非 informational 类型）。
            默认全取，宁可多排不可漏排。

    Returns:
        {stock_code: [date, ...]}；
        None = data_issues 表不存在（审计还没写过库，属首次使用）；
        其余读库错误（锁库 / 损坏 / 列缺失）一律抛出，不把「读失败」伪装成「没有问题日」。
    """
    import sqlite3
    if db_path is None:
        db_path = DataConfig.DB_PATH
    sql = 'SELECT stock_code, date FROM data_issues'
    params = ()
    if only_types:
        sql += ' WHERE issue_type IN (%s)' % ','.join('?' * len(only_types))
        params = tuple(only_types)
    elif INFORMATIONAL_ISSUE_TYPES:
        # 正常市场事件（如停牌复牌跳空）只记录、不排除 —— 见 contract 的说明。
        # 把它们计进排除会让「数据质量」机制变成样本过滤器：
        # 实测排除量会从约 2,900 涨到 687,279 个位置（占行数 10.1%）。
        sql += ' WHERE issue_type NOT IN (%s)' % ','.join('?' * len(INFORMATIONAL_ISSUE_TYPES))
        params = tuple(INFORMATIONAL_ISSUE_TYPES)
    out = {}
    try:
        conn = sqlite3.connect(f'file:{db_path.replace(chr(92), "/")}?mode=ro', uri=True)
        try:
            rows = conn.execute(sql, params).fetchall()
        finally:
            conn.close()
    except sqlite3.OperationalError as e:
        # 「表还不存在」是首次使用库的正常状态；其它 OperationalError
        # （锁库、列缺失等）是真的读失败，必须让调用方看到原始异常。
        if 'no such table' in str(e).lower():
            return None
        raise RuntimeError(f"读取 data_issues 表失败（{db_path}）：{e}") from e
    except Exception as e:
        raise RuntimeError(f"读取 data_issues 表失败（{db_path}）：{e}") from e
    for code, d in rows:
        out.setdefault(code, []).append(int(d))
    return out


def apply_quality_exclusions(stock_info_list, issues=None):
    """把「问题日」映射成被污染的采样起始位置，并入 excluded_positions

    与 compute_label_distance_exclusions 同一出口（stock_info['excluded_positions']），
    对下游采样器完全透明，无需改动 _vectorized_process_stock。

    换算规则由 `contract.SAMPLING.excluded_starts` 唯一定义：
    问题日在序列中的位次 p → 采样起始索引 s ∈ [p-48, p]。
    本函数**不做任何日期算术** —— p 由 times 上的二分查找得到，
    「交易日序号」这个单位从定义处到出口始终一致。

    Args:
        stock_info_list: 股票信息列表（就地修改 excluded_positions）
        issues: 预加载的 {code: [date,...]}；None 时自动从数据库加载

    Returns:
        新增排除的位置总数
    """
    if issues is None:
        issues = load_data_issue_dates()

    if issues is None:
        # 表不存在 = 审计还没写过库：质量排除没有生效，但训练仍可继续。
        # 与「表存在但无问题日」必须分开说，否则关掉排除这件事看不出来。
        print("  [!] data_issues 表不存在：数据质量排除未生效，先跑 audit --write"
              "（运行 python -m equinet_data_manager.audit --write 生成）")
        print("  数据质量排除: 排除 0 个采样位置")
        return 0
    if not issues:
        print("  数据质量排除: data_issues 表存在但无问题日，跳过")
        return 0

    total = 0
    hit_stocks = 0
    span = SAMPLING.label_backspan + SAMPLING.context_length - 1

    for si in stock_info_list:
        code = si.get('file_name')
        dates = issues.get(code)
        if not dates:
            continue
        times = np.asarray(si['times'])
        T = len(times)
        excl = si.setdefault('excluded_positions', set())
        before = len(excl)

        for g in dates:
            p = int(np.searchsorted(times, g, side='left'))
            if p >= T or times[p] != g:
                continue          # 问题日不在该股序列里（正常不该发生）
            lo, hi = SAMPLING.excluded_starts(p, T)
            if hi >= lo:
                excl.update(range(lo, hi + 1))

        if len(excl) > before:
            hit_stocks += 1
        total += len(excl) - before

    print(f"  数据质量排除: {hit_stocks} 只股票命中, 新增排除 {total} 个采样位置"
          f"（每个问题日展开 {span + 1} 个起始位置）")
    return total


class TemporalSampler:
    """
    时间顺序采样器：采样头在多个股票上同步向前移动，不回头
    
    采样边界设计：
    - 每只股票的指针初始位置 = train_start_idx（TRAIN_START_DATE起始位置+1，或上市第一天+1）
    - 每只股票的指针末位置 = train_end_idx（TRAIN_END_DATE边界内，留出REQUIRED_LENGTH余量）
    
    关键设计：start_pos = max(1, train_start_idx + 1)
    原因：每个样本需要前一天数据作为归一化基准（prev_day_data = stock_data[start_idx-1]）
    因此第一个有效样本必须从 index=1 开始，确保 index=0 存在作为基准日
    
    核心算法：
    1. 计算总样本数和每个epoch需要的样本数
    2. 将总样本数均匀分配到各个epoch
    3. 每轮从所有股票当前位置各取一个样本，然后指针前进
    """
    def __init__(self, stock_info_list):
        self.stock_info_list = stock_info_list
        self.required_length = DataConfig.REQUIRED_LENGTH

        self.stock_positions = []
        self.stock_start_positions = []
        self.stock_max_positions = []
        self.can_loop = []
        self.loop_counts = [0] * len(stock_info_list)
        
        for stock_info in stock_info_list:
            train_start_idx = stock_info.get('train_start_idx', 0)
            train_end_idx = stock_info.get('train_end_idx', len(stock_info['data']))
            data_length = stock_info.get('data_length', 0)
            
            # 关键设计：start_pos = max(1, train_start_idx + 1)
            # 原因：每个样本需要前一天数据作为归一化基准（prev_day_data = stock_data[start_idx-1]）
            # 因此第一个有效样本必须从 index=1 开始，确保 index=0 存在作为基准日
            start_pos = max(1, train_start_idx + 1)
            max_pos = train_end_idx
            
            if start_pos > max_pos:
                start_pos = max_pos + 1
            
            self.stock_positions.append(start_pos)
            self.stock_start_positions.append(start_pos)
            self.stock_max_positions.append(max_pos)
            # 无效区间（start > max）的股票即使数据量足够也不应循环
            self.can_loop.append(start_pos <= max_pos and data_length > 600)

        valid_stocks = sum(1 for i in range(len(stock_info_list)) 
                         if self.stock_positions[i] <= self.stock_max_positions[i])
        total_samples = sum(max(0, self.stock_max_positions[i] - self.stock_positions[i] + 1) 
                          for i in range(len(stock_info_list)))
        
        if valid_stocks == 0:
            raise ValueError(
                f"没有有效的训练股票！\n"
                f"  总股票数: {len(stock_info_list)}\n"
                f"  请检查数据质量或调整参数"
            )
        
        print(f"  初始化采样器: {valid_stocks}只有效股票, 总样本数={total_samples}")
        print(f"  采样策略: 时间顺序前进，支持循环采样（数据长度>600的股票）")

    def sample_batch_rounds(self, num_rounds):
        """
        批量采样多轮：一次性生成多轮的样本索引，提高效率

        参数:
            num_rounds: 要采样的轮数

        返回: [(stock_idx, start_idx), ...] 所有轮次的样本索引列表
        """
        all_samples = []

        for _ in range(num_rounds):
            for stock_idx in range(len(self.stock_info_list)):
                current_pos = self.stock_positions[stock_idx]
                max_pos = self.stock_max_positions[stock_idx]

                if current_pos > max_pos and self.can_loop[stock_idx]:
                    current_pos = self.stock_start_positions[stock_idx]
                    self.stock_positions[stock_idx] = current_pos
                    self.loop_counts[stock_idx] += 1

                if current_pos <= max_pos:
                    all_samples.append((stock_idx, current_pos))
                    self.stock_positions[stock_idx] += 1

            if not any(self.stock_positions[i] <= self.stock_max_positions[i]
                       or self.can_loop[i]
                       for i in range(len(self.stock_info_list))):
                break

        return all_samples
    
    def get_progress(self):
        """获取当前采样进度"""
        total_samples = 0
        current_samples = 0
        for start_pos, pos, max_pos in zip(self.stock_start_positions, self.stock_positions, self.stock_max_positions):
            if start_pos <= max_pos:
                total_samples += max_pos - start_pos + 1
                current_samples += max(0, min(pos, max_pos + 1) - start_pos)
        return current_samples, total_samples

    def get_loop_stats(self):
        """获取循环统计信息"""
        looped_stocks_count = sum(1 for c in self.loop_counts if c > 0)
        total_loops = sum(self.loop_counts)
        return looped_stocks_count, total_loops

def check_split_dates():
    """划分日期必须严格递增：训练 < 验证 < 测试。

    评估集的上下界由 DataConfig 的日期常量决定（不再有 end_key 兜住
    「验证不越界进测试集」），常量被改错时窗口会静默重叠，故在这里显式失败。
    """
    d = DataConfig
    if not (d.TRAIN_END_DATE < d.VAL_START_DATE):
        raise ValueError(f"划分日期错误: TRAIN_END_DATE={d.TRAIN_END_DATE} 必须早于 "
                         f"VAL_START_DATE={d.VAL_START_DATE}")
    if not (d.VAL_START_DATE <= d.VAL_END_DATE):
        raise ValueError(f"划分日期错误: VAL_START_DATE={d.VAL_START_DATE} 不能晚于 "
                         f"VAL_END_DATE={d.VAL_END_DATE}")
    if not (d.VAL_END_DATE < d.TEST_START_DATE):
        raise ValueError(f"划分日期错误: VAL_END_DATE={d.VAL_END_DATE} 必须早于 "
                         f"TEST_START_DATE={d.TEST_START_DATE}")

def eval_window_bounds(stock_info_list, start_date, end_date):
    """评估窗口的**预测日**范围。

    - 首个预测日：区间内第一个交易日（start_date 当天或其后的第一个交易日）；
    - 末个预测日：满足整段读取窗口（含涨停过滤多读的 buffer 日）不越过
      end_date 的最后一个交易日，即 times[last_idx - FUTURE_DAYS - 1]
      （last_idx = 最后一个 <= end_date 的数据下标）。
      标签窗口读到 t+FUTURE_DAYS、涨停过滤还会读到 t+FUTURE_DAYS+1，所以末个
      预测日比 end_date 早 FUTURE_DAYS+1 个交易日；打印范围必须按预测日口径，
      否则会比实际评估集多报几天。

    跨股票取最小首个日、最大末日，用于把「验证集」三个字变成可核对的日期范围。
    """
    check_split_dates()
    future_days = DataConfig.FUTURE_DAYS
    # 与 create_fixed_evaluation_dataset 同义：0/None = 到数据最新交易日
    if not end_date:
        end_date = None
    first = last = None
    for stock_info in stock_info_list:
        times = stock_info.get('times')
        if times is None:
            continue
        times = np.asarray(times)
        after = times[times >= start_date]
        if len(after):
            d = int(after[0])
            first = d if first is None else min(first, d)
        if end_date is None:
            last_idx = len(times) - 1
        else:
            mask = np.where(times <= end_date)[0]
            if len(mask) == 0:
                continue
            last_idx = int(mask[-1])
        pred_idx = last_idx - future_days - 1
        if pred_idx >= 0:
            d = int(times[pred_idx])
            last = d if last is None else max(last, d)
    return first, last

def create_fixed_evaluation_dataset(test_stock_info, feature_normalizer=None,
                                     start_key='test_split_point', end_key=None,
                                     start_date=None, end_date=None,
                                     return_keys=False):
    """
    创建固定评估数据集（向量化批处理）

    只包含完整样本（available_days == FUTURE_DAYS），用于模型评估

    Args:
        test_stock_info: 评估集股票信息列表（验证集或测试集）
        feature_normalizer: 可选的特征归一化器实例
        start_key: stock_info 中评估起始位置的键名（默认 'test_split_point'）
        end_key: stock_info 中评估结束位置的键名（默认 None，表示到数据末尾）
                 验证集传 'test_split_point' 表示验证样本截止到测试集之前
        start_date: 可选(int YYYYMMDD)。给定后 start_key 被忽略，评估区间的
                    **首个预测日**恰好落在 start_date 当天。
        end_date: 可选(int YYYYMMDD)。给定后 end_key 被忽略，评估区间的
                  **整段读取窗口**（标签 T+1~T+3 与涨停过滤多读的 buffer 日）
                  不越过 end_date：末个预测日 t 满足 t+FUTURE_DAYS+1 <= end_date。
                  0 与 None 等价，表示到数据最新交易日（与 config 的约定一致）。
                  必须与 start_date 语义一致，否则 [start,end] 区间会错位。
        return_keys: True 时额外返回每个样本的 (stock_idx, start_idx)，顺序与输入数组一致。

    ⚠ 口径统一：验证集与测试集都走日期窗口（start_date/end_date），
      首个预测日 = 区间起始日当天（或其后的第一个交易日）。
      旧的 start_key/end_key 分支从 split_point 起，首个预测日比区间起始日晚
      约 CONTEXT_LENGTH 个交易日，窗口整体后移；该分支现在只作为未给日期时的
      兼容路径保留。

    返回: (inputs, targets, cumulative_returns, day_indices, daily_returns,
          tradeable_mask[, keys])
    """
    check_split_dates()
    # 0 与 None 同义：到数据最新交易日。只写 `is not None` 会把 0 当成
    # 00000101 的具体日期，评估集直接为空；config 里 0 的承诺必须在这里兑现。
    if not end_date:
        end_date = None
    context_length = DataConfig.CONTEXT_LENGTH
    future_days = DataConfig.FUTURE_DAYS
    required_length = DataConfig.REQUIRED_LENGTH
    ma_window = DataConfig.MA_WINDOW
    limit_threshold = DataConfig.LIMIT_THRESHOLD
    filter_last_day = DataConfig.FILTER_CONTEXT_LAST_DAY_LIMIT_UP
    label_day1_use_open = DataConfig.LABEL_DAY1_USE_OPEN

    eval_inputs = []
    eval_targets = []
    eval_cumulative_returns = []
    eval_day_indices = []
    eval_daily_returns = []
    eval_tradeable_masks = []
    eval_keys = [] if return_keys else None
    price_stats = {'windows': 0, 'price_filter_windows': 0,
                   'price_filter_positives': 0}

    for stock_idx, stock_info in enumerate(test_stock_info):
        data_length = len(stock_info['data'])
        times_info = stock_info.get('times')

        # ---- 起点 ----
        if start_date is not None:
            # [start_date, ...] 口径：ignore train/val/test 划分。
            # start_min = begin_idx - CONTEXT_LENGTH + 1（并夹到 >=1），
            # 使"首个预测日"恰好落在 begin 当天——模型用 begin 之前的历史做上下文。
            # 上下文是 begin 之前的真实行情，不存在前视泄漏。
            if times_info is None:
                continue
            mask = np.where(np.asarray(times_info) >= start_date)[0]
            if len(mask) == 0:
                continue
            begin_idx = int(mask[0])
            split_point = max(1, begin_idx - context_length + 1)
            start_min = max(1, split_point)
        else:
            # 旧口径：从 split_point 起，首个预测日 = split_point + CONTEXT_LENGTH - 1
            split_point = stock_info.get(start_key, 0)
            start_min = max(1, split_point)

        # ---- 终点 ----
        if end_date is not None:
            # 语义：**整段读取窗口都不越过 end_date**。
            # 预测日下标 t = start_idx + CONTEXT_LENGTH - 1，标签/收益读 t+1 ~ t+FUTURE_DAYS；
            # 涨停过滤还会读到 t+FUTURE_DAYS+1（required_length 含 1 个 buffer 日）。
            # 故要求 start_idx + required_length - 1 <= end_date，即
            # start_max = last_idx - required_length + 1（last_idx = 最后一个 <= end_date
            # 的数据下标）—— 与训练侧 train_end_idx = 截止边界 - required_length 同一口径。
            # 只约束预测日（t <= end_date）会让窗口末端 FUTURE_DAYS 个预测日的标签读到
            # end_date 之后，评估集因此不可复现；只约束标签窗口则让涨停过滤读到之后 1 天，
            # 末样本的保留取决于 end_date 之后第一个交易日。
            # 代价：测试窗末端少 FUTURE_DAYS+1(=4) 个预测日。
            if times_info is None:
                continue
            mask_end = np.where(np.asarray(times_info) <= end_date)[0]
            if len(mask_end) == 0:
                continue
            start_max = int(mask_end[-1]) - required_length + 1
        elif end_key is not None:
            end_point = stock_info.get(end_key, data_length)
            start_max = min(end_point, data_length) - required_length
        else:
            start_max = data_length - required_length
        start_max = min(start_max, data_length - required_length)

        if start_max < start_min:
            continue

        inputs, targets, returns_arr, keys, _, daily_rets, tradeable_mask = _vectorized_process_stock(
            stock_info, stock_idx,
            context_length, future_days, required_length,
            ma_window, limit_threshold, filter_last_day,
            label_day1_use_open,
            generate_label, calculate_returns,
            start_min_override=start_min,
            start_max_override=start_max,
            filter_stats=price_stats,
        )

        if inputs is None:
            continue

        eval_inputs.append(inputs)
        eval_targets.append(targets)
        eval_cumulative_returns.append(returns_arr)

        # 计算 day_index（predict_day - split_point）
        for _, start_idx in keys:
            eval_day_indices.append(start_idx + context_length - split_point)
        if return_keys:
            eval_keys.extend(keys)

        # daily_returns：从向量化批处理中收集逐样本的逐日收益
        eval_daily_returns.extend(daily_rets)

        # tradeable_mask：开盘涨停过滤（评估阶段排除不可交易样本）
        eval_tradeable_masks.append(tradeable_mask)

    if len(eval_inputs) == 0:
        raise ValueError("固定评估集为空：test_stock_info中没有可用样本")

    eval_inputs_array = np.concatenate(eval_inputs, axis=0)
    eval_targets_array = np.concatenate(eval_targets, axis=0)
    eval_returns_array = np.concatenate(eval_cumulative_returns, axis=0)
    eval_tradeable_mask_array = np.concatenate(eval_tradeable_masks, axis=0)
    # 释放分块列表（其总大小与拼接后的 array 相当），降低大评估集(--begin 多年)峰值内存
    del eval_inputs, eval_targets, eval_cumulative_returns, eval_tradeable_masks

    # 批量细处理：原地归一化（大评估集如 --begin 多年回测时省下一份等大的临时数组）
    if feature_normalizer is not None:
        eval_inputs_array = feature_normalizer.transform_batch(
            eval_inputs_array, out=eval_inputs_array
        )
        # 过滤归一化后产生的NaN/Inf样本（分块计算 finite_mask，避免 [N, ctx*feat] 整体展开占内存）
        n_eval = len(eval_inputs_array)
        finite_mask = np.ones(n_eval, dtype=bool)
        feat_chunk = 100000
        for s in range(0, n_eval, feat_chunk):
            e = min(s + feat_chunk, n_eval)
            finite_mask[s:e] = np.all(np.isfinite(eval_inputs_array[s:e].reshape(e - s, -1)), axis=1)
        if not np.all(finite_mask):
            removed = np.sum(~finite_mask)
            print(f"  ⚠ 归一化后{removed}个样本包含NaN/Inf，已过滤")
            eval_inputs_array = eval_inputs_array[finite_mask]
            eval_targets_array = eval_targets_array[finite_mask]
            eval_returns_array = eval_returns_array[finite_mask]
            eval_tradeable_mask_array = eval_tradeable_mask_array[finite_mask]
            eval_day_indices = [d for d, m in zip(eval_day_indices, finite_mask) if m]
            eval_daily_returns = [r for r, m in zip(eval_daily_returns, finite_mask) if m]
            if return_keys:
                eval_keys = [k for k, m in zip(eval_keys, finite_mask) if m]

    total_candidates = price_stats['windows']
    dropped = price_stats['price_filter_windows']
    pct = (dropped / total_candidates * 100) if total_candidates else 0.0
    print(f"  高价/无效收盘价过滤(预测日不复权收盘价非有限或>"
          f"{DataConfig.MAX_UNADJ_CLOSE_PRICE:g}): "
          f"丢弃 {dropped}/{total_candidates} 个候选窗口（{pct:.1f}%），"
          f"其中正样本 {price_stats['price_filter_positives']} 个")

    result = (eval_inputs_array, eval_targets_array,
              eval_returns_array, np.asarray(eval_day_indices),
              eval_daily_returns, eval_tradeable_mask_array)
    if return_keys:
        return result + (eval_keys,)
    return result

def create_recent_days_dataset(test_stock_info, feature_normalizer=None, max_days=15):
    """
    创建最近几天的数据集（向量化批处理版，包含临时样本，用于展示）

    Args:
        test_stock_info: 测试集股票信息列表
        feature_normalizer: 可选的特征归一化器实例
        max_days: 只生成最近 max_days 天的样本，避免遍历整个测试期
    """
    context_length = DataConfig.CONTEXT_LENGTH
    future_days = DataConfig.FUTURE_DAYS
    required_length = DataConfig.REQUIRED_LENGTH
    ma_window = DataConfig.MA_WINDOW
    limit_threshold = DataConfig.LIMIT_THRESHOLD
    filter_last_day = DataConfig.FILTER_CONTEXT_LAST_DAY_LIMIT_UP
    label_day1_use_open = DataConfig.LABEL_DAY1_USE_OPEN

    recent_inputs = []
    recent_cumulative_returns = []
    recent_day_indices = []
    recent_available_days = []

    for stock_idx, stock_info in enumerate(test_stock_info):
        data_length = len(stock_info['data'])
        test_split_point = stock_info.get('test_split_point', 0)

        start_max = data_length - context_length - 1
        start_min = max(1, test_split_point, start_max - max_days + 1)

        if start_max < start_min:
            continue

        # require_full_future=False: 允许不完整的未来数据（最近几天可能还没走完）
        # compute_labels=False: 不需要标签（仅用于推理展示）
        inputs, _, returns_arr, keys, avail, _, tradeable_mask = _vectorized_process_stock(
            stock_info, stock_idx,
            context_length, future_days,
            min(required_length, data_length - start_min),
            ma_window, limit_threshold, filter_last_day,
            label_day1_use_open,
            generate_label, calculate_returns,
            check_limit_up=True,
            require_full_future=False,
            compute_labels=False,
            compute_returns=True,
            start_min_override=start_min,
            start_max_override=start_max,
            return_daily_returns=False,
        )

        if inputs is None:
            continue

        # 过滤：排除T+1开盘价接近涨停的不可交易样本
        # 近期选股路径始终过滤（与评估阶段一致），不受 FILTER_LIMIT_UP_OPEN 控制。
        if not np.all(tradeable_mask):
            keep = tradeable_mask
            inputs = inputs[keep]
            returns_arr = returns_arr[keep]
            avail = avail[keep]
            keys = [k for k, m in zip(keys, keep) if m]

        # 批量细处理
        if feature_normalizer is not None:
            inputs = feature_normalizer.transform_batch(inputs)
            finite_mask = np.all(np.isfinite(inputs.reshape(len(inputs), -1)), axis=1)
            if not np.all(finite_mask):
                inputs = inputs[finite_mask]
                returns_arr = returns_arr[finite_mask]
                avail = avail[finite_mask]
                keys = [k for k, m in zip(keys, finite_mask) if m]

        recent_inputs.append(inputs)
        recent_cumulative_returns.append(returns_arr)
        recent_available_days.append(avail)

        for _, start_idx in keys:
            day_index = start_idx + context_length - test_split_point
            recent_day_indices.append(day_index)

    if len(recent_inputs) == 0:
        return None, None, None, None

    return (np.concatenate(recent_inputs),
            np.concatenate(recent_cumulative_returns),
            np.asarray(recent_day_indices),
            np.concatenate(recent_available_days))

def normalize_and_validate_context_window(stock_data, start_idx, context_length,
                                          check_limit_up=True, required_length=None,
                                          feature_normalizer=None,
                                          apply_fine_normalization=True):
    """
    统一的上下文窗口归一化和验证函数

    用于消除 run.py 和 data.py 中的代码重复。
    执行完整的数据验证和归一化流程，与 _vectorized_process_stock 保持一致。

    数据处理分两阶段：
        - 粗处理：CSV → 归一化格式
            - OHLC: open_rel/close_rel 相对前日收盘价（clip [-0.1,0.1]）；high/low 距开盘运动总量（恒≥0/≤0，无clip）；wick_up/wick_dn/body_ratio 影线/实体占比（除零守卫，[0,1]）
            - VWAP: 相对当日收盘价偏离，clip [-0.1, 0.1]（价格类特征）
            - 成交量: (volume_i - MA_N) / MA_N，MA_N 为过去 N 日均量，无 clip
        - 细处理：归一化 → 标准化数据（均值≈0，方差≈1）

    Args:
        stock_data: 股票原始数据 [N, 16]（contract.SAMPLE_COLUMNS）
        start_idx: 上下文窗口起始索引（需要 >= 1，因为需要前一天作为基准）
        context_length: 上下文窗口长度
        check_limit_up: 是否检查涨停（默认 True）
        required_length: 完整采样窗口长度（用于涨停过滤），如果为 None 则只检查上下文窗口
        feature_normalizer: 可选的特征归一化器实例，用于细处理阶段
        apply_fine_normalization: 是否应用细处理（默认 True）。设为 False 时只执行粗处理。

    Returns:
            input_seq: [context_length, 18] 归一化后的输入序列，或 None（如果验证失败）
            - 粗处理后：open_rel/close_rel/vwap: [-0.1, 0.1], high/low: 距开盘运动总量, wick_up/wick_dn/body_ratio: [0,1], 成交量: 相对N日均值变化率
            - 细处理后：均值≈0，方差≈1

    验证项：
        1. 基准日（start_idx-1）的 OHLC、VWAP 和 volume 非零
        2. 上下文窗口的 close 和 volume 非零
        3. 高价过滤：上下文最后一天（预测日）的不复权收盘价为有限值且不超过
           DataConfig.MAX_UNADJ_CLOSE_PRICE（默认 40.0）
        4. 涨停过滤：窗口内任何一天涨跌幅不超过 11%
        5. 上下文最后一天涨停过滤（可选，通过 DataConfig 控制）
        6. 归一化后无 nan/inf
    """
    if start_idx < 1:
        return None
    
    if required_length is None:
        required_length = context_length
    
    input_seq_raw = stock_data[start_idx:start_idx + context_length]
    prev_day_data = stock_data[start_idx - 1]

    prev_close = prev_day_data[3]
    prev_volume = prev_day_data[5]
    if prev_close == 0 or prev_volume == 0 or np.any(prev_day_data[:4] == 0):
        return None
    
    closes = input_seq_raw[:, 3]
    vwaps = input_seq_raw[:, 4]
    volumes = input_seq_raw[:, 5]
    if np.any(closes == 0) or np.any(volumes == 0):
        return None

    # 高价过滤：必须用**不复权**收盘价（CLOSE_RAW_IDX），判上下文最后一天（预测日）。
    # CLOSE_IDX 存的是后复权价，它随时间膨胀（复权因子单调递增），
    # 用它判阈值会让越靠近今天的样本被误杀越严重 —— 正好毁掉验证/测试集。
    # 非有限值（NaN/inf）同样判为无效：与阈值比较为 False，不能因为这一点放行。
    close_raw_last = input_seq_raw[:, CLOSE_RAW_IDX][-1]
    if (not np.isfinite(close_raw_last)
            or close_raw_last > DataConfig.MAX_UNADJ_CLOSE_PRICE):
        return None

    if check_limit_up:
        sample_window_start = start_idx - 1
        sample_window_end = start_idx + required_length
        sample_data = stock_data[sample_window_start:sample_window_end]

        limit_threshold = 0.11
        for day_idx in range(1, len(sample_data)):
            today_close = sample_data[day_idx, 3]
            yesterday_close = sample_data[day_idx - 1, 3]

            if yesterday_close == 0:
                return None
            daily_return = (today_close - yesterday_close) / yesterday_close
            if abs(daily_return) > limit_threshold:
                return None

    # 上下文最后一天涨停过滤（独立于 check_limit_up，仅受 DataConfig 控制）
    if DataConfig.FILTER_CONTEXT_LAST_DAY_LIMIT_UP:
        last_day_idx = start_idx + context_length - 1
        prev_day_idx = start_idx + context_length - 2
        prev_day_close = stock_data[prev_day_idx, 3]
        last_day_close = stock_data[last_day_idx, 3]

        if prev_day_close == 0:
            return None
        last_day_return = (last_day_close - prev_day_close) / prev_day_close
        if last_day_return >= DataConfig.LIMIT_THRESHOLD:
            return None

    input_seq = np.empty((context_length, ModelConfig.INPUT_DIM), dtype=np.float32)

    # OHLC 编码：
    #   列0/列3 open_rel/close_rel：相对前一日收盘价，反映隔夜跳空与当日涨跌
    #   列1/列2 high/low「距开盘运动总量」：high_rel=(高−开)/开 恒≥0、low_rel=(低−开)/开 恒≤0，
    #     保留原始运动口径（不含 clip，跳空/涨跌停尺度直接可见）
    #   列15/16/17 wick_up/wick_dn/body_ratio：标准K线解剖占比（2026-08 新增形态域）：
    #     wick_up    = (高 − max(开,收)) / (高 − 低)      ∈ [0,1]，0=光头(无上影)
    #     wick_dn    = (min(开,收) − 低) / (高 − 低)      ∈ [0,1]，0=探底回升无下探
    #     body_ratio = 1 − wick_up − wick_dn              ∈ [0,1]，实体占比
    #     恒等式：上影+实体+下影 = 全幅。一字板/同价日(高低差≈0)守卫填 0。
    # 注意：0 是影线占比的支持域端点而非分布中心——"典型影线水平"才是日常中心；
    # 该不对称性由 normalizer 的端点焊死检测与评估器的自适应参考点承接。
    opens = input_seq_raw[:, 0]

    # open_rel / close_rel：idx0 相对 prev_close，idx1+ 相对前日收盘价
    input_seq[0, 0] = (input_seq_raw[0, 0] - prev_close) / prev_close
    input_seq[0, 3] = (input_seq_raw[0, 3] - prev_close) / prev_close
    if context_length > 1:
        prev_closes = closes[:-1]
        safe_pc = np.where(prev_closes != 0, prev_closes, 1.0)
        input_seq[1:, 0] = (input_seq_raw[1:, 0] - prev_closes) / safe_pc
        input_seq[1:, 3] = (input_seq_raw[1:, 3] - prev_closes) / safe_pc

    # high / low：距开盘运动总量（保留口径，无 clip）
    safe_opens = np.where(opens != 0, opens, 1.0)
    input_seq[:, 1] = (input_seq_raw[:, 1] - opens) / safe_opens
    input_seq[:, 2] = (input_seq_raw[:, 2] - opens) / safe_opens

    # wick_up / wick_dn / body_ratio：标准影线占比（K线解剖形态域，新增列）
    # 三列都在 float64 下算完再写进 float32 的 input_seq：body_ratio 若在写入后
    # 用 float32 的 wick 反算，会和向量化路径（float64 算完再 cast）差 1 ulp，
    # 经分位数变换放大后约 0.03 个标准差。
    closes_arr = input_seq_raw[:, 3]
    ranges = input_seq_raw[:, 1] - input_seq_raw[:, 2]
    degenerate = ~(ranges > safe_opens * 1e-6)     # 一字板/浮点级噪声振幅
    safe_rng = np.where(degenerate, 1.0, ranges)
    wick_up = np.clip(np.where(degenerate, 0.0,
                       (input_seq_raw[:, 1] - np.maximum(opens, closes_arr)) / safe_rng), 0.0, 1.0)
    wick_dn = np.clip(np.where(degenerate, 0.0,
                       (np.minimum(opens, closes_arr) - input_seq_raw[:, 2]) / safe_rng), 0.0, 1.0)
    input_seq[:, 15] = wick_up
    input_seq[:, 16] = wick_dn
    input_seq[:, 17] = np.clip(1.0 - wick_up - wick_dn, 0.0, 1.0)

    # VWAP: 相对当日收盘价的偏离（捕捉盘中均价与收盘价的关系）
    # > 0: 均价高于收盘 → 盘中强势但尾盘回落（抛压）
    # < 0: 均价低于收盘 → 盘中弱势但尾盘拉升（买盘强）
    input_seq[:, 4] = (vwaps - closes) / closes

    N = DataConfig.MA_WINDOW

    # 只 clip 价格相对偏离类：open_rel(列0)/close_rel(列3)/vwap(列4) 仍在 ±0.1（涨跌停尺度）
    # wick_up(列15)/wick_dn(列16)/body_ratio(列17) 天然落在 [0,1] 且已在其构造处裁剪，无需再 clip
    np.clip(input_seq[:, 0], -0.1, 0.1, out=input_seq[:, 0])
    np.clip(input_seq[:, 3], -0.1, 0.1, out=input_seq[:, 3])
    np.clip(input_seq[:, 4], -0.1, 0.1, out=input_seq[:, 4])

    abs_indices = start_idx + np.arange(context_length)

    # 成交量(col 5): 相对前 N 日均值的变化率
    if start_idx >= N:
        full_col = stock_data[:, 5]
        cumsum = np.empty(len(full_col) + 1, dtype=np.float64)
        cumsum[0] = 0
        np.cumsum(full_col, out=cumsum[1:])
        ma_values = (cumsum[abs_indices] - cumsum[abs_indices - N]) / N
        if np.any(~np.isfinite(ma_values)) or np.any(ma_values <= 0):
            return None
        input_seq[:, 5] = (volumes - ma_values) / ma_values
    else:
        left_starts = np.maximum(0, abs_indices - N)
        deficits = N - (abs_indices - left_starts)
        full_col = stock_data[:, 5]
        ma_values = np.empty(context_length, dtype=np.float32)
        for k in range(context_length):
            if deficits[k] > 0:
                ma_values[k] = np.mean(np.concatenate([
                    full_col[left_starts[k]:abs_indices[k]],
                    full_col[abs_indices[k] + 1:abs_indices[k] + 1 + deficits[k]]
                ]))
            else:
                ma_values[k] = np.mean(full_col[left_starts[k]:abs_indices[k]])
        if np.any(~np.isfinite(ma_values)) or np.any(ma_values <= 0):
            return None
        input_seq[:, 5] = (volumes - ma_values) / ma_values

    # m5/m10/m20、MACD 四列、布林带两列：数据库中已预计算，列位与原始列一一对应（第 6-14 列直传）
    input_seq[:, 6:15] = input_seq_raw[:, 6:15]

    # ========== 细处理阶段（可选）==========
    # 应用高级特征归一化，将粗处理结果转换为均值≈0、方差≈1的标准化数据
    if apply_fine_normalization and feature_normalizer is not None:
        input_seq = feature_normalizer.transform(input_seq)

    if np.any(~np.isfinite(input_seq)):
        return None

    return input_seq

def _count_label_positive_starts(stock_data, starts, context_length, future_days,
                                 label_day1_use_open, label_fn):
    """统计给定窗口按标签口径为正的样本数（只用于高价过滤的丢弃量统计）。

    与 `_vectorized_process_stock` 的标签计算同口径：Day1 按开关取开盘→收盘或
    前收→收盘，Day2/Day3 收盘→收盘；调用方传入的 starts 都满足完整未来窗口。
    分母为 0 的位置按 NaN/inf 处理（标签比较为 False → 0），不额外兜底。
    """
    starts = np.asarray(starts, dtype=np.intp)
    fs = starts + context_length
    context_last_close = stock_data[starts + context_length - 1, 3]
    f_closes = np.stack(
        [stock_data[fs + d, 3] for d in range(future_days)], axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        safe_ctx = np.where(context_last_close != 0, context_last_close, 1.0)
        t1_open = stock_data[fs, 0]
        safe_open = np.where(t1_open != 0, t1_open, 1.0)
        safe_c0 = np.where(f_closes[:, 0] != 0, f_closes[:, 0], 1.0)
        safe_c1 = np.where(f_closes[:, 1] != 0, f_closes[:, 1], 1.0)
        if label_day1_use_open:
            day1 = (f_closes[:, 0] - t1_open) / safe_open
        else:
            day1 = (f_closes[:, 0] - context_last_close) / safe_ctx
        day2 = (f_closes[:, 1] - f_closes[:, 0]) / safe_c0
        day3 = (f_closes[:, 2] - f_closes[:, 1]) / safe_c1

    label_batch = getattr(label_fn, 'batch', None)
    if label_batch is not None:
        return int(np.sum(label_batch(day1, day2, day3).astype(bool)))
    return int(sum(
        1 for d1, d2, d3 in zip(day1, day2, day3)
        if label_fn(day1_change=d1, day2_change=d2, day3_change=d3) == 1
    ))


def _vectorized_process_stock(stock_info, stock_idx, context_length, future_days,
                              required_length, ma_window, limit_threshold,
                              filter_last_day_limit_up, label_day1_use_open,
                              label_fn, returns_fn,
                              check_limit_up=True,
                              require_full_future=True,
                              compute_labels=True,
                              compute_returns=True,
                              start_min_override=None,
                              start_max_override=None,
                              excluded_market_dates=None,
                              compute_keys=True,
                              return_daily_returns=True,
                              filter_stats=None):
    """
    向量化处理单只股票的所有合法窗口

    将原本 N 次 Python 函数调用合并为一次 numpy 批处理，
    消除 Python 循环调度开销，预期加速 10-20 倍。

    Args:
        stock_info: 单只股票信息字典
        stock_idx: 股票索引（用于 sample_key）
        context_length: 上下文窗口长度
        future_days: 未来天数
        required_length: 完整采样窗口长度
        ma_window: MA均线窗口
        limit_threshold: 涨停阈值
        filter_last_day_limit_up: 是否过滤上下文最后一天涨停
        label_day1_use_open: Day1是否使用开盘价
        label_fn: generate_label 函数引用
        returns_fn: calculate_returns 函数引用
        check_limit_up: 是否检查涨停过滤（默认 True）
        require_full_future: 是否要求完整的 future_days 数据（默认 True）
            False 时允许部分未来数据，仅要求至少 1 天
        compute_labels: 是否计算标签（默认 True）
        compute_returns: 是否计算累计收益（默认 True）
        start_min_override: 覆盖默认的采样起始范围（用于评估集等非训练场景）
        start_max_override: 覆盖默认的采样截止范围
        compute_keys: 是否构建 (stock_idx, start_idx) 键列表（temporal 采样与快照录制
            需要，其余场景传 False 省去百万级 tuple 构建）
        return_daily_returns: 是否物化变长逐日收益列表（评估集需要；
            训练池等只消费累计收益的场景传 False，省去逐样本列表构建）
        filter_stats: 可选的累计统计字典（由调用方跨股票聚合）。传 None 不计。
            键 windows / price_filter_windows / price_filter_positives 分别累计
            候选窗口数、被高价/无效收盘价过滤丢弃的窗口数、其中按标签口径为正的
            样本数。compute_labels=False 时只累计前两项。

    Returns:
        (inputs, targets, returns_arr, keys, available_days, daily_returns_list) 或
        (None, None, None, None, None, None)
        available_days: [Nv] int 数组，每行有多少天有效的未来数据
        daily_returns_list: list[list[float]]，每样本的逐日收益（变长 1-3）
    """
    stock_data = stock_info['data']
    T = len(stock_data)

    # 范围计算：支持 override（评估集等非训练场景不使用 train_start/train_end）
    if start_min_override is not None:
        range_min = max(1, start_min_override)
    else:
        range_min = max(1, stock_info.get('train_start_idx', 0) + 1)

    if start_max_override is not None:
        range_max = start_max_override
    else:
        range_max = stock_info.get('train_end_idx', T)

    excluded = stock_info.get('excluded_positions', set())

    max_valid_start = T - required_length
    if max_valid_start < range_min:
        return None, None, None, None, None, None, None

    all_starts = np.arange(range_min, min(range_max, max_valid_start) + 1)

    if excluded and not start_min_override:
        excl_arr = np.array(sorted(excluded), dtype=np.intp)
        mask = ~np.isin(all_starts, excl_arr)
        all_starts = all_starts[mask]

    N = len(all_starts)
    if N == 0:
        return None, None, None, None, None, None, None

    C = context_length
    offsets = np.arange(C, dtype=np.intp)
    window_idx = all_starts[:, None] + offsets[None, :]
    raw_windows = stock_data[window_idx]
    prev_days = stock_data[all_starts - 1]

    valid = np.ones(N, dtype=bool)
    if filter_stats is not None:
        filter_stats['windows'] = filter_stats.get('windows', 0) + N

    valid &= prev_days[:, 3] != 0
    valid &= prev_days[:, 5] != 0
    valid &= np.all(prev_days[:, :4] != 0, axis=1)
    valid &= np.all(raw_windows[:, :, 3] != 0, axis=1)
    valid &= np.all(raw_windows[:, :, 5] != 0, axis=1)
    # 高价过滤：用**不复权**收盘价（CLOSE_RAW_IDX）判上下文最后一天（预测日）。
    # CLOSE_IDX 是后复权价，随时间膨胀，用它判定会系统性误杀近年样本。
    # 非有限值必须并入无效：NaN 与阈值比较为 False，只写 `> 阈值` 会让 NaN
    # 从「无效」悄悄变成「有效」。
    close_raw_last = raw_windows[:, -1, CLOSE_RAW_IDX]
    bad_price = (~np.isfinite(close_raw_last)
                 | (close_raw_last > DataConfig.MAX_UNADJ_CLOSE_PRICE))
    valid &= ~bad_price
    if filter_stats is not None and np.any(bad_price):
        filter_stats['price_filter_windows'] = (
            filter_stats.get('price_filter_windows', 0) + int(bad_price.sum()))
        if compute_labels:
            filter_stats['price_filter_positives'] = (
                filter_stats.get('price_filter_positives', 0)
                + _count_label_positive_starts(
                    stock_data, all_starts[bad_price], context_length,
                    future_days, label_day1_use_open, label_fn))

    # 涨停过滤（可选）
    if check_limit_up:
        sample_offsets = np.arange(required_length + 1, dtype=np.intp)
        sample_idx = (all_starts[:, None] - 1) + sample_offsets[None, :]
        sample_idx = np.clip(sample_idx, 0, T - 1)

        sample_closes = stock_data[sample_idx][:, :, 3]
        prev_c = sample_closes[:, :-1]
        curr_c = sample_closes[:, 1:]
        valid &= np.all(prev_c != 0, axis=1)
        safe_prev_c = np.where(prev_c != 0, prev_c, 1.0)
        daily_rets_sample = (curr_c - prev_c) / safe_prev_c

        in_bounds = sample_idx < T
        in_bounds &= sample_idx >= 0
        in_bounds_inner = in_bounds[:, 1:]
        daily_rets_sample = np.where(in_bounds_inner, daily_rets_sample, 0.0)
        valid &= np.all(np.abs(daily_rets_sample) <= 0.11, axis=1)

    if filter_last_day_limit_up:
        last_close = raw_windows[:, -1, 3]
        prev_last_close = raw_windows[:, -2, 3]
        safe_plc = np.where(prev_last_close != 0, prev_last_close, 1.0)
        last_ret = (last_close - prev_last_close) / safe_plc
        valid &= last_ret < limit_threshold

    # 极端行情过滤：未来窗口（T+1 ~ T+future_days）落在极端日期的样本直接剔除
    if excluded_market_dates:
        times_arr = stock_info.get('times')
        if times_arr is not None:
            times_arr = np.asarray(times_arr)
            future_offsets = np.arange(context_length, context_length + future_days)
            future_idx = all_starts[:, None] + future_offsets[None, :]   # [N, future_days]
            future_idx = np.clip(future_idx, 0, len(times_arr) - 1)
            future_dates = times_arr[future_idx]                          # [N, future_days]
            excluded_arr = np.fromiter(excluded_market_dates, dtype=times_arr.dtype)
            extreme_mask = np.any(np.isin(future_dates, excluded_arr), axis=1)
            valid &= ~extreme_mask

    # 池区间断档：区间外的行被 JOIN 剔除，序列首尾相接，接缝两侧的"相邻两天"其实隔了
    # 几个月甚至几年。整个读取范围必须落在一段连续区间内：
    #   [窗口起点前 ma_window 天, 窗口末尾] = [s - ma_window, s + required_length - 1]
    # 左端取 s - ma_window 而不是 s - 1：成交量均线要回看 s-ma_window ~ s-1，是唯一
    # 读到窗口之外的特征。只用 s-1 会让接缝后第 1~ma_window-1 天起步的窗口留下
    # "均线混着几个月前成交量"的样本。
    # 不能用"日期间隔"判定：普通停牌也会让日期跳，而复牌跳空是明确保留的正常事件。
    gap_ranges = stock_info.get('pool_gap_ranges')
    if gap_ranges:
        times_arr = np.asarray(stock_info['times'])
        T_time = len(times_arr)
        w_start = times_arr[np.clip(all_starts - ma_window, 0, T_time - 1)]
        w_end = times_arr[np.clip(all_starts + required_length - 1, 0, T_time - 1)]
        for gap_left, gap_right in gap_ranges:
            valid &= ~((w_start < gap_right) & (w_end > gap_left))

    if not np.any(valid):
        return None, None, None, None, None, None, None

    vs = all_starts[valid]
    raw_w = raw_windows[valid]
    prev_d = prev_days[valid]
    Nv = len(vs)

    input_seqs = np.empty((Nv, C, ModelConfig.INPUT_DIM), dtype=np.float32)

    closes_w = raw_w[:, :, 3]
    opens_w = raw_w[:, :, 0]
    prev_close = prev_d[:, 3:4]
    safe_prev_close = np.where(prev_close != 0, prev_close, 1.0)

    # OHLC 编码：
    #   列0/列3 open_rel/close_rel: 相对前一日收盘价
    #   列1/列2 high/low「距开盘运动总量」: high_rel=(高−开)/开 恒≥0、low_rel=(低−开)/开 恒≤0
    #   列15/16/17 wick_up/wick_dn/body_ratio: 标准影线占比 ∈[0,1]（窗口版同款公式；一字板守卫填0）
    input_seqs[:, 0, 0] = (raw_w[:, 0, 0] - prev_close[:, 0]) / safe_prev_close[:, 0]
    input_seqs[:, 0, 3] = (raw_w[:, 0, 3] - prev_close[:, 0]) / safe_prev_close[:, 0]

    if C > 1:
        closes_prev = closes_w[:, :-1]
        safe_cp = np.where(closes_prev != 0, closes_prev, 1.0)
        input_seqs[:, 1:, 0] = (raw_w[:, 1:, 0] - closes_prev) / safe_cp
        input_seqs[:, 1:, 3] = (raw_w[:, 1:, 3] - closes_prev) / safe_cp

    # high / low：距开盘运动总量（保留口径，无 clip）
    safe_opens = np.where(opens_w != 0, opens_w, 1.0)
    input_seqs[:, :, 1] = ((raw_w[:, :, 1] - opens_w) / safe_opens).astype(np.float32)
    input_seqs[:, :, 2] = ((raw_w[:, :, 2] - opens_w) / safe_opens).astype(np.float32)

    # wick_up / wick_dn / body_ratio：标准影线占比（K线解剖形态域，新增列）
    closes_w_body = np.maximum(opens_w, closes_w)      # 实体上沿
    body_bottom = np.minimum(opens_w, closes_w)        # 实体下沿
    rngs = raw_w[:, :, 1] - raw_w[:, :, 2]
    degenerate = ~(rngs > safe_opens * 1e-6)           # 一字板/浮点级噪声振幅 → 填0
    safe_rngs = np.where(degenerate, 1.0, rngs)
    wick_up = np.clip(np.where(degenerate, 0.0,
                       (raw_w[:, :, 1] - closes_w_body) / safe_rngs), 0.0, 1.0)
    wick_dn = np.clip(np.where(degenerate, 0.0,
                       (body_bottom - raw_w[:, :, 2]) / safe_rngs), 0.0, 1.0)
    input_seqs[:, :, 15] = wick_up.astype(np.float32)
    input_seqs[:, :, 16] = wick_dn.astype(np.float32)
    input_seqs[:, :, 17] = np.clip(1.0 - wick_up - wick_dn, 0.0, 1.0).astype(np.float32)

    vwaps_w = raw_w[:, :, 4]
    safe_closes_w = np.where(closes_w != 0, closes_w, 1.0)
    input_seqs[:, :, 4] = (vwaps_w - closes_w) / safe_closes_w

    # 只 clip 价格相对偏离类：open_rel(列0)/close_rel(列3)/vwap(列4) ±0.1；影线三列构造处已裁剪
    np.clip(input_seqs[:, :, 0], -0.1, 0.1, out=input_seqs[:, :, 0])
    np.clip(input_seqs[:, :, 3], -0.1, 0.1, out=input_seqs[:, :, 3])
    np.clip(input_seqs[:, :, 4], -0.1, 0.1, out=input_seqs[:, :, 4])

    abs_idx = vs[:, None] + offsets[None, :]

    # 成交量(col 5)：相对前 ma_window 日均值的变化率（允许向右侧借数据补足窗口）
    full_col = stock_data[:, 5].astype(np.float64)
    cs = np.empty(T + 1, dtype=np.float64)
    cs[0] = 0
    np.cumsum(full_col, out=cs[1:])

    left = np.maximum(abs_idx - ma_window, 0)
    deficit = ma_window - (abs_idx - left)

    # 历史区间 [left, abs_idx) 的和
    hist_sum = cs[abs_idx] - cs[left]
    # 借未来区间 [abs_idx+1, abs_idx+1+deficit) 的和，跳过当前日
    # deficit==0 时区间为空，future_sum 自动为 0，退化为纯历史均值
    future_end = np.minimum(abs_idx + 1 + deficit, T)
    future_sum = cs[future_end] - cs[abs_idx + 1]

    # 始终除以 ma_window（凑满N天的语义，与标量版一致）
    ma_vals = (hist_sum + future_sum) / ma_window

    safe_ma = np.where(ma_vals > 0, ma_vals, 1.0)
    input_seqs[:, :, 5] = ((raw_w[:, :, 5] - ma_vals) / safe_ma).astype(np.float32)

    invalid_ma = ~np.isfinite(ma_vals) | (ma_vals <= 0)
    row_bad = np.any(invalid_ma, axis=1)
    input_seqs[row_bad] = np.nan

    # m5/m10/m20、MACD 四列、布林带两列：数据库中已预计算，列位与原始列一一对应（第 6-14 列直传）
    input_seqs[:, :, 6:15] = raw_w[:, :, 6:15]

    nan_rows = np.any(~np.isfinite(input_seqs), axis=(1, 2))
    good = ~nan_rows
    if not np.any(good):
        return None, None, None, None, None, None, None

    input_seqs = input_seqs[good]
    vs = vs[good]
    Nv = len(vs)

    # ========== 未来数据处理 ==========
    # 不需要标签和收益、且不要求完整未来窗口时，跳过未来数据验证
    # （如归一化器训练数据收集）。注意：require_full_future=True 时即使
    # 不要标签/收益也必须走未来验证——K线池采样（embedding 预训练）依赖
    # 它剔除末尾无完整未来数据的窗口，跳过会改变池构成
    if not compute_labels and not compute_returns and not require_full_future:
        keys = [(stock_idx, int(s)) for s in vs] if compute_keys else []
        return input_seqs, np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32), keys, np.empty(0, dtype=np.int32), [], np.empty(0, dtype=bool)

    future_offsets = np.arange(future_days, dtype=np.intp)
    future_idx = (vs[:, None] + C) + future_offsets[None, :]
    future_idx_clipped = np.clip(future_idx, 0, T - 1)
    future_data = stock_data[future_idx_clipped]

    # 计算每行实际可用的未来天数
    available_days = np.clip(T - (vs + C), 0, future_days).astype(np.int32)

    if require_full_future:
        # 要求全部 future_days 天存在且非零
        future_valid = ((vs[:, None] + C) + future_offsets[None, :]) < T
        future_valid &= future_data[:, :, 0] != 0
        future_valid &= future_data[:, :, 3] != 0
        fv_rows = np.all(future_valid, axis=1)
    else:
        # 允许部分未来数据：要求至少1天存在且非零
        future_valid = np.ones((Nv, future_days), dtype=bool)
        for d in range(future_days):
            day_exists = (vs + C + d) < T
            day_ok = day_exists & (future_data[:, d, 0] != 0) & (future_data[:, d, 3] != 0)
            future_valid[:, d] = day_ok
        fv_rows = np.any(future_valid, axis=1) & (available_days >= 1)

    if not np.all(fv_rows):
        input_seqs = input_seqs[fv_rows]
        vs = vs[fv_rows]
        future_data = future_data[fv_rows]
        available_days = available_days[fv_rows]
        Nv = len(vs)

    if Nv == 0:
        return None, None, None, None, None, None, None

    f_closes = future_data[:, :, 3]
    context_last_close = stock_data[vs + C - 1, 3]
    safe_ctx_close = np.where(context_last_close != 0, context_last_close, 1.0)

    # 过滤：T+1开盘价接近涨停价时标记为不可交易（评估阶段排除）
    t1_open = future_data[:, 0, 0]
    open_gap = (t1_open - context_last_close) / safe_ctx_close
    tradeable_mask = open_gap < limit_threshold

    # 计算每日涨跌幅，不可用的天填 0
    day1_valid = available_days >= 1
    safe_f_open0 = np.where(future_data[:, 0, 0] != 0, future_data[:, 0, 0], 1.0)

    day1_change = np.where(
        day1_valid,
        np.where(label_day1_use_open,
                 (f_closes[:, 0] - future_data[:, 0, 0]) / safe_f_open0,
                 (f_closes[:, 0] - context_last_close) / safe_ctx_close),
        0.0)

    day2_valid = available_days >= 2
    safe_f_closes0 = np.where(f_closes[:, 0] != 0, f_closes[:, 0], 1.0)
    day2_change = np.where(
        day2_valid,
        (f_closes[:, 1] - f_closes[:, 0]) / safe_f_closes0,
        0.0)

    day3_valid = available_days >= 3
    safe_f_closes1 = np.where(f_closes[:, 1] != 0, f_closes[:, 1], 1.0)
    day3_change = np.where(
        day3_valid,
        (f_closes[:, 2] - f_closes[:, 1]) / safe_f_closes1,
        0.0)

    # 标签计算（可选）——优先向量化快路径（config.generate_label.batch，
    # 与标量版逐位等价），仅自定义标签函数（无 .batch 属性）回退逐样本循环
    targets = np.empty(0, dtype=np.float32)
    if compute_labels:
        label_batch = getattr(label_fn, 'batch', None)
        if label_batch is not None:
            targets = label_batch(day1_change, day2_change, day3_change).astype(np.float32)
        else:
            targets = np.zeros(Nv, dtype=np.float32)
            for i in range(Nv):
                targets[i] = float(label_fn(
                    day1_change=day1_change[i],
                    day2_change=day2_change[i],
                    day3_change=day3_change[i]
                ))

    # 收益计算（可选）——同上走 calculate_returns.batch 快路径；
    # t2/t3 传全量数组，None 语义由 available_days 掩码在 batch 内部承担
    returns_arr = np.empty(0, dtype=np.float32)
    daily_returns_list = []
    if compute_returns:
        returns_batch = getattr(returns_fn, 'batch', None)
        if returns_batch is not None:
            cum, daily_mat, daily_lens = returns_batch(
                t1_open=future_data[:, 0, 0], t1_close=f_closes[:, 0],
                t2_open=future_data[:, 1, 0], t2_close=f_closes[:, 1],
                t3_close=f_closes[:, 2],
                day1_change=day1_change, day2_change=day2_change,
                available_days=available_days)
            returns_arr = cum.astype(np.float32)
            if return_daily_returns:
                daily_returns_list = [daily_mat[i, :daily_lens[i]].tolist()
                                      for i in range(Nv)]
        else:
            returns_arr = np.zeros(Nv, dtype=np.float32)
            daily_returns_list = [None] * Nv
            for i in range(Nv):
                t1_open = future_data[i, 0, 0]
                t1_close = f_closes[i, 0]
                t2_open = future_data[i, 1, 0] if available_days[i] >= 2 else None
                t2_close = f_closes[i, 1] if available_days[i] >= 2 else None
                t3_close = f_closes[i, 2] if available_days[i] >= 3 else None
                cum_ret, dr = returns_fn(
                    t1_open=t1_open, t1_close=t1_close,
                    t2_open=t2_open, t2_close=t2_close,
                    t3_close=t3_close,
                    day1_change=day1_change[i],
                    day2_change=day2_change[i] if available_days[i] >= 2 else None,
                    day3_change=day3_change[i] if available_days[i] >= 3 else None,
                )
                returns_arr[i] = cum_ret
                daily_returns_list[i] = dr

    keys = [(stock_idx, int(s)) for s in vs] if compute_keys else []

    return input_seqs, targets, returns_arr, keys, available_days, daily_returns_list, tradeable_mask

def _load_window_trading_days(db_path, start, end):
    """返回 [start, end] 内 stock_daily 实际出现的交易日（升序，去重）。"""
    import sqlite3
    con = sqlite3.connect(
        f'file:{db_path.replace(chr(92), "/")}?mode=ro', uri=True)
    try:
        rows = con.execute(
            'SELECT DISTINCT date FROM stock_daily WHERE date BETWEEN ? AND ? '
            'ORDER BY date', (int(start), int(end))).fetchall()
    finally:
        con.close()
    return [int(r[0]) for r in rows]


def market_index_coverage_problems(breadth_dates, db_path=None):
    """市场宽度日期集合对训练/验证窗口的覆盖缺口（按真实交易日判定）。

    极端行情过滤只作用于训练池，因此只校验训练与验证窗口，不校验测试窗口。
    窗口边界取 `stock_daily` 里该区间**实际出现**的交易日，休市日不参与比较，
    避免把 `20230101` 这类休市日当成缺口；告警只列真正缺失的交易日数量与首末日。

    Args:
        breadth_dates: market_index.json 里已有的日期（yyyymmdd）
        db_path: 行情库路径，默认 DataConfig.DB_PATH

    Returns:
        list[str]: 每个缺交易日的窗口一条说明；无缺口返回空列表。
    """
    db_path = db_path or DataConfig.DB_PATH
    breadth = {int(d) for d in breadth_dates}
    problems = []
    for name, start, end in (
            ('训练', DataConfig.TRAIN_START_DATE, DataConfig.TRAIN_END_DATE),
            ('验证', DataConfig.VAL_START_DATE, DataConfig.VAL_END_DATE)):
        if not start or not end:
            continue
        trading_days = _load_window_trading_days(db_path, start, end)
        missing = [d for d in trading_days if d not in breadth]
        if missing:
            problems.append(
                f'{name}窗口缺少 {len(missing)} 个交易日的宽度数据'
                f'（首个 {missing[0]}，末个 {missing[-1]}）')
    return problems


def load_excluded_market_dates():
    """
    从 market_index.json 加载极端行情日期集合

    判定为双向：上涨家数/下跌家数 ≥ EXTREME_UP_DOWN_RATIO（普涨）
    或 下跌家数/上涨家数 ≥ EXTREME_UP_DOWN_RATIO（普跌）。
    未来窗口落在这些日期的样本标签由市场 beta 驱动，不属于主力运作信号，应剔除。
    判定函数与生成端 market_index.extreme_market_side 共用，避免两端口径分叉。

    加载时校验 JSON 日期是否覆盖训练/验证窗口的真实交易日；不覆盖只打印 [!] 告警，
    训练继续（用文件里已有的日期做过滤）。测试窗口不校验：极端过滤只作用于训练池。

    Returns:
        set[int] 或 None: 极端日期集合（yyyymmdd）；未启用或文件不存在时返回 None，
        文件存在但为空时返回空集合
    """
    if not DataConfig.EXCLUDE_EXTREME_MARKET:
        return None

    path = DataConfig.MARKET_BREADTH_PATH
    if not os.path.exists(path):
        print(f"  ⚠ 市场宽度数据不存在({path})，跳过极端行情过滤")
        print(f"    请先运行: python src/market_index.py")
        return None

    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if not data:
        print(f"  [!] 市场宽度数据为空({path})，极端行情过滤未生效，训练继续")
        return set()

    dates = sorted(int(d['yyyymmdd']) for d in data)
    first_day, last_day = dates[0], dates[-1]
    print(f"  市场宽度数据: {first_day} ~ {last_day}，共 {len(dates)} 个交易日")

    # 覆盖区间：按窗口内真实交易日判断，休市边界不告警；测试窗口不校验。
    # 不中止训练：缺的日期就是过滤不到，告警让这件事可见即可。
    problems = market_index_coverage_problems(dates)
    if problems:
        print(f"  [!] 市场宽度数据覆盖不足({path}): {'；'.join(problems)}")
        print("      极端行情过滤只按文件内已有日期生效，训练继续")

    threshold = DataConfig.EXTREME_UP_DOWN_RATIO
    excluded = set()
    for d in data:
        if extreme_market_side(d['up_count'], d['down_count'], threshold):
            excluded.add(d['yyyymmdd'])

    print(f"  极端行情过滤: {len(excluded)} 个交易日(双向涨跌比≥{threshold:g}，普涨+普跌)")
    if excluded:
        sorted_dates = sorted(excluded)
        print(f"    首个: {sorted_dates[0]}, 末个: {sorted_dates[-1]}")

    return excluded

def fit_feature_normalizer(output_path=None):
    """
    在训练集上拟合特征归一化器并保存到文件

    Args:
        output_path: 归一化器输出文件路径（默认使用 DataConfig.NORMALIZER_PATH）

    Returns:
        normalizer: 拟合后的 FeatureNormalizer 实例
    """
    if output_path is None:
        output_path = DataConfig.NORMALIZER_PATH
    if os.path.exists(output_path):
        print(f"归一化器文件已存在: {output_path}")
        response = input("是否重新训练？(y/n): ")
        if response.lower() != 'y':
            sys.exit(0)

    print("\n[步骤1] 加载训练集数据...")

    train_stock_info, val_stock_info, test_stock_info = load_and_preprocess_data()
    print(f"训练集股票数: {len(train_stock_info)}")

    print("\n[步骤2] 创建特征归一化器...")
    print(f"  输出分布: {DataConfig.NORMALIZER_OUTPUT_DISTRIBUTION}")
    print(f"  分位数数量: {DataConfig.NORMALIZER_N_QUANTILES}")
    window_bytes = DataConfig.CONTEXT_LENGTH * ModelConfig.INPUT_DIM * 4
    mem_cap = int(DataConfig.NORMALIZER_FIT_MEMORY_GB * (1024 ** 3) / (window_bytes * 1.5))
    print(f"  窗口预算: {DataConfig.NORMALIZER_FIT_WINDOWS:,} 个，"
          f"内存上限 {DataConfig.NORMALIZER_FIT_MEMORY_GB:.1f}GB "
          f"(≈{mem_cap:,} 个窗口)，实际取 {min(DataConfig.NORMALIZER_FIT_WINDOWS, mem_cap):,}")

    normalizer = FeatureNormalizer(
        output_distribution=DataConfig.NORMALIZER_OUTPUT_DISTRIBUTION,
        n_quantiles=DataConfig.NORMALIZER_N_QUANTILES,
        random_state=DataConfig.RANDOM_SEED,
        subsample=DataConfig.NORMALIZER_SUBSAMPLE,
    )

    print("\n[步骤3] 在训练集上拟合归一化器...")
    normalizer.fit(train_stock_info)

    print("\n[步骤4] 保存归一化器...")
    normalizer.save(output_path)

    return normalizer

def precompute_training_pool(train_stock_info, feature_normalizer=None, max_pool_size=None,
                             collect_keys=False):
    """
    预计算所有合法训练样本，一次性完成验证+粗归一化+标签+收益率+细归一化

    使用向量化批处理替代逐样本 Python 循环，每只股票的所有窗口一次性处理。

    Args:
        collect_keys: True 时额外返回池样本的 (stock_idx, start_idx) 列表（百万级，按需开启）。

    Returns:
        正常模式 (max_pool_size=None):
            all_inputs: [N, context_length, 18] float32 归一化后的输入
            all_targets: [N] float32 标签 (0/1)
            all_returns: [N] float32 累计收益率
            pos_indices: [M] int 正样本在 all_inputs 中的索引
            neg_indices: [K] int 负样本在 all_inputs 中的索引
            sample_key_to_pool_idx: dict  (stock_idx, start_idx) -> pool_index 映射
            pool_keys: list[(stock_idx, start_idx)]，仅 collect_keys=True 时返回
        采样模式 (max_pool_size is not None):
            all_inputs: [M, 18] float32 归一化后的 K 线（展平采样，无时间维度）
            all_targets / all_returns / pos_indices / neg_indices: None
            sample_key_to_pool_idx: {} (空 dict，展平后不再对应)
            pool_keys: [] （采样模式无池索引）

    过滤：受 DataConfig.FILTER_LIMIT_UP_OPEN 控制，开启时排除 T+1 开盘涨停的
    不可交易样本（评估阶段在 create_fixed_evaluation_dataset 中始终过滤，不受此开关控制）。
    """
    import time
    t0 = time.time()

    all_inputs = []
    all_targets = []
    all_returns = []
    sample_key_to_pool_idx = {}
    all_pool_keys = [] if collect_keys else None
    total_samples = 0
    price_stats = {'windows': 0, 'price_filter_windows': 0,
                   'price_filter_positives': 0}

    context_length = DataConfig.CONTEXT_LENGTH
    future_days = DataConfig.FUTURE_DAYS
    required_length = DataConfig.REQUIRED_LENGTH
    ma_window = DataConfig.MA_WINDOW
    limit_threshold = DataConfig.LIMIT_THRESHOLD
    filter_last_day = DataConfig.FILTER_CONTEXT_LAST_DAY_LIMIT_UP
    label_day1_use_open = DataConfig.LABEL_DAY1_USE_OPEN
    filter_limit_up_open = DataConfig.FILTER_LIMIT_UP_OPEN

    # 加载极端行情日期，过滤 beta 驱动的噪声标签
    excluded_market_dates = load_excluded_market_dates()

    # 采样模式（embedding 预训练/probe 的 K线池）只消费K线本身：
    # targets/returns 展平采样后即被丢弃，逐样本标签/收益计算纯属浪费，
    # 直接跳过（未来窗口完整性验证与 tradeable_mask 仍执行，池构成不变）
    sampling_mode = max_pool_size is not None
    # (stock_idx, start_idx)->pool_index 映射仅时间顺序采样策略消费；
    # random 策略下百万级 tuple+dict 构建占数秒与数百MB内存，纯浪费
    need_keys = (not sampling_mode) and (
        DataConfig.SAMPLING_STRATEGY == 'temporal' or collect_keys)
    need_key_map = (not sampling_mode) and DataConfig.SAMPLING_STRATEGY == 'temporal'  # 只服务 temporal 采样器

    for stock_idx, stock_info in enumerate(train_stock_info):
        result = _vectorized_process_stock(
            stock_info, stock_idx,
            context_length, future_days, required_length,
            ma_window, limit_threshold, filter_last_day,
            label_day1_use_open,
            generate_label, calculate_returns,
            excluded_market_dates=excluded_market_dates,
            compute_labels=not sampling_mode,
            compute_returns=not sampling_mode,
            compute_keys=need_keys,
            return_daily_returns=False,
            filter_stats=price_stats,
        )
        inputs, targets, returns_arr, keys, _, _, tradeable_mask = result

        if inputs is None:
            continue

        # 过滤（可选）：排除T+1开盘涨停的不可交易样本
        # 仅训练阶段受 FILTER_LIMIT_UP_OPEN 控制；评估阶段始终过滤（在 create_fixed_evaluation_dataset 中）
        # （采样模式下 targets/returns 为空数组，长度不匹配时跳过对应过滤）
        if filter_limit_up_open and tradeable_mask is not None and not np.all(tradeable_mask):
            inputs = inputs[tradeable_mask]
            if len(targets) == len(tradeable_mask):
                targets = targets[tradeable_mask]
                returns_arr = returns_arr[tradeable_mask]
            keys = [k for k, m in zip(keys, tradeable_mask) if m]

        base_idx = total_samples
        total_samples += len(inputs)

        if collect_keys:
            all_pool_keys.extend(keys)

        # 采样模式：逐股票归一化（采样后展平为2D，无法用3D的transform_batch归一化）
        if max_pool_size is not None and feature_normalizer is not None:
            inputs = feature_normalizer.transform_batch(inputs)
        all_inputs.append(inputs)
        all_targets.append(targets)
        all_returns.append(returns_arr)
        if need_key_map:
            for i, key in enumerate(keys):
                sample_key_to_pool_idx[key] = base_idx + i

    total_candidates = price_stats['windows']
    dropped = price_stats['price_filter_windows']
    pct = (dropped / total_candidates * 100) if total_candidates else 0.0
    label_part = ("（采样模式未计标签）" if sampling_mode
                  else f"，其中正样本 {price_stats['price_filter_positives']} 个")
    print(f"  高价/无效收盘价过滤(预测日不复权收盘价非有限或>"
          f"{DataConfig.MAX_UNADJ_CLOSE_PRICE:g}): "
          f"丢弃 {dropped}/{total_candidates} 个候选窗口（{pct:.1f}%）{label_part}")

    if len(all_inputs) == 0:
        raise ValueError("预计算结果为空：没有有效的训练样本")

    if max_pool_size is not None:
        # 采样模式：逐股票展平采样，避免拼接完整数组导致双倍内存峰值
        # list 中分散数组(~10GB) + 连续数组(~10GB) = 峰值~20GB 会 OOM；
        # 逐股票采样后释放原数组，只拼接采样部分(~6GB)，峰值~10GB
        total_klines = sum(arr.shape[0] * arr.shape[1] for arr in all_inputs)
        if total_klines > max_pool_size:
            sampled_chunks = []
            remaining = max_pool_size
            for i in range(len(all_inputs)):
                arr = all_inputs[i]  # [N_i, 45, 18] 已归一化
                n = arr.shape[0] * arr.shape[1]  # N_i * 45
                k = int(n * max_pool_size / total_klines)  # floor: 保证 sum(k_i) <= max_pool_size，避免 round 累加超限导致尾部股票 k=0 被跳过
                k = min(k, remaining, n)
                flat = arr.reshape(-1, arr.shape[-1])  # [N_i*45, 18]
                if k < n:
                    idx = np.random.choice(n, k, replace=False)
                    sampled_chunks.append(flat[idx])
                else:
                    sampled_chunks.append(flat.copy())
                all_inputs[i] = None  # 释放原数组
                remaining -= k
            all_inputs = np.concatenate(sampled_chunks, axis=0)  # [max_pool_size, 18]
            print(f"  K线级预采样: {total_klines:,} → {len(all_inputs):,} 条")
        else:
            all_inputs = np.concatenate(all_inputs, axis=0)
            all_inputs = all_inputs.reshape(-1, all_inputs.shape[-1])
        # 展平采样后 targets/returns 不再对应，置 None
        all_targets = None
        all_returns = None
        pos_indices = None
        neg_indices = None
        sample_key_to_pool_idx = {}
    else:
        # 正常模式：拼接3D → 归一化 → 返回
        all_inputs = np.concatenate(all_inputs, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)
        all_returns = np.concatenate(all_returns, axis=0)

        if feature_normalizer is not None:
            # 原地归一化：并发线程按分块各自写自己的切片，峰值内存只需一份结果数组
            feature_normalizer.transform_batch(all_inputs, out=all_inputs)

        pos_indices = np.where(all_targets >= 0.5)[0]
        neg_indices = np.where(all_targets < 0.5)[0]

    elapsed = time.time() - t0
    mem_mb = all_inputs.nbytes / 1024 / 1024
    if max_pool_size is not None:
        print(f"  预计算完成: {len(all_inputs):,} 条K线 (采样模式)，"
              f"耗时 {elapsed:.1f}s，占用 {mem_mb:.0f}MB")
    else:
        print(f"  预计算完成: {len(all_inputs)} 个有效样本 "
              f"(正样本 {len(pos_indices)}, 负样本 {len(neg_indices)})，"
              f"耗时 {elapsed:.1f}s，占用 {mem_mb:.0f}MB")

    if collect_keys:
        return (all_inputs, all_targets, all_returns, pos_indices, neg_indices,
                sample_key_to_pool_idx, all_pool_keys)
    return all_inputs, all_targets, all_returns, pos_indices, neg_indices, sample_key_to_pool_idx

def sample_temporal_from_pool(sampler, train_stock_info,
                              all_inputs, all_targets, all_returns,
                              sample_key_to_pool_idx,
                              batch_size, batches_per_epoch):
    """
    时间顺序采样（预计算池化版）：用 TemporalSampler 的有状态指针推进生成索引，
    通过 sample_key_to_pool_idx 映射从预计算池中取数据。

    正负池动态攒取逻辑与旧 sample_with_pools 完全一致：
    - 按时间顺序逐个获取样本，分入正/负池
    - 正样本达到 quota 且负样本足够时，立即出 batch
    - 正样本按顺序取用，负样本从池中随机抽取后清空负池
    - 采样头到达末尾后循环回起点（由 TemporalSampler 内部处理）

    Args:
        sampler: TemporalSampler 实例（跨 epoch 保持指针状态）
        train_stock_info: 股票信息列表（用于 get_loop_stats）
        all_inputs/all_targets/all_returns: precompute_training_pool 返回的完整样本
        sample_key_to_pool_idx: dict  (stock_idx, start_idx) -> pool_index 映射
        batch_size: 批次大小
        batches_per_epoch: 每 epoch 批次数

    Returns:
        epoch_inputs: [batches_per_epoch * batch_size, context_length, 8]
        epoch_targets: [batches_per_epoch * batch_size]
        epoch_returns: [batches_per_epoch * batch_size]
    """
    positive_ratio = DataConfig.POSITIVE_RATIO
    pos_quota = max(1, int(batch_size * positive_ratio))
    neg_quota = batch_size - pos_quota

    pos_pool_indices = []
    pos_pool_targets = []
    neg_pool_indices = []
    neg_pool_targets = []

    all_batch_indices = []
    all_batch_targets = []
    batches_generated = 0

    initial_rounds = 50
    total_rounds_generated = 0

    while batches_generated < batches_per_epoch:
        sample_keys = sampler.sample_batch_rounds(initial_rounds)

        if len(sample_keys) == 0:
            print(f"\n    ⚠ 警告：采样头已到达所有股票终点且无法循环，停止采样")
            break

        total_rounds_generated += initial_rounds

        for stock_idx, start_idx in sample_keys:
            if batches_generated >= batches_per_epoch:
                break

            pool_idx = sample_key_to_pool_idx.get((stock_idx, start_idx))
            if pool_idx is None:
                continue

            target = all_targets[pool_idx]

            if target >= 0.5:
                pos_pool_indices.append(pool_idx)
                pos_pool_targets.append(target)
            else:
                neg_pool_indices.append(pool_idx)
                neg_pool_targets.append(target)

            if len(pos_pool_indices) >= pos_quota and len(neg_pool_indices) >= neg_quota:
                batch_pos = pos_pool_indices[:pos_quota]
                neg_sel = random.sample(range(len(neg_pool_indices)), neg_quota)
                batch_neg = [neg_pool_indices[i] for i in neg_sel]

                batch_indices = batch_pos + batch_neg
                batch_targets = pos_pool_targets[:pos_quota] + [neg_pool_targets[i] for i in neg_sel]

                combined = list(zip(batch_indices, batch_targets))
                random.shuffle(combined)
                bi, bt = zip(*combined)

                all_batch_indices.extend(bi)
                all_batch_targets.extend(bt)
                batches_generated += 1

                pos_pool_indices = pos_pool_indices[pos_quota:]
                pos_pool_targets = pos_pool_targets[pos_quota:]
                neg_pool_indices = []
                neg_pool_targets = []

        if batches_generated < batches_per_epoch:
            remaining = batches_per_epoch - batches_generated
            if batches_generated > 0:
                estimated = max(20, int(remaining / batches_generated * total_rounds_generated * 1.2))
                initial_rounds = min(estimated, 100)
            else:
                initial_rounds = 100

    if batches_generated < batches_per_epoch:
        print(f"    ⚠ 警告：样本不足，仅生成 {batches_generated} 个Batch (目标: {batches_per_epoch})")
        if batches_generated == 0:
            raise ValueError("样本严重不足：无法生成任何Batch")

    looped_count, total_loops = sampler.get_loop_stats()
    print(f"  [循环统计] 已循环股票: {looped_count}/{len(train_stock_info)}, 总循环次数: {total_loops}")

    batch_idx = np.array(all_batch_indices)
    return all_inputs[batch_idx], np.asarray(all_batch_targets), all_returns[batch_idx]

def sample_from_pool(all_inputs, all_targets, all_returns,
                     pos_indices, neg_indices,
                     batch_size, batches_per_epoch, rng,
                     return_indices=False):
    """
    从预计算样本池中按 25% 正样本比例采样一个 epoch 的数据

    等价于旧 sample_with_pools 的无放回随机采样：先打乱正/负样本索引，
    再按 quota 顺序取用，保证每个 epoch 内同一样本最多出现一次。

    Args:
        all_inputs/all_targets/all_returns: precompute_training_pool 返回的完整样本
        pos_indices/neg_indices: 正/负样本索引
        batch_size: 批次大小
        batches_per_epoch: 每 epoch 批次数
        rng: random.Random 实例
        return_indices: True 时额外返回实际取到的池索引

    Returns:
        epoch_inputs: [batches_per_epoch * batch_size, context_length, 8]
        epoch_targets: [batches_per_epoch * batch_size]
        epoch_returns: [batches_per_epoch * batch_size]
        epoch_pool_indices: [batches_per_epoch * batch_size]，仅 return_indices=True
    """
    pos_quota = max(1, int(batch_size * DataConfig.POSITIVE_RATIO))
    neg_quota = batch_size - pos_quota
    total_pos_needed = pos_quota * batches_per_epoch
    total_neg_needed = neg_quota * batches_per_epoch

    pos_list = list(pos_indices)
    neg_list = list(neg_indices)

    # 不足时循环补充（等价于旧流程中采样器循环回起点）
    if len(pos_list) < total_pos_needed:
        reps = (total_pos_needed + len(pos_list) - 1) // len(pos_list)
        pos_list = pos_list * reps
    if len(neg_list) < total_neg_needed:
        reps = (total_neg_needed + len(neg_list) - 1) // len(neg_list)
        neg_list = neg_list * reps

    rng.shuffle(pos_list)
    rng.shuffle(neg_list)

    total_samples = batches_per_epoch * batch_size
    epoch_inputs = np.empty((total_samples, *all_inputs.shape[1:]), dtype=all_inputs.dtype)
    epoch_targets = np.empty(total_samples, dtype=all_targets.dtype)
    epoch_returns = np.empty(total_samples, dtype=all_returns.dtype)
    epoch_pool_indices = np.empty(total_samples, dtype=np.int64) if return_indices else None

    for i in range(batches_per_epoch):
        offset = i * batch_size
        p_start = i * pos_quota
        n_start = i * neg_quota
        p_idx = np.array(pos_list[p_start:p_start + pos_quota])
        n_idx = np.array(neg_list[n_start:n_start + neg_quota])
        batch_idx = np.concatenate([p_idx, n_idx])
        rng.shuffle(batch_idx)

        epoch_inputs[offset:offset + batch_size] = all_inputs[batch_idx]
        epoch_targets[offset:offset + batch_size] = all_targets[batch_idx]
        epoch_returns[offset:offset + batch_size] = all_returns[batch_idx]
        if return_indices:
            epoch_pool_indices[offset:offset + batch_size] = batch_idx

    if return_indices:
        return epoch_inputs, epoch_targets, epoch_returns, epoch_pool_indices
    return epoch_inputs, epoch_targets, epoch_returns

def main():
    """数据处理模块 兼 拟合特征归一化器训练脚本"""
    fit_feature_normalizer()
    print(f"✓ 特征归一化器训练完成！已保存到: {DataConfig.NORMALIZER_PATH}")

if __name__ == "__main__":
    main()
