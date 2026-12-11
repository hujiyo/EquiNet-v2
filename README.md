<div align="center">

> 本仓库已归档 https://github.com/hujiyo/EquiNet

# EquiNet

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-2.14.1-EE4C2C?logo=pytorch&logoColor=white) ![CUDA](https://img.shields.io/badge/CUDA-12.6-76B900?logo=nvidia&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white) ![Data Source](https://img.shields.io/badge/Data%20Source-Baostock%20%2F%20AKShare-F9A03C) ![License](https://img.shields.io/badge/License-Apache_2.0-blue?logo=apache&logoColor=white)

</div>

## 项目简介

基于历史数据进行统计建模，对未来趋势进行对齐

## 核心方法与文献

项目实现中借鉴了以下论文技术：

| 技术 | 用途 | 出处 |
|------|------|------|
| VISReg | 训练中作用于逐日 Embedding 的几何正则(尺度/形状/中心化三解耦,`src/visreg.py`) | [Wu, Balestriero & Levine, 2026 (arXiv:2606.02572)](https://arxiv.org/abs/2606.02572);SIGReg 改进版,源自 [LeJEPA (Balestriero & LeCun, 2025)](https://github.com/galilai-group/lejepa) |

## 目录结构

```
EquiNet/                       # 本仓库：只做模型与训练
├── out/                       # 模型权重与评估产物
├── src/
│   ├── config.py              # 统一配置（含外部数据仓库路径）
│   ├── model.py               # 模型架构（Post-Norm Transformer）
│   ├── train.py               # 主训练脚本（单阶段端到端）
│   ├── run.py                 # 推理 / 选股 / 全区间回测脚本
│   └── ...                    # 其他模块
├── docs/                      # 技术文档
├── LICENSE                    # Apache-2.0许可证
└── README.md

equinet-data-manager/          # 独立仓库：行情库 + 维护工具（默认同级目录）
├── data/
│   ├── equinet.db             # SQLite 行情库
│   └── backup/                # 数据库备份
├── equinet_data_manager/      # 维护工具包（契约 / 更新 / 审计 / 自检）
└── pyproject.toml
```

## 数据架构说明

行情库是**独立的仓库 `equinet-data-manager`**，EquiNet 只读它、不维护它。
EquiNet 侧用一行路径定位数据，其余全部由它派生：

```python
DATA_MANAGER_ROOT = os.path.join(os.path.dirname(PROJECT_ROOT), 'equinet-data-manager')
DB_PATH = os.path.join(DATA_MANAGER_ROOT, 'data', 'equinet.db')
```

也就是说，**EquiNet 只要知道 equinet-data-manager 在哪**就能正常跑。数据仓库专职为
EquiNet 服务；将来别的项目要用同一份副本数据，也指向这个目录即可。

数据通过股票池（pool）机制管理：

- **全量池 (all)**：所有 A 股行情数据
- **训练池 (selected)**：经筛选后用于训练的股票子集
- **PIT 池 (pit)**：逐日判定入池资格，当前生效池

### 数据库表结构

- `stock_daily`：日行情数据（stock_code, date, OHLCV, exchange, vwap, m5, m10, m20, 后复权列）
- `stock_pool`：股票池管理（stock_code, pool_type, is_active）
- `stock_metadata`：股票元信息（stock_code, stock_name, market, is_st, market_cap）
- `index_daily`：大盘指数行情（index_code 带交易所前缀如 `sh.000001`，date, OHLC, preclose, volume, amount, pct_chg）
- `index_meta`：指数代码与名称对应（index_code, index_name）

> 指数表主键带交易所前缀，与个股表的裸 6 位代码分开：`sh.000001`（上证指数）与 `000001`（平安银行）不会撞车。

> 数据维护与数据使用完全隔离：写入只发生在 `equinet-data-manager`，`src/` 通过 SQLite 只读查询获取训练数据。

### 数据窗口

| 划分 | 日期窗口 | 口径 |
|---|---|---|
| 训练 | 2016-01-01 ~ 2022-12-31 | 标签窗口为预测日 t 的 T+1 ~ T+3 |
| 验证 | 2023-01-01 ~ 2025-12-31 | 按日期窗口评估，首个预测日 = 2023-01-03，末个预测日 = 2025-12-25（723 个预测日） |
| 测试 | 2026-01-01 ~ 2026-07-31 | 按日期窗口评估，首个预测日 = 2026-01-05，末个预测日 = 2026-07-27（135 个预测日） |

上下文为预测日 t 及之前共 45 个交易日；标签只读 t+1 ~ t+3。涨停过滤还会读到 t+4（`REQUIRED_LENGTH` 含 1 个 buffer 日），评估窗口的上界按「这整段读取都不越过截止日」计算，因此验证/测试各自末 4 个交易日不产生预测样本。日期常量定义在 `src/config.py:DataConfig`。

## 数据管理

数据维护的一切操作（更新 / 筛选 / 质检 / 审计 / PIT 池 / 自检）都在 `equinet-data-manager` 仓库里：

```bash
cd ../equinet-data-manager
python -m equinet_data_manager          # 交互式菜单
python -m equinet_data_manager.selfcheck --fast   # 数据前提自检
```

本仓库不再包含数据维护代码；训练启动时会自动调用 `equinet_data_manager.selfcheck.prerequisites()`
校验「审计范围 = 训练池、派生状态未过期、契约列存在」。

### 开始使用

```bash
# 数据准备（仅在 equinet-data-manager 仓库里做）
cd ../equinet-data-manager
python -m equinet_data_manager   # 增量更新 → 离线审计 → PIT 池 → 自检
cd - >/dev/null

# 训练 & 推理（本仓库）
python src/market_index.py       # 可选：生成 out/market_index.json（极端行情过滤的数据源）
python src/train.py --label baseline
python src/run.py
```

### 训练结构

主训练为**单阶段端到端**：FFN-Embedding 与 Transformer 主干一起优化，不加载预训练权重、不冻结。每个训练 step 额外从训练池独立采样一批单日 K 线（默认 4096 条），只过 Embedding 计算 VISReg（尺度/形状/中心化），作为表征分布的几何正则加在任务 BCE 上。Embedding 使用独立参数组，学习率为主干的 `EMBED_LR_RATIO`（默认 0.2）倍。相关开关在 `config.py:RegularizationConfig`。

### 学习率调度

学习率按**优化步**（每个 batch 更新一次）推进，分两段：

| 阶段 | 学习率变化 | 步数 |
|---|---|---|
| 预热 | `LR_START` 线性升到 `LR_PEAK` | `LR_WARMUP_STEPS` |
| 退火 | `LR_PEAK` 按 `LR_DECAY_SHAPE`（`cosine` / `linear`）降到 `LR_FINAL` | `LR_DECAY_STEPS` |

两段步数之和必须等于总步数 `EPOCHS × BATCHES_PER_EPOCH`，配错时 `TrainingConfig.validate_lr_schedule()` 直接报错。`epoch` 只作为测评周期：每个周期结束做一次验证集评估与选模，不参与学习率调度。多项参数组（如 Embedding 组）按主干的固定倍率同步缩放。

## 极端行情过滤

市场普涨/普跌日的标签由 beta 驱动而非个股主力运作，混入训练会稀释信号。项目据此剔除噪声标签：

1. 先用 `market_index.py` 统计每个交易日的全市场涨跌家数，输出 `out/market_index.json`：
   ```bash
   python src/market_index.py                 # 默认数据库
   python src/market_index.py --start 20200101 --end 20261231
   python src/market_index.py --open          # 生成后浏览器打开市场指数看板
   ```
   宽度只统计 `stock_pool` 里 `pool_type='selected'` 的**今日成分**回溯全历史（幸存者口径：已退市/已移出池的股票不参与历史宽度统计）。生成时会打印来源池、覆盖区间（首末日与交易日数）以及双向极端行情日数量。
2. 训练时 `data.py` 读取该文件，将未来窗口（T+1 ~ T+3）落在极端行情日的样本整体剔除（既不作正样本也不作负样本）。

涨跌比判定是**双向**的：`up/down ≥ 阈值`（普涨）或 `down/up ≥ 阈值`（普跌）都算极端行情日，两者都会被剔除。此前只按 `up/down` 剔除普涨日；现按 `up/down` 与 `down/up` 双向剔除普跌日，全平盘日（`up=down=0`）不再视为极端日。这是**训练数据构成的行为变更**，当前宽度数据实测新增 9 个普跌剔除日。阈值与开关在 `config.py` 中配置：`EXCLUDE_EXTREME_MARKET`（总开关）、`EXTREME_UP_DOWN_RATIO`（默认 50.0）。

加载时按训练/验证窗口内 `stock_daily` 的**真实交易日**校验覆盖，休市日不算缺口；不覆盖时打印显式 `[!]` 并列出缺失交易日数量与首末日，训练继续（只按文件内已有日期过滤）。测试窗口不校验：极端过滤只作用于训练池。**未生成 `market_index.json` 时自动跳过过滤并打印提示，不影响训练**。

## 高价过滤

上下文最后一天（预测日）的**不复权**收盘价超过 `MAX_UNADJ_CLOSE_PRICE`（默认 40.0）或为非有限值（NaN/inf）的窗口整体丢弃。阈值在 `config.py:DataConfig` 定义，标量 `normalize_and_validate_context_window` 与向量化 `_vectorized_process_stock` 两条路径共用。

必须用不复权价判定：后复权价随时间膨胀（复权因子单调递增），按复权价判会系统性误杀近年样本。训练池与评估集在加载时打印被丢弃的候选窗口数、占比，以及其中按标签口径为正的样本数。

## 推理与全区间回测

```bash
python src/run.py                             # 默认：测试集区间评估 + 选股
python src/run.py --begin 20230101            # 全区间回测：从 2023-01-01 评估到最新
python src/run.py --begin 2023-03-01          # 容错：2023-03-01 / 2023/03/01 等写法均可
```

`--begin` 指定后评估区间变为 `[begin, 最新]`，忽略训练/验证/测试集划分——模型用 begin 之前的历史做上下文，首个预测日恰好落在 begin 当天（无数据泄漏）。区间过长时终端只显示首尾，完整逐日统计导出到所选模型所在的 run 目录 `out/<label>/daily_stats_<时间戳>.json`（与该模型的 `<模型名>_classification.png` 同住一个 run 目录）。

评估只加载所选模型所在 run 目录归档的 `normalizer.pkl`；该文件缺失时直接报错，不借用全局 `src/normalizer.pkl`（它是共享单文件，重新拟合会覆盖，会让旧 run 的输入分布静默改变）。`run.py`、`attn_analysis.py`、`signal_flow.py`、`visualize_attention.py` 都按模型所在目录取归一化器。

> **目录即模型**：每次训练创建独立 run 目录 `out/<label>/`（label 由 `--label` 必填指定，重名拒绝启动），该次训练的模型（`model_loss_*.pth` / `model_ic_*.pth`）、训练日志 CSV、配置快照 `config_snapshot.json`、归档的 `normalizer.pkl` 与 `other/market_index.json`，以及后续评估产物（每日统计 JSON、分类可视化 PNG、看板 HTML）都集中在这个目录里。同一 run 的两个候选模型会成对出现在选择列表中，评估产物按模型命名，互不覆盖。

> EquiNet专注模型训练体系，本身不提供实际可实际应用的回测、交易、成本控制等逻辑

### 每日统计可视化

```bash
python src/visualize_daily.py                 # 自动取 out/ 各 run 目录下最新的 daily_stats_*.json
python src/visualize_daily.py out/<label>/xxx.json --open     # 指定文件并浏览器打开
```

读取每日统计 JSON 生成 HTML 看板：逐批选股收益（每批持有到 T+3 的收益均值，含止损）、资金模拟净值曲线与回撤。逐批收益每批独立，不能相加或连乘成累计；累计收益只来自逐日买卖模拟的盯市净值（`portfolio`，从预测日次日的买入日起算）。`meta.portfolio_max_drawdown_pct` 是占峰值百分比的正数幅度；点为 `null` 表示该次评估未启用模拟。

## 模型文件名格式说明示例

```
model_loss_top1_p1_11pct_thr0_485_auc0_6182_ep29_1214_1930.pth
  │         │    │          │        │       │      └── 保存时间（月日_时分）
  │         │    │          │        │       └── 最佳轮次
  │         │    │          │        └── pooled AUC
  │         │    │          └── 阈值
  │         │    └── 收益率
  │         └── TOP_K
  └── 模型类型（model_loss / model_ic）
```

model_loss - 按验证集 loss 选出的最佳模型
model_ic - 按验证集逐日 IC 选出的最佳模型
top1 - `TOP_K`（默认 1，即预测分数前 1% 的样本；范围是整个测试集合并后的 1%，不是每天取 1 只）
p1_11pct - 该模型在测试集 Top1% 样本上的平均收益率 +1.11%；负值写成 `n`，如 `n0_57pct` = −0.57%
thr0_485 - 测试集按预测分数排序后第 Top1% 名样本的分数 0.485（预测值 ≥ 0.485 即落入 Top1%）
auc0_6182 - 测试集的 pooled AUC 0.6182（全测试集合并计算，不是逐日 AUC 的均值）
ep29 - 第 29 轮
1214_1930 - 12 月 14 日 19:30

> 文件名里的收益率 / 阈值 / AUC 是这次训练结束时在测试集上回测出的统计值，只作记录：`run.py` 推理不读文件名，阈值按当前评估窗口重新计算。

## 环境配置示例

环境拆成两份清单，二者是唯一事实来源：

- `environment.yaml`：conda 层（Python 3.14 + pip）
- `requirements.txt`：pip 层，锁定全部 Python 包版本与 CUDA 源

> 之所以拆开：torch 的 CUDA wheel 只存在于 PyTorch 官方源，而 `environment.yaml` 的 pip 段无法指定 index-url。若直接写进去，重建时 pip 会回退安装 **CPU 版 torch**。

## 快速开始

1. **克隆项目 & 创建虚拟环境**
   ```bash
   git clone https://github.com/hujiyo/EquiNet-v2.git
   conda env create -f environment.yaml
   conda activate equinet
   pip install -r requirements.txt
   ```

   装完**务必验证是 CUDA 版 torch**（`version.cuda` 为 `None` 即 CPU 版，必须重装）：
   ```bash
   python -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
   # 期望: 2.14.1+cu126 12.6 True
   ```

2. **数据获取**（详见上方「数据管理」）
3. **生成市场宽度数据**（供极端行情过滤；不生成也可训练，会自动跳过）
   ```bash
   python src/market_index.py
   ```
4. **训练 & 选股**
   ```bash
   python src/train.py --label baseline    # label 必填：一次训练一个名字
   python src/run.py
   ```

   研究用开关（默认关闭，关闭时训练行为不变）：

   ```bash
   python src/train.py --label snap60 --record-snapshots
   python src/train.py --label snap60 --record-snapshots --no-early-stopping   # 跑满 EPOCHS 轮
   ```

   `--record-snapshots` 等价于 `TrainingConfig.RECORD_SNAPSHOTS = True`，每轮把权重与该轮
   全样本 logits 落到 run 目录的 `snapshots/`：

   - `train_logits/`：训练池原始 logits（float16），行序与 `index.npz` 的训练池数组一致；
   - `val_logits/`：验证集原始 logits（float16），行序与 `index.npz` 的 `val_kept_index` 一致；
   - `sampled_indices/`：该轮进 batch 的池索引（时间顺序采样时不落盘）；
   - `epoch_XXX.pth`：该轮权重；`index.npz` / `epochs.csv` / `meta.json`：样本身份、逐轮指标、说明。

   代价是每轮多一次训练池全量前向，以及约 4.6MB 权重 + 4.6MB 训练池 logits（60 轮约 0.8GB）。

   快照的逐轮百分位轨迹与日线窗口查看器见 `script/README.md`（`python script/snapshot_trajectory_app.py`，
   默认 `127.0.0.1:8771`）。

   run 目录即 `out/<label>/`（重名拒绝启动——同名实验要么换标签，要么删旧目录）。
   有价值的 run 整体搬去自己的归档目录，无用的直接删。启动时间、种子、git 版本、
   各配置类取值、极端行情过滤是否启用，全部记录在 run 目录的
   `config_snapshot.json`；`normalizer.pkl` 与极端行情过滤的输入
   `other/market_index.json` 各归档一份副本——画论文对比图与复现实验
   只认 run 目录内的这些文件。

## 注意力可视化

```bash
python src/visualize_attention.py
```

![注意力可视化示例](docs/attention_visualizer_example.png)

## 项目修改LOG

- 2026.11.30:环境 Python 3.12→3.14（torch 2.14.1+cu126 与其余包版本不变）；`environment.yaml` 固定 python=3.14.10，`equinet-data-manager` 的 `requires-python` 同步为 >=3.14
- 2026.8.31:新增K线形态特征
- 2026.7.16:将Embedding的几何正则从SIGReg更新为VISReg
- 2026.6.24:新增极端行情过滤（剔除市场普涨普跌日的噪声标签）与市场宽度工具；评估集支持 `--begin` 全区间回测；新增每日统计导出与 HTML 看板
- 2026.6:重构 MultiHeadAttention 为手写实现（LLaMA2 风格 per-head Q/K RMSNorm）；全栈对齐 Qwen3.5 使用 Zero-Centered RMSNorm；data.py 样本生成收敛至向量化批处理；重构 FFN-Embedding 结构与 embedding 预训练脚本；重构数据维护工具
- 2026.6.3:修正SIGReg的使用实现
- 2026.5:新增信号流诊断和注意力机制诊断脚本;修复SwiGLU的非主流实现;修复embedding预训脚本的warmup学习率错位;重构训练参数初始化策略;新增交互式注意力可视化工具;新增MC dropout推理机制
- 2026.5.29:模型采用Post-Norm架构
- 2026.5.22:新增MACD和布林带衍生特征
- 2026.5.13:重构Embedding预训练流程，替换原约束为SIGReg几何正则
- 2026.5:数据存储从CSV文件迁移至SQLite数据库;新增Embedding层预训练机制;彻底移除克隆模型训练策略+多教师模型纠偏机制;重构数据分割与训练流程，加入验证集支持
- 2026.5.5:添加日内均价特征(vwap);修复volume数据源错误
- 2026.4:将transformer的FFN子层替换为SwiGLU子层;移除DFT微调训练脚本及相关文档引用;将量能和换手率归一化方式从固定范围改为基于N日均值的相对变化率;添加Top K%精度指标并更新相关输出;添加PairwiseWeightedBCE损失函数支持排序学习（可选）;添加均线偏离度特征(m5,m10,m20)
- 2026.4.20谷雨:EquiNet v2归档，v3 start ~，方向:架构优化
- 2026.4:新增正样本距离保护;添加AMP混合精度支持并优化模型评估;使用残差+FFN-embedding替换线性embedding;添加日TopK收益统计;放弃复杂的TaskAlignedLoss机制;简化输出层为单层线性分类头,在分类头前增加归一化层,让backbone承担特征学习
- 2026.4.6:新增股票数据筛选功能并重构数据管理架构
- 2026.3:修复数据集维护更新脚本中更新时的单位错误、复权方式错误等问题，优化收益率计算策略。新增特征两阶段归一化处理流程，简化模型embedding层，新增embedding层评估脚本。
- 2026.3.8:EquiNet许可证从MIT改为Apache-2.0
- 2026.2:优化实战评分机制的计算方法，新增推理脚本、数据集维护更新脚本，优化部分模块，增加一些数据的可视化。区分涨跌幅与收益率的关系，将收益率的计算方法与实战进行统一。重新使用可学习位置编码嵌入。
- 2026.2.13:从简单涨幅阈值预测改为短期强势信号检测机制判断，减少了"有趋势但被标0"的矛盾样本，明确了模型的预测目标。二分类强迫模型做买卖二选一，新标签机制为扩展模型规模打下稳定性基础。新增实战收益率评估指标，修正收益率计算逻辑错误。未来主测评机制由原实际涨跌评分制（原收益率分数）改为“实战样本均分”评分机制。
- 2026.2.10:强制过滤超过10%涨跌幅限制的样本,降低收益率与现实的差距，新增多种可选优化器和训练机制，完全解决了收益率被高涨幅限制股拉高的现象，修正后均值最高达到1.8%,均值为0.4%-1.2%。
- 2026.1.23:新增注意力聚合机制，自适应加权所有时间步特征，替代原来仅使用最后时间步的机制,收益率最高上限提升至2.8%，均值为1.0%-1.5%
- 2026.1.8:EquiNet v1归档，v2 start ~，v2的重点是将项目从实验性质全面转为对实战应用的评估性质。特征提取层改为FFN结构，修正收益率计算规则（将当日涨停股从收益率计算中剔除），优化采样机制：动态索引生成与循环采样支持。修正前收益率最高达到3%，修正后均值最高达到2%。
- 2025.12.14:增加Top-N收益率测评机制,之前的固定阈值计算收益率并不符合实际应用,收益率由-3%~-1.5%提升到-1%~-0.3%。恢复软标签机制，收益率首次达到0.1%-0.7%的正值。使用克隆模型训练策略+多教师模型纠偏机制，进一步将模型的上限拉高到1%~1.8%
- 2025.11:发现了数据泄露的问题，这意味着过去的评分全部失准。已修复测评集划分机制
- 2025.10.18:v1实验性质的数据集统一放到huggingface。修复索引越界错误，修复动态权重计算错误。改积分评分制为实际涨跌评分制。
- 2025.10.15:增加学习率预热和余弦退火调度机制，残差连接改为Post-Norm架构，调整了部分参数。进一步提升了模型训练时的稳定性。
- 2025.9.16:修正了原来错误的权重平衡方法,模型的预测能力各项指标普遍上涨5%-15%。取消专业头机制，优化训练时数据采样流程，改为每批次提前批量抽取数据，训练效率提升50%以上。
- 2025.8.1:重构采用二分类方案，专注于预测股票是否会上涨，输出0-1之间的概率值，更符合实际交易需求。使用固定的31个测试文件和评估样本，确保评估的一致性和可重复性。模型准确率达到58%，接近60%目标。在预测为上涨的股票集中，股票上涨2%的概率高达49%，远超随机平均水平（34%-42%）
- 2025.6.1:重新设计模型架构，增加模型维度(128)和层数(3)，优化注意力头分配(价格3头、成交量2头、波动率2头、模式1头)，使用时间感知注意力机制，提升模型表达能力。
- 2025.5.31:积分制成为默认机制，增加时间感知位置编码、Focal Loss损失函数、结合标准正弦余弦位置编码、指数衰减机制、种类差异化多头注意力机制、多尺度注意力，加入了残差连接和层归一化。
- 2025.5.12:增加mark积分制判别最优模型,但保留原判别机制
- 2025.5.1:项目start ~

## 贡献方式

> Fork 本仓库 --> 提 PR

## 联系方式

- 邮箱: "hj18914255909@outlook.com"
- WeChat: "wx17601516389"
