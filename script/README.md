# 快照轨迹查看器

把一次 `--record-snapshots` 训练 run 的逐轮分数，画成「每个样本一条跨轮轨迹」，并可按样本查看
它的日线窗口。轮数由 run 的 logits 目录决定（正常 60 轮，早停时更少），x 轴与卡片标签按实际
轮数铺满，不要求正好 60 轮。纯本地工具：一个 Python 服务 + 一个单页前端，不联网、不引第三方前端库。

```
script/
├── snapshot_trajectory_app.py   本地服务（采样 / 百分位 / K 线 API）
├── trajectory_app.html          单页前端（canvas 绘制）
└── pct_build.py                 为 run 构建逐轮当日百分位
```

## 前置：run 必须有快照 + 百分位

1. 快照由训练自己落盘：

   ```bash
   python src/train.py --label snap60 --record-snapshots --no-early-stopping
   ```

   产物在 `out/snap60/snapshots/`：`index.npz`（样本身份）、`train_logits/`、`val_logits/`、
   `sampled_indices/`、`epoch_XXX.pth`、`epochs.csv`、`meta.json`。

2. 百分位要另外构建（查看器纵轴用它）：

   ```bash
   python script/pct_build.py --run out/snap60
   python script/pct_build.py --run out/snap60 --which val --force   # 只重建验证集
   ```

   产物是 `out/snap60/pct/train_pct.npy` 与 `out/snap60/pct/val_pct.npy`，float32，
   形状 `(轮数, 样本数)`，第 k 行对应 ep{k+1}（logits 目录的轮次必须连续，缺轮直接报错）。
   训练池两百万行时整套大约 5–10 分钟；已存在时默认跳过，`--force` 重建。构建先写临时文件、
   完成后原子改名，中途中断不会留下半成品。重建前先停掉查看器：Windows 下服务持有 pct 文件的
   memmap 句柄，构建开始时会先检查目标文件能否被替换，被占用就直接报错，不会白算一遍。

## 启动

```bash
cd <equinet 仓库>
conda activate equinet
python script/snapshot_trajectory_app.py --port 8771
```

浏览器打开 `http://127.0.0.1:8771/`。启动日志会列出扫到的每个 run 以及它的百分位是否就绪；
没有百分位的 run 仍会出现在下拉框里，选中时会提示先跑 `pct_build.py`。

可选项：`--runs-dir`（默认仓库 `out/`）、`--db`（默认 `../equinet-data-manager/data/equinet.db`）。

启动时会用 logits 目录的轮次核对 pct 的行数与样本数，对不上直接报错并提示重建；轮次不连续
（缺中间某轮）也会报错，不会把行序错位当成正常数据。

## 页面

- **run**：`out/` 下所有含 `snapshots/index.npz` 的目录，按名字排序；启动默认取第一个百分位齐全的。
- **抽样池**：全部 / 仅正样本 / 仅负样本 / 末轮头部 top1% / top0.1% / `hard_pos` / `false_pos` /
  `lost_pos` / `never_pos`。头部与分类都按**当前 run 自己的百分位**现算。
- **数据池**：训练池 / 验证集。
- **样本列表**：每次随机抽 100 个。点行选中、Shift 连选、`全选/取消全选` 切换；右键任意行看 K 线。
- **叠加视图**：选中样本叠在同一坐标系；≤24 条时实线+悬停读数，更多时自动淡化。
- **单样本卡片**：100 张，始终全画，未选中的变暗。
- **下边栏 K 线**：右键打开，`Alt+K` 展开/收起，`Esc` 收起。
- **换一批**：重新随机抽 100。

地址参数可预置状态：`?run=snap60_s43&split=val&pool=head99`。

## 口径

- **纵轴是当日横截面百分位（0–1）**，不是 logit、不是概率：同一天内把同一池子的原始 logits 排序取分位，
  跨轮可比；logit 与概率的绝对值会随训练漂移（各轮分布不同），不能跨轮比。
- 参考线 0.90 / 0.99 是当日 top10% / top1%，与「强信号区」口径一致。
- **分类**：`easy_pos / hard_pos / lost_pos / never_pos`（正样本）与
  `easy_neg / hard_neg / false_pos / late_neg`（负样本），判定标准是 ep5 与末轮两轮是否都 ≥0.90
  加上真标签，每池各自现算；轮数不足 5 轮时分类没有定义，接口会明确报错。
- **K 线**：45 根日线 = 模型输入窗口，最后一根是预测日；前后各取 60 根。窗口按**日期**锚定而不是
  用 `start_idx`（行情库做过历史回补，同一 run 的 `start_idx` 与库里行号不再一致）。
  价格只用复权列，复权价或成交量为空时直接报错，不混用原始价；紧邻窗口右侧的窄带是标签读取的 T+1~T+3。
- 虚线对照只对**样本身份逐字节一致且轮数相同**的另一个 run 开放（同一份训练池、同一批样本行），
  否则该关掉，避免把不同样本或不同轮数的轨迹错位叠加。

## API

| 路径 | 说明 |
|---|---|
| `GET /api/runs` | run 列表、默认 run、各池轮数、百分位就绪情况 |
| `GET /api/batch?run=&split=&pool=&n=&salt=` | 随机抽 n 个样本，返回该池的逐轮百分位、轮次与身份 |
| `GET /api/kline?run=&split=&i=` | 第 i 行的日线：前 60 + 窗口 45 + 后 60（序列两端会少一些） |
| `GET /api/health` | 存活与规模 |
