"""
EquiNet 模型定义文件

包含所有模型架构相关的类：
- PositionalEncoding: 位置编码
- RMSNorm: Zero-Centered RMSNorm（Qwen3.5 风格，全栈归一化）
- MultiHeadAttention: 多头注意力机制（手写 MHA，参考 MiniMind）
- TransformerLayer: Transformer层
- AttentionPooling: 多注意力聚合（可学习query token + cross-attention）
- StockTransformer: 逐日编码 + Transformer 序列分类模型
- create_model(): 工厂函数，创建模型
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import ModelConfig, DataConfig, RegularizationConfig


class PositionalEncoding(nn.Module):
    """
    可学习位置编码（Learned Positional Embedding）
    类似 BERT / GPT 的做法：每个位置对应一个可训练的向量
    让模型自己学习最优的位置表示，而非使用固定的正弦公式
    """
    def __init__(self, d_model, seq_len=DataConfig.CONTEXT_LENGTH):
        super(PositionalEncoding, self).__init__()
        self.pe = nn.Embedding(seq_len, d_model)
        # gain 由目标 std 反推：xavier_uniform_ 输出 std = gain·√(2/(seq_len+d_model))。
        # 令其等于 RegularizationConfig.TARGET_STD，使位置编码与 embedding 的
        # 初始尺度一致（VISReg 也以同一 std 为尺度目标）。
        target_std = RegularizationConfig.TARGET_STD
        gain = target_std / math.sqrt(2.0 / (seq_len + d_model))
        nn.init.xavier_uniform_(self.pe.weight, gain=gain)

    def forward(self, x):
        seq_len = x.size(1)
        positions = torch.arange(seq_len, device=x.device)
        return x + self.pe(positions).unsqueeze(0)


class RMSNorm(nn.Module):
    """
    Zero-Centered RMSNorm (Qwen3.5 / Qwen3-Next 风格)

    与标准 RMSNorm (LLaMA) 的差异:
      - weight 初始化为 zeros (非 ones)
      - scale = (1.0 + weight) * norm(x)  (非 weight * norm(x))

    优势: weight 围绕 0 波动, 配合 weight decay 可防止 norm 权重无界增长
    (Qwen3 论文指出标准 RMSNorm 的 weight 会变得异常大)
    参考: Qwen3NextRMSNorm, modeling_qwen3_next.py

    用于 per-head Q/K Norm 和 TransformerLayer 的全栈归一化
    """
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float())
        output = output * (1.0 + self.weight.float())
        return output.type_as(x)


class MultiHeadAttention(nn.Module):
    """
    手写多头自注意力 (MHA 模式, 适配 EquiNet 短序列双向场景)

    参考 MiniMind (model_minimind.py) 的手写 Attention 风格:
    - 显式 q_proj / k_proj / v_proj / o_proj 四套线性层 (替代 nn.MultiheadAttention 黑盒)
    - LLaMA2 风格 per-head Q/K RMSNorm (投影后 K 之前归一化, 稳定训练 + bf16 友好)
    - 纯 torch.matmul + softmax (短序列下比 SDPA/Flash 更快, 无 kernel launch overhead)
    - 两处 dropout: attn_dropout (权重上) + resid_dropout (输出投影后)
    - 不含残差 / LayerNorm, 由上层 TransformerLayer 统一管理

    砍掉的 MiniMind 特性 (与 EquiNet 场景不匹配):
    - GQA: Q/K/V 头数都 = nhead, 无 repeat_kv
    - RoPE: 位置编码在外部由 PositionalEncoding 一次性加入
    - Causal mask: 双向注意力 (时序分类任务)
    - KV Cache: 训练任务, 不需要增量推理
    - SDPA/Flash dispatch: 短序列场景下纯 matmul 更优
    """
    def __init__(self, d_model, nhead):
        super(MultiHeadAttention, self).__init__()
        assert d_model % nhead == 0
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead

        # MHA 模式: Q/K/V 头数一致, 投影输出维度 = d_model
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # LLaMA2 风格 per-head Q/K Norm (沿 head_dim 维归一化)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

        self.attn_dropout = nn.Dropout(ModelConfig.ATTENTION_DROPOUT)
        self.resid_dropout = nn.Dropout(ModelConfig.ATTENTION_DROPOUT)
        # 预计算 1/sqrt(head_dim) 避免每步除法
        self.scaling = self.head_dim ** -0.5

    def forward(self, x, attn_mask=None, return_attn=False):
        B, S, _ = x.shape

        # 1. 投影 + 拆多头: (B, S, d_model) -> (B, S, nhead, head_dim)
        xq = self.q_proj(x).view(B, S, self.nhead, self.head_dim)
        xk = self.k_proj(x).view(B, S, self.nhead, self.head_dim)
        xv = self.v_proj(x).view(B, S, self.nhead, self.head_dim)

        # 2. LLaMA2 风格 Q/K Norm (per-head RMSNorm, 投影后 K 之前)
        xq = self.q_norm(xq)
        xk = self.k_norm(xk)

        # 3. 转置到多头在前: (B, nhead, S, head_dim)
        xq = xq.transpose(1, 2)
        xk = xk.transpose(1, 2)
        xv = xv.transpose(1, 2)

        # 4. 缩放点积: (B, nhead, S, S)
        scores = torch.matmul(xq, xk.transpose(-2, -1)) * self.scaling

        # 5. 可选掩码 (EquiNet 当前双向, 无 mask; 保留 additive 约定, -inf 表示不参与)
        if attn_mask is not None:
            mask = attn_mask.to(dtype=x.dtype, device=x.device)
            scores = scores + mask

        # 6. softmax (fp32 计算保证 bf16 数值稳定) + dropout
        attn_weights = F.softmax(scores.float(), dim=-1).type_as(xq)
        attn_weights = self.attn_dropout(attn_weights)

        # 7. 加权求和
        output = torch.matmul(attn_weights, xv)  # (B, nhead, S, head_dim)

        # 8. 合并多头 + 输出投影 + residual dropout
        output = output.transpose(1, 2).reshape(B, S, self.d_model)
        output = self.resid_dropout(self.o_proj(output))

        if return_attn:
            return output, attn_weights
        return output


class TransformerLayer(nn.Module):
    """
    标准 Transformer 层（Post-Norm架构，SwiGLU前馈网络）
    SwiGLU: w2(SiLU(w1(x)) * w3(x))，门控机制提供选择性信息流动
    参考: Shazeer, "GLU Variants Improve Transformer" (2020)
    """
    def __init__(self, d_model, nhead):
        super(TransformerLayer, self).__init__()

        # 注意力子层
        self.attn = MultiHeadAttention(d_model, nhead)
        self.attn_norm = RMSNorm(d_model)

        # SwiGLU前馈网络: w2(SiLU(w1(x)) * w3(x))
        # bias=False: Shazeer (2020) 原始设计，LLaMA/PaLM/DeepSeek/Qwen 均不使用 bias
        # GLU 逐元素乘法中 bias 会产生交叉项，导致信号偏移被平方级放大
        ffn_hidden_dim = int(d_model * ModelConfig.FFN_EXPAND_RATIO)
        self.ffn_w1 = nn.Linear(d_model, ffn_hidden_dim, bias=False)
        self.ffn_w3 = nn.Linear(d_model, ffn_hidden_dim, bias=False)
        self.ffn_w2 = nn.Linear(ffn_hidden_dim, d_model, bias=False)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn_dropout = nn.Dropout(ModelConfig.DROPOUT_RATE)

    def forward(self, x, return_attn=False):
        if return_attn:
            attn_out, attn_w = self.attn(x, attn_mask=None, return_attn=True)
            x = self.attn_norm(x + attn_out)
        else:
            x = self.attn_norm(x + self.attn(x))

        x = self.ffn_norm(x + self.ffn_dropout(self.ffn_w2(F.silu(self.ffn_w1(x)) * self.ffn_w3(x))))

        if return_attn:
            return x, attn_w
        return x


class AttentionPooling(nn.Module):
    """
    多头注意力聚合（Multi-Head Attention Pooling）

    使用一个可学习的 query token 通过多头 cross-attention 聚合序列信息。
    相比单向量点积聚合，每个注意力头可以学到不同的时间聚合模式，
    表达能力更强，且与 Transformer 架构风格一致。

    参考: Set Transformer (Lee et al., 2019), Perceiver (Jaegle et al., 2021)
    """
    def __init__(self, d_model, nhead):
        super(AttentionPooling, self).__init__()

        self.query = nn.Parameter(torch.randn(1, 1, d_model))
        # 匹配cross-attn初始输出std≈0.15，使残差连接在训练初期有意义
        with torch.no_grad():
            self.query.data.normal_(std=0.15)

        self.norm_q = RMSNorm(d_model)

        self.cross_attn = nn.MultiheadAttention(d_model, nhead, bias=False, batch_first=True)
        self.dropout = nn.Dropout(ModelConfig.DROPOUT_RATE)

    def forward(self, x, return_attn=False):
        batch_size = x.size(0)

        query = self.query.expand(batch_size, -1, -1)

        attn_output, attn_weights = self.cross_attn(
            query, x, x,
            need_weights=return_attn,
            average_attn_weights=False
        )

        pooled = self.norm_q((query + self.dropout(attn_output)).squeeze(1))

        if return_attn:
            return pooled, attn_weights
        return pooled


class StockTransformer(nn.Module):
    """
    Transformer 模型（Post-Norm 架构 + FFN-Embedding）

    核心设计：
    - FFN-Embedding: MLP(input_dim→d_model→hidden→GELU→d_model)
      纯 MLP 结构，3层网络无需残差连接即可充分学习非线性特征交互。
    - Transformer 层：标准 Attention + FFN 结构，专注于跨时间模式识别
    - Embedding 与主干端到端联合训练，不冻结、不依赖预训练权重
    """
    def __init__(self, input_dim, d_model, nhead, num_layers, output_dim, seq_len,
                 embed_expand_ratio=2):
        super(StockTransformer, self).__init__()

        # FFN-Embedding：MLP（非线性特征交互）
        # Linear(input_dim→d_model): 维度扩展
        # MLP(d_model→hidden→GELU→d_model): 学习非线性交互（K线形态翻转等）
        hidden_dim = d_model * embed_expand_ratio
        self.embed_proj = nn.Linear(input_dim, d_model, bias=False)
        self.embed_mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim, bias=False),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model, bias=False)
        )

        # 使用标准位置编码
        self.pos_encoding = PositionalEncoding(d_model, seq_len)

        self.layers = nn.ModuleList([
            TransformerLayer(d_model, nhead)
            for i in range(num_layers)
        ])

        self.attention_pooling = AttentionPooling(d_model, nhead)

        self.head_norm = RMSNorm(d_model)

        self.output_projection = nn.Linear(d_model, output_dim, bias=True)
        self.dropout = nn.Dropout(ModelConfig.DROPOUT_RATE)

    def encode(self, x):
        """
        逐日 K 线编码：只做 FFN-Embedding，不进入 Transformer。

        Args:
            x: [N, input_dim] 单日特征
        Returns:
            z: [N, d_model] 逐日表示
        """
        return self.embed_mlp(self.embed_proj(x))

    def forward(self, x, return_attn=False):
        x = self.encode(x)

        x = self.pos_encoding(x)
        x = self.dropout(x)

        attn_weights = [] if return_attn else None
        for layer in self.layers:
            if return_attn:
                x, w = layer(x, return_attn=True)
                attn_weights.append(w)
            else:
                x = layer(x)

        if return_attn:
            aggregated, pool_w = self.attention_pooling(x, return_attn=True)
            attn_weights.append(pool_w)
        else:
            aggregated = self.attention_pooling(x)

        aggregated = self.head_norm(aggregated)
        output = self.output_projection(aggregated)

        if return_attn:
            return output, attn_weights
        return output

# ==================== 工厂函数 ====================

def calibrate_embedding_scale(model) -> None:
    """
    构建时校准 FFN-Embedding 的初始输出尺度到 RegularizationConfig.TARGET_STD。

    机制：embed_proj 与 embed_mlp 三层 Linear 都是 PyTorch 默认 kaiming_uniform_(a=√5)
    初始化，每层把信号 std 缩为 1/√3 ≈ 0.577 倍，中间小信号区间的 GELU 近似
    z·Φ(0) ≈ 0.5z 再砍一半，复合输出 std ≈ 0.577³×0.5 ≈ 0.1 —— 只有 TARGET_STD
    的一半。若不校准，VISReg 尺度项要用前 ~20 轮把尺度从 0.1 指数爬回 0.2
    （τ≈9 轮），选模窗口内表示正则只在做尺度追赶，形状项作用于一份被低估
    尺度的表征；且位置编码（已按 TARGET_STD 校准）初始比内容信号响一倍。

    做法：固定种子取一批标准正态输入实测复合输出 std，对 embed_mlp 最后一层
    Linear 等比缩放（该层无 bias、GELU 在其之前，缩放严格作用于输出）——
    与位置编码的初始化校准同机制，使「初始尺度 = TARGET_STD」契约在构建时成立。
    """
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(65536, model.embed_proj.in_features, generator=gen)
    with torch.no_grad():
        std = model.encode(x).std(dim=0, unbiased=False).mean()
        factor = (RegularizationConfig.TARGET_STD / std).item()
        model.embed_mlp[-1].weight.mul_(factor)


def create_model(input_dim=None, d_model=ModelConfig.D_MODEL,
                 nhead=ModelConfig.NHEAD, num_layers=ModelConfig.NUM_LAYERS,
                 output_dim=ModelConfig.OUTPUT_DIM, seq_len=DataConfig.CONTEXT_LENGTH,
                 model_arch=None):
    """
    Args:
        参数均为可选，不提供时用 ModelConfig 里的默认值。
        **input_dim 要在这里取默认值、不能写成函数默认参数**：函数默认参数在模块导入
        那一刻就求值，训练入口在解析 --features 之后才改 ModelConfig.INPUT_DIM 时，
        写死的默认值会让模型按旧维度建、数据按新维度喂（mat1 23040x5 × 19x128）。
        model_arch: 可选的元数据字典（来自 .pth 内的 'model_arch' 键），
                    若提供则优先使用其中的参数覆盖默认值，
                    用于 run.py 自动重建与训练时架构一致的模型

    Returns:
        model: StockTransformer 模型实例
    """
    if input_dim is None:
        input_dim = ModelConfig.INPUT_DIM
    if model_arch is not None:
        input_dim  = model_arch.get('input_dim',  input_dim)
        d_model    = model_arch.get('d_model',    d_model)
        nhead      = model_arch.get('nhead',      nhead)
        num_layers = model_arch.get('num_layers', num_layers)
        output_dim = model_arch.get('output_dim', output_dim)
        seq_len    = model_arch.get('context_length', seq_len)

    model = StockTransformer(
        input_dim=input_dim,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        output_dim=output_dim,
        seq_len=seq_len,
    )

    # 输出层初始化：小 gain 防止 sigmoid 饱和，bias 设为先验 logit
    nn.init.xavier_uniform_(model.output_projection.weight, gain=ModelConfig.OUTPUT_LAYER_GAIN)
    # sigmoid(logit(prior)) = prior, 先验≈0.25 → bias = log(0.25/0.75) ≈ -1.1
    prior = 0.25
    model.output_projection.bias.data.fill_(math.log(prior / (1.0 - prior)))

    # FFN-Embedding 输出尺度校准：使初始逐维 std = TARGET_STD，与位置编码一致
    calibrate_embedding_scale(model)

    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\n{'='*50}")
    print(f"模型架构 (StockTransformer)")
    print(f"{'='*50}")
    print(f"输入维度: {input_dim}")
    print(f"序列长度: {seq_len}")
    print(f"Embedding维度: {d_model}")
    print(f"注意力头数: {nhead}")
    print(f"Transformer层数: {num_layers}")
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    print(f"{'='*50}\n")

    return model
