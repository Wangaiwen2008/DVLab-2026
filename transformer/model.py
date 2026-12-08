# -*- coding: utf-8 -*-
"""
补充任务 C：手写一个简化版 Transformer（字符级语言模型）

要求是"不直接调用高层 transformer 模块"，所以这里：
- 多头自注意力是自己用 torch.matmul + softmax 拼的，没用 nn.MultiheadAttention
- 位置编码是自己按公式算的，没用 nn.Embedding 学出来
- 残差、LayerNorm、FFN 全部手写

对照论文：Vaswani et al., "Attention Is All You Need", 2017, arXiv:1706.03762

和原论文的差别（这些是有意的，写在文档里）：
1. 原论文是 Encoder-Decoder 做翻译；这里只保留 Decoder（做语言模型），并去掉了 cross-attention。
2. 原论文用 Post-LN（先残差再归一化）；这里用 Pre-LN，因为小模型 + 小 batch 时 Pre-LN 更不容易炸梯度。
3. 没有做大规模预训练，只在一个几千字的语料上验证结构能不能跑通。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadSelfAttention(nn.Module):
    """
    多头自注意力。核心公式（论文式 1）：

        Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V

    多头的做法：把 d_model 平均切成 h 份，每份单独算一次注意力，
    最后把 h 个头的结果拼回 d_model 维，再过一个线性层融合。
    """

    def __init__(self, d_model, n_heads, dropout=0.0, causal=True):
        super().__init__()
        assert d_model % n_heads == 0, "d_model 必须能被 n_heads 整除"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.causal = causal   # 语言模型要掩码；做分类/编码时不要掩码，让每个位置都能看全句

        # 一个 Linear 同时算 Q、K、V，再切分，比写三个 Linear 快
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.last_attn = None   # 存下来方便画注意力图

    def forward(self, x):
        B, T, C = x.shape                     # batch, 序列长度, 特征维度

        q, k, v = self.qkv(x).split(self.d_model, dim=2)
        # 拆头：(B, T, C) -> (B, T, h, d_head) -> (B, h, T, d_head)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        # 缩放点积：除以 sqrt(d_head) 是为了让点积的方差不随维度增长，
        # 否则 softmax 会饱和成一个 one-hot，梯度几乎为 0
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)   # (B, h, T, T)

        # 因果掩码：第 t 个位置只能看到 0..t，不能看到未来。
        # 这里用上三角矩阵填 -inf，softmax 之后这些位置就是 0。
        if self.causal:
            mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            att = att.masked_fill(mask, float("-inf"))

        att = F.softmax(att, dim=-1)
        self.last_attn = att.detach()
        att = self.dropout(att)

        out = att @ v                          # (B, h, T, d_head)
        out = out.transpose(1, 2).contiguous().view(B, T, C)   # 拼回多头
        return self.proj(out)


class FeedForward(nn.Module):
    """逐位置的前馈网络：两层线性 + 中间升维 4 倍，论文里的 position-wise FFN。"""

    def __init__(self, d_model, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),                        # 原论文用 ReLU，现在普遍换 GELU
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """
    一个 Transformer 层 = 注意力 + FFN，两处都带残差。
    Pre-LN 的顺序是：x = x + Attn(LN(x))，再 x = x + FFN(LN(x))。
    """

    def __init__(self, d_model, n_heads, dropout=0.0, causal=True):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout, causal=causal)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class SinusoidalPositionalEncoding(nn.Module):
    """
    正弦位置编码（论文式 3、4）：

        PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    为什么需要它：注意力本身对顺序是无感的——把输入打乱，注意力算出来的结果只是跟着换位置，
    模型无法区分"我打你"和"你打我"。位置编码把"第几个字"这个信息加进词向量里，
    模型才有可能理解语序。
    """

    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, d_model)，不参与训练

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class TinyTransformer(nn.Module):
    """字符级自回归语言模型：输入前 t 个字符，预测第 t+1 个字符。"""

    def __init__(self, vocab_size, d_model=64, n_heads=4, n_layers=2,
                 max_len=128, dropout=0.0, use_pos=True):
        super().__init__()
        self.use_pos = use_pos
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len) if use_pos else None
        self.blocks = nn.ModuleList([Block(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx):
        x = self.tok_emb(idx)
        if self.pos_enc is not None:
            x = self.pos_enc(x)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.head(x)          # (B, T, vocab_size)，每个位置给出下一个字的打分

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


class TinyEncoderClassifier(nn.Module):
    """
    无掩码的小编码器 + 平均池化 + 线性分类头。

    专门用来做"判断一串数字是不是升序"这种**只靠顺序才能答对**的题：
    如果去掉位置编码，平均池化之后模型只看到"有哪些字"，永远不知道谁在前谁在后，
    结果就只能停在 50%（瞎猜）；加上位置编码才能接近 100%。
    这个对照比看 loss 更能说明位置编码为什么必要。
    """

    def __init__(self, vocab_size, d_model=64, n_heads=4, n_layers=2,
                 max_len=32, n_classes=2, use_pos=True):
        super().__init__()
        self.use_pos = use_pos
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len) if use_pos else None
        # causal=False：让每个位置都能看到整句，这才是"编码"而不是"续写"
        self.blocks = nn.ModuleList([Block(d_model, n_heads, 0.0, causal=False) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, idx):
        x = self.tok_emb(idx)
        if self.pos_enc is not None:
            x = self.pos_enc(x)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x).mean(dim=1)      # 对所有位置求平均，得到一个句子向量
        return self.head(x)


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, top_k=None):
    """自回归生成：每次把模型输出里最后一个位置的分布采样出来，接回输入，再算下一个字。"""
    model.eval()
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.pos_enc.pe.size(1):] if model.use_pos else idx
        logits = model(idx_cond)[:, -1, :] / max(temperature, 1e-6)
        if top_k is not None:
            kth = torch.topk(logits, top_k).values[:, -1].unsqueeze(-1)
            logits = logits.masked_fill(logits < kth, float("-inf"))
        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, nxt], dim=1)
    return idx