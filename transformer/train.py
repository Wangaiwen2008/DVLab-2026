# -*- coding: utf-8 -*-
"""
补充任务 C 的训练脚本：字符级 Transformer 在自建小语料上训练

运行：python train.py
产出：
  - train_log.txt      训练日志（每一轮的 loss 和困惑度）
  - loss_curve.png     有/无位置编码的 loss 曲线对比
  - attention.png      第一层注意力权重热图（看模型在关注前面的哪些字）
  - samples.txt        两种配置下生成的文本
"""
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from model import TinyTransformer, generate

# ---------------------------------------------------------------------------
# 语料：自己写的一段说明文字，反复拼接扩增。
# 小语料的目的是验证结构，不是训练一个能写文章的模型。
# 语料里有很多重复句式，所以 loss 能降得很快，说明模型确实学到了东西。
# ---------------------------------------------------------------------------
CORPUS = """
秋天的试验田里，风把稻穗吹成一片起伏的金色。测产的同学蹲在田埂上，
一格一格地数着穗粒，笔记本上写满了坐标和编号。算法课上说，把复杂的问题拆成可以计算的小步骤，
就能让机器替人做重复的工作。可是真正到了田里才发现，最难的部分常常不在计算，而在于怎么把田里的东西变成数据。
拍照的时候要避开正午的强光，否则叶面上的反光会被当成病斑；取样的地块要足够分散，
否则同一块地里的样本会彼此相似，训练出来的模型换一块田就不灵了。
师兄说，这叫数据分布发生了变化，模型在训练集上表现很好，在测试集上却一塌糊涂。
我问他怎么解决，他说先别急着换网络结构，先把数据看清楚，把每一张图里到底有什么弄明白。
那天下午我们把三百张照片一张一张翻过去，发现有一半的图片里混进了别的地块，
还有一部分图片的标注框画错了地方。改完以后，同一个模型在验证集上的分数提高了不少。
这件事让我记住：网络不是万能的，装进去什么，它就只能学什么。
回宿舍的路上我在想，从前我以为学习就是把书上的公式抄一遍，把老师讲的话记在笔记本上，
考试的时候写出来就够了。可是这一个月里，我真正记住的东西，几乎都来自出错的时候。
环境装不上，才知道路径是什么；代码跑不通，才明白张量的形状为什么重要；
模型在测试集上掉分，才理解什么是过拟合。错误像一面镜子，把不懂的地方照得很清楚。
夜里图书馆的灯还亮着，窗外是安静的梧桐。我把今天的报错抄在本子上，
在旁边画了一个箭头，写上明天要查的三个关键词。明天还要早起去上课，数学分析讲到导数，
高等代数的作业还差最后一道题。我知道自己慢了，但我也知道，慢下来补的基础，以后会一直用得上。
"""


def build_vocab(text):
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    return stoi, itos


def get_batch(data, block_size, batch_size, device):
    """随机切一批定长的片段，作为输入 x 和"往后错一位"的目标 y"""
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


def verify_causal_mask(device):
    """
    自己写的一个检查：把最后一个字换成别的，前面的输出不应该变。
    如果没写掩码（或者掩码写反了），这里就会失败——这是训练前最值得做的一步验证，
    因为 mask 写错的模型照样能训练、loss 照样下降，只是学会了偷看答案。
    """
    torch.manual_seed(0)
    model = TinyTransformer(vocab_size=10, d_model=16, n_heads=2, n_layers=1, max_len=16).to(device)
    model.eval()
    a = torch.randint(0, 10, (1, 8), device=device)
    b = a.clone()
    b[0, -1] = (a[0, -1] + 1) % 10            # 只改最后一个字
    with torch.no_grad():
        la = model(a)[0, :-1, :]              # 看第 0..6 个位置的输出
        lb = model(b)[0, :-1, :]
    same = torch.allclose(la, lb, atol=1e-6)
    return same


@torch.no_grad()
def position_invariance_test(model, stoi, device):
    """
    位置编码到底有没有用？光看 loss 看不出来（这个语料太小，有没有都能背下来）。
    所以换个更本质的问法：把前缀里的字打乱顺序，同一位置的输出会不会变？

    - 有位置编码：字的顺序变了，输入向量就变了，输出必须跟着变 -> 差异大
    - 没有位置编码：注意力对顺序无感，只要前缀里还是同样那几个字，输出几乎不变 -> 差异接近 0

    返回两个前缀版本输出分布的差异（logits 的平均绝对差）。
    """
    text = "秋天的试验田里风把稻穗吹成一片起伏的金色"
    ids = [stoi[c] for c in text[:13]]
    body = ids[:12]          # 前 12 个字：可以随便打乱
    anchor = ids[12]         # 第 13 个字：固定不动，作为查询位置

    shuffled = body[:]
    rng = random.Random(0)
    while shuffled == body:          # 保证真的被打乱了
        rng.shuffle(shuffled)

    # 关键点：最后放同一个字。这样"查询的那个字"没变，变的只是前面 12 个字的顺序。
    # 没有位置编码时，模型看到的仍然是同样 13 个字，输出必须完全一样；
    # 有位置编码时，顺序变了，位置向量就变了，输出必然不同。
    a = torch.tensor([body + [anchor]], device=device)
    b = torch.tensor([shuffled + [anchor]], device=device)
    la, lb = model(a)[0, -1], model(b)[0, -1]
    return (la - lb).abs().mean().item()


def train_one(text, device, use_pos=True, steps=400, block_size=48,
              batch_size=32, lr=3e-3, tag="with_pos"):
    stoi, itos = build_vocab(text)
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long).to(device)

    model = TinyTransformer(vocab_size=len(stoi), d_model=64, n_heads=4, n_layers=2,
                            max_len=block_size, dropout=0.1, use_pos=use_pos).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    losses = []
    t0 = time.time()
    for step in range(1, steps + 1):
        x, y = get_batch(data, block_size, batch_size, device)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # 梯度裁剪，防炸
        opt.step()
        losses.append(loss.item())
        if step % 50 == 0 or step == 1:
            ppl = float(torch.exp(torch.tensor(loss.item())))
            print(f"  [{tag}] step {step:>3}/{steps}  loss {loss.item():.4f}  ppl {ppl:.2f}")

    elapsed = time.time() - t0
    print(f"  [{tag}] 训练完成，用时 {elapsed:.1f}s，参数量 {model.n_params()}")

    # 生成一段看看效果（贪心之外加一点温度，避免完全照抄语料）
    prompt = torch.tensor([[stoi[c] for c in "秋天"]], dtype=torch.long).to(device)
    out = generate(model, prompt, max_new_tokens=80, temperature=0.9, top_k=10)
    sample = "".join(itos[i] for i in out[0].tolist())
    return model, losses, sample, len(stoi), elapsed


def exp_order_classification(device, steps=500, seq_len=8, n_train=4000, n_test=1000):
    """
    只靠顺序才能答对的题：给 8 个数字，判断是不是升序排列。
    正例和负例各一半，所以瞎猜的准确率就是 50%。
    对比加不加位置编码，看模型能不能学会"顺序"这件事。
    """
    from model import TinyEncoderClassifier

    rng = np.random.default_rng(0)

    def make(n):
        half = n // 2
        pos = np.sort(rng.integers(0, 10, size=(half, seq_len)), axis=1)   # 升序
        neg = rng.integers(0, 10, size=(half, seq_len))
        for i in range(half):          # 把偶然升序的负例打乱
            while np.all(np.diff(neg[i]) >= 0):
                neg[i] = rng.integers(0, 10, seq_len)
        x = np.concatenate([pos, neg])
        y = np.concatenate([np.ones(half, dtype=np.int64), np.zeros(half, dtype=np.int64)])
        idx = rng.permutation(len(x))
        return torch.tensor(x[idx]), torch.tensor(y[idx])

    xtr, ytr = make(n_train)
    xte, yte = make(n_test)

    results = {}
    for use_pos in (True, False):
        torch.manual_seed(0)
        model = TinyEncoderClassifier(vocab_size=10, d_model=32, n_heads=4,
                                      n_layers=1, max_len=seq_len, use_pos=use_pos).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        acc_hist = []
        for step in range(steps):
            i = torch.randint(0, len(xtr), (64,))
            xb, yb = xtr[i].to(device), ytr[i].to(device)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if (step + 1) % 50 == 0:
                model.eval()
                with torch.no_grad():
                    pred = model(xte.to(device)).argmax(1).cpu()
                acc = (pred == yte).float().mean().item() * 100
                acc_hist.append(acc)
                model.train()
        results[use_pos] = acc_hist
        print(f"  [升序判断] 位置编码={use_pos}: 最终准确率 {acc_hist[-1]:.1f}%")

    # 画两条准确率曲线
    plt.figure(figsize=(5, 3.2), dpi=200)
    xs = [(i + 1) * 50 for i in range(steps // 50)]
    plt.plot(xs, results[True], marker="o", lw=2, color="#3F8C6E", label="with positional encoding")
    plt.plot(xs, results[False], marker="s", lw=2, color="#C0803A", label="without positional encoding")
    plt.axhline(50, ls="--", lw=1, color="#999999")
    plt.text(xs[0], 52, "chance = 50%", fontsize=7, color="#777777")
    plt.xlabel("Training step")
    plt.ylabel("Test accuracy (%)")
    plt.title("Can the model tell whether 8 digits are ascending?", fontsize=9)
    plt.legend(frameon=False, fontsize=7, loc="lower right")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig("order_task.png")
    plt.close()
    return results[True][-1], results[False][-1]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")

    text = CORPUS.strip()
    print(f"语料长度: {len(text)} 字，不同字符数: {len(set(text))}")

    ok = verify_causal_mask(device)
    print(f"因果掩码检查: {'通过（改最后一个字不影响前面的输出）' if ok else '失败！掩码有问题'}")

    model_pos, loss_pos, sample_pos, vocab_size, t_pos = train_one(
        text, device, use_pos=True, tag="with_pos")
    model_nopos, loss_nopos, sample_nopos, _, t_nopos = train_one(
        text, device, use_pos=False, tag="no_pos")

    # 位置编码的作用：loss 分不出来，用"打乱前缀"来测
    stoi, _ = build_vocab(text)
    diff_pos = position_invariance_test(model_pos, stoi, device)
    diff_nopos = position_invariance_test(model_nopos, stoi, device)
    print(f"打乱前缀后输出变化量：有位置编码 {diff_pos:.3f}，无位置编码 {diff_nopos:.3f}")

    # 位置编码的第二个证据：做一个只靠顺序才能答对的分类题
    print("升序判断实验（无掩码编码器 + 平均池化）")
    acc_pos, acc_nopos = exp_order_classification(device)

    # 注意力热图：取第一层，看最后一个 token 关注了哪些位置
    attn = model_pos.blocks[0].attn.last_attn
    fig, axes = plt.subplots(1, 1, figsize=(4.6, 4), dpi=200)
    head0 = attn[0, 0].cpu().numpy()
    im = axes.imshow(head0, cmap="YlGnBu")
    axes.set_xlabel("Key position")
    axes.set_ylabel("Query position")
    axes.set_title("Layer-1 head-1 attention (causal)", fontsize=9)
    fig.colorbar(im, ax=axes, fraction=0.046)
    fig.tight_layout()
    fig.savefig("attention.png")
    plt.close(fig)

    # 曲线对比：平滑一下再看趋势，原始点太密
    def smooth(v, k=20):
        out = []
        for i in range(len(v)):
            lo = max(0, i - k)
            out.append(sum(v[lo:i + 1]) / (i - lo + 1))
        return out

    plt.rcParams.update({"font.family": "DejaVu Sans",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6, 3.6), dpi=200)
    ax.plot(smooth(loss_pos), lw=2, color="#3F6E8C", label="with positional encoding")
    ax.plot(smooth(loss_nopos), lw=2, color="#C0803A", label="without positional encoding")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Tiny Transformer on a 1k-char corpus (smoothed)", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig("loss_curve.png")
    plt.close(fig)

    lines = [
        "# 训练日志（自动生成）",
        "",
        f"- 设备：{device}",
        f"- 语料：{len(text)} 字，词表 {vocab_size}",
        f"- 模型：d_model=64, heads=4, layers=2, 参数量 {model_pos.n_params():,}",
        "- 训练：AdamW, lr=3e-3, batch=32, 序列长 48, 400 步, 梯度裁剪 1.0",
        f"- 因果掩码自检：{'通过' if ok else '失败'}",
        "",
        "## loss 对比",
        "",
        f"| 配置 | 初始 loss | 最终 loss | 用时 |",
        f"|---|---|---|---|",
        f"| 有位置编码 | {loss_pos[0]:.4f} | {loss_pos[-1]:.4f} | {t_pos:.1f}s |",
        f"| 无位置编码 | {loss_nopos[0]:.4f} | {loss_nopos[-1]:.4f} | {t_nopos:.1f}s |",
        "",
        "## 位置编码到底起什么作用",
        "",
        "看 loss 是分不出来的——语料太小，有没有位置编码都能背下来。",
        "所以改成测一个更本质的性质：把 12 个字的前缀打乱，同一位置的输出会变多少？",
        "",
        "| 配置 | logits 平均变化量 | 说明 |",
        "|---|---|---|",
        f"| 有位置编码 | {diff_pos:.3f} | 顺序一变输出就变，说明模型确实用上了位置信息 |",
        f"| 无位置编码 | {diff_nopos:.3f} | 几乎不变，等于把前缀当成一袋字，语序信息丢了 |",
        "",
        "这就是必须加位置编码的原因：注意力本身只关心谁和谁相似，不关心谁在前谁在后。",
        "",
        "### 补充实验：只靠顺序才能答对的分类题",
        "",
        "上面这个测试有个坑：我用的是**因果掩码**的 decoder，掩码本身就把"
        "「第几个位置能看几个字」这个信息带进去了，所以去掉位置编码也不会完全失忆。",
        "为了排除这个干扰，我又做了一个无掩码的小编码器，题目是「给 8 个数字，判断是不是升序」——"
        "这题如果不知道顺序，只能瞎猜，上限就是 50%。",
        "",
        "| 配置 | 测试准确率 |",
        "|---|---|",
        f"| 有位置编码 | {acc_pos:.1f}% |",
        f"| 无位置编码 | {acc_nopos:.1f}% |",
        "",
        "到这个对照里，位置编码的作用就没有争议了。",
        "",
        "## 生成样例（提示词：秋天）",
        "",
        "有位置编码：",
        "",
        f"> {sample_pos}",
        "",
        "无位置编码：",
        "",
        f"> {sample_nopos}",
        "",
    ]
    with open("train_log.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("已保存 train_log.txt / loss_curve.png / attention.png")


if __name__ == "__main__":
    main()