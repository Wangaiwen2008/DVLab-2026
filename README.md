# 深度视觉农业实验室 2026 秋招前期考核

**王艾文** ｜ 26 级 信息与计算科学 ｜ 学号 202600206

这个仓库放我考核期间的全部代码、文档和实验记录。

10 月交的那版是"能跑就行"，文档和代码还打架，面谈时被问住了。这次重做了一遍，顺便把想做的几个东西补上：手写的 Transformer、U-Net 的最小复现。**里面的数字都是这台机器跑出来的，多少就是多少**；没做完的地方我在每个文档里都写了，没藏在正文里。

- 显卡：RTX 5060 Laptop（8GB）
- 环境：Windows 11 + Miniconda（`agri_ai`）+ Python 3.10.22 + PyTorch 2.11.0+cu128

如果你想快速看结论，翻 [`考核要求对照表.md`](考核要求对照表.md)，一张表就是"做了什么、缺什么"。

---

## 一、目录结构

```
DVLab-2026/
├── 考核要求对照表.md            ★ 一条条对考核要求：做了什么、缺什么
├── 12月工位申请_填写文案.md      ★ 周五要交的那份内容（可直接粘贴）
├── 任务一_环境配置.md          环境与 Git 的复盘
├── 任务二_OKTI说明.md          图像压缩/解压：思路、测试、压缩率
├── 任务三_MNIST说明.md         手写数字识别：全连接 vs 卷积
├── 任务四_Demo说明.md          画板 Demo：修了哪些 bug、为什么
├── 论文阅读报告.md             图像分割方向：综述 + U-Net + RoWeeder
├── 高铁网络关键节点_文献学习记录.md  另一个课题的文献笔记（GSCC / 环路 / 拆解）
├── 补充任务A_函数拟合.md       欠拟合/过拟合/学习率三组实验
├── 学习记录.md                 ★ 这一个月的复盘（考核要求交的那一份）
├── AI使用说明.md               AI 用在哪、哪里错了、我怎么核实
│
├── encoder.py                  OKTI 编码器（p/d/r/i/I 六种写法都用上）
├── decoder.py                  OKTI 解码器（输出 PNG + 中文报错）
├── test_okti.py                自测脚本：官方样例 + 往返测试 + 10 个坏文件
├── mnist.py                    MNIST 全连接基线（3 轮 97.37%）
├── mnist_cnn.py                MNIST 卷积网络（3 轮 98.83%）
├── demo_app.py                 tkinter 画板 Demo
├── test_demo.py                Demo 的批量验证：用测试集模拟画板输入
├── function_fit.py             补充任务 A 的三个实验
├── transformer/                ★ 手写 Transformer + 论文笔记
├── unet/                       ★ U-Net 最小复现 + 跳跃连接对照
└── assets/                     所有实验产出的图片、日志、报告
```

带 ★ 的两个目录是 12 月新做的，前面四个任务是 10 月提交后按反馈重写的版本。

## 二、怎么跑

```bash
# 1. 环境（已经建过的可以跳过）
conda create -n agri_ai python=3.10 -y
conda activate agri_ai
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install pillow numpy matplotlib

# 2. 任务二：编解码 + 自测
python test_okti.py            # 会打印完整测试报告，并写入 assets/okti_results.md

# 3. 任务三：训练
python mnist_cnn.py            # 约 3 轮，产出 mnist_cnn.pth 和 assets/mnist_curve.png

# 4. 任务四：Demo
python demo_app.py

# 5. 补充任务 A
python function_fit.py         # 产出 3 张图 + assets/fit_log.md

# 6. 延伸：Transformer 和 U-Net
cd transformer && python train.py
cd unet && python train_synthetic.py
```

## 三、四个主任务的状态

| 任务 | 状态 | 关键结果 | 说明 |
|---|---|---|---|
| 一 环境配置 | 完成 | `cuda.is_available()` = True | [任务一_环境配置.md](任务一_环境配置.md) |
| 二 OKTI | **完成度比 10 月高** | 往返 6/6 逐像素一致；色块图压到原始数据的 20.1% | [任务二_OKTI说明.md](任务二_OKTI说明.md) |
| 三 MNIST | 完成（两个模型都实跑） | 卷积 **98.83%**，全连接 97.37%（同为 3 轮） | [任务三_MNIST说明.md](任务三_MNIST说明.md) |
| 四 Demo | **修好了，现在真的能跑** | 模拟画板输入 92.33%；笔刷加粗后 87.00% | [任务四_Demo说明.md](任务四_Demo说明.md) |

## 四、12 月新增的延伸工作

| 工作 | 对应学习清单 | 结果 |
|---|---|---|
| 手写 Transformer（不用 `nn.MultiheadAttention`） | 实践 2：实现简化版 Transformer | 字符级语料 loss 5.79 → 0.054；位置编码对照 **99.0% vs 47.4%** |
| U-Net 复现 + 跳跃连接消融 | 论文阅读 + 视觉方向入门 | 有跳跃连接 IoU **0.985**，去掉后 0.938 |
| OKTI 编码器补全 + 系统自测 | 任务二要求 | 6 组往返测试 + 10 组异常输入，全部拦截 |
| 补充任务 A 补全 | 看训练过程 | 过拟合实验：训练 MSE 0.00045 vs 新数据 0.135（差 298 倍） |
| MNIST 全连接 vs 卷积对照 | 任务三 | 97.37% vs 98.83%，参数量 101,770 vs 206,922 |
| Demo 批量验证脚本 | 任务四 | 预处理管线本身吃掉 6.5 个百分点（98.83% → 92.33%） |
| 论文阅读报告 | 论文清单 | U-Net + RoWeeder + 分割综述，题录逐条核对 arXiv 原页 |
| 高铁网络关键节点文献笔记 | 论文清单（另一个课题） | GSCC、环路中心性、网络拆解、聚类、高铁应用，十几篇整理成一份笔记 |

每项的具体数据、图表和"没做完什么"都在对应目录的 README 里。

## 五、这个月改掉的四个错误

上一版有几处问题，是我自己回头看代码才发现的，记在这里当个教训：

1. **Demo 根本跑不起来。** `demo_app.py` 写死了 `CNNNet`，训练脚本存的却是 `SimpleNet`，`load_state_dict` 必然报 Missing keys。改成读 state_dict 的 key 自动判断结构。
2. **README 写"CNN 增强版"，代码是全连接。** 文档和代码对不上是最危险的一种错，现在 `mnist_cnn.py` 真的训了卷积网络。
3. **MNIST 文档写"训练 2 轮"，代码是 `range(10)`，注释还写"只训练2轮"。** 三处互相矛盾，已统一成 3 轮。
4. **解码器只 `print` 像素，不输出图片。** 任务二要求"把图还原回来"，原来其实没产物。现在会存 PNG。

## 六、已知的不足

- 所有深度学习的实验都在**自造或公开的小数据**上，没有真实农业数据，所以这些数字不能当成农业场景的效果。
- Transformer 只做了 Decoder，没写 cross-attention 和 KV Cache。
- U-Net 只和"去掉跳跃连接"比了一次，没和 FCN、DeepLab 等结构对比。
- 补充任务 B（CIFAR-10）没有做，原因见 [学习记录.md](学习记录.md)。
- 数学基础（线代、概率）还在补，很多公式是"看得懂结论、推不动过程"的状态。

## 七、下一步计划

1. 期末考完把数学分析、高等代数的错题系统整理一遍，这是最欠的账。
2. 找一个小规模公开农业数据集（叶片病害分割），把 U-Net 的 IoU 真实跑出来。
3. Transformer 补 KV Cache，做一次"开/关"的生成速度对比。
4. 学 LoRA，用一个小模型做一次微调，比较微调前后在同一评估集上的差异。