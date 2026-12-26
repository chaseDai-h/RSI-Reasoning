# RSI-Reasoning · 验证器筛选下的递归自训练

在 GSM8K 数学题上，如果每轮都让更新后的模型生成下一批训练答案，它能比始终使用初始模型生成答案学得更好吗？

## 第 10 轮消融结果

Qwen3-0.6B 在三个种子上的平均分（%）。各组从对应种子的第 5 轮递归模型继续训练，共享第 6 轮基础候选回答，每轮训练 480 条。

| 方法 | Greedy | pass@1 | pass@4 | 挑战集 Greedy |
|---|---:|---:|---:|---:|
| A 原始递归训练 | 59.33 | 60.65 | 73.93 | 40.51 |
| B 动态难度筛选 | 61.47 | 60.47 | 73.27 | 40.38 |
| C STaR 答案引导 | 63.73 | **62.53** | 77.93 | 44.74 |
| D 两者结合 | **63.80** | 62.15 | **78.27** | **44.87** |

C、D 组的四项均值均高于 A 组。两组之间差距较小，尚不能确定组合策略有稳定优势。结果来自 GSM8K 训练集内的留出题目，未使用官方测试集。

- B 优先选择四次采样中仅一次答对的题目，再按命中次数递增补足预算。
- C 借鉴 [STaR](https://arxiv.org/abs/2203.14465)，对四次均失败的题目提供标准数值答案，额外生成四次。通过数值验证、算式及提示泄漏初筛后，将候选回答并入样本池随机抽取。训练时输入原题，不含答案提示。筛选无法保证推导正确。
- D 将引导后答对的题目与独立采样仅一次答对的题目列为同一最高优先级。C、D 使用了额外监督和生成预算。

## 基础实验结果

下表为种子 42、43、44 的平均值，单位为 %。M0 是初始模型。所有题目均来自 GSM8K 的 train 划分，以下结果仅用于内部对照，未使用官方测试集。

| Qwen3 | 生成策略 | 轮次 | Greedy | pass@1 | pass@4 | 挑战集 Greedy |
|---|---|---:|---:|---:|---:|---:|
| 0.6B | M0 | 0 | 48.20 | 43.53 | 71.87 | 25.38 |
| 0.6B | 固定 | 5 | 55.73 | 55.72 | 76.13 | 32.56 |
| 0.6B | 递归 | 5 | 59.53 | 59.90 | 74.40 | 38.08 |
| 0.6B | 固定 | 10 | 56.20 | 56.65 | 75.93 | 33.85 |
| 0.6B | 递归 | 10 | 59.33 | 60.65 | 73.93 | 40.51 |
| 1.7B | M0 | 0 | 78.00 | 78.50 | 87.73 | 62.69 |
| 1.7B | 固定 | 5 | 77.87 | 78.53 | 86.93 | 61.92 |
| 1.7B | 递归 | 5 | 78.67 | 79.62 | 86.33 | 63.97 |

0.6B 第 10 轮递归组的 pass@1 比固定组高 4.00 个百分点，但 pass@4 低 2.00 个百分点。第 5 到第 10 轮，递归组 pass@1 只增加 0.75 个百分点。单次采样更可靠，四次采样能覆盖的题目比例却略有下降。1.7B 的组间差异较小。

开发集共 500 题。Greedy 统计贪心解码的正确率，pass@1 统计每题四次采样的平均正确率，pass@4 统计至少答对一次的题目比例。挑战集另取 260 道参考答案中至少有五处计算标记的题目。验证器检查最终数值，无法保证推理过程正确，格式变化也可能影响得分。

## 训练流程

两组都继承上一轮的 LoRA 权重并重建优化器。固定组始终用 M0 出答案，递归组用上一轮自己的模型出答案。每题采样四次，保留首个验证通过的回答，两组随机等量取样，每轮最多各 480 条。关闭 thinking，温度 0.7，top-p 0.9，最多生成 384 个 token。Q/V 投影使用 LoRA，秩 16，alpha 32，每轮训练一个 epoch，批量 8，学习率 5e-5。

前六轮每轮使用 1000 道新题，之后四轮重新打乱旧题并生成答案。后期表现同时受到题目复用的影响。第五轮另用 500 道探针题检查生成样本对共同起点学生的训练价值。

## 离线核对

在仓库根目录运行 `python3 verify.py`，只需 Python 标准库。脚本从 results 下的 scores.csv 逐题对错记录计算贪心和挑战集准确率，从 overview.csv 汇总采样指标。仓库未收录模型权重、原始生成文本或训练断点。

## 从头复现

使用 Linux、Python 3.10 和兼容本机 CUDA 的 PyTorch，原实验使用 48 GB 显卡。先安装 PyTorch，再执行以下命令。数据来自 [OpenAI GSM8K](https://github.com/openai/grade-school-math)，模型来自 [Qwen](https://huggingface.co/Qwen)。

```bash
python -m pip install -r requirements.txt
mkdir -p assets/gsm8k
curl -fL https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl -o assets/gsm8k/train.jsonl
echo '17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465  assets/gsm8k/train.jsonl' | sha256sum -c -
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir assets/q06
hf download Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --local-dir assets/q17
export CUDA_VISIBLE_DEVICES=0
for seed in 42 43 44; do
  bash reproduce.sh scale_v3 06 "$seed" || exit 1
  bash reproduce.sh extend06 06 "$seed" || exit 1
  bash reproduce.sh scale_v3 17 "$seed" || exit 1
done
```

scale_v3 和 extend06 分别保留两个阶段的代码。后者会核对并复制同一种子的前五轮产物，再继续到第十轮。请保留各阶段 runs 目录。只复现 0.6B 时可跳过 1.7B 下载和最后一条训练命令。

## 复现消融实验

先完成上述三个种子的 0.6B 基础与延续实验，保留 extend06/runs 下的断点、采样和统计文件。沿用相同环境与 GPU 型号，在空闲卡上依次运行以下命令。

```bash
export CUDA_VISIBLE_DEVICES=0
for arm in B C D; do
  bash ablation06/launch.sh "$arm" || exit 1
done
```

运行 `python3 verify.py` 可离线核对结果。results/ablation06.json 保存 9 次实验第 6 至 10 轮的逐题对错位串。dev、challenge 为贪心评估，sampling 每四位对应一道开发题。missed 为原始采样全错题数，extra 为额外回答数，guided 为入选的引导样本数，histogram 按原始命中 0 至 4 次统计入选题数。
