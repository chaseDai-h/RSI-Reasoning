# RSI-Reasoning · 验证器筛选下的递归自训练

在 GSM8K 数学题上，如果每轮都让更新后的模型生成下一批训练答案，它能比始终使用初始模型生成答案学得更好吗？

## 实验结果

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
