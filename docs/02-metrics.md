# rPPG 指标与评测协议

业务看的是 BPM。训练 loss 好看不等于心率准。

## 1. 常用指标

对样本 \(i\)，标签心率 \(y_i\)，预测 \(\hat{y}_i\)（单位 BPM）：

### MAE（Mean Absolute Error）

\[
\mathrm{MAE} = \frac{1}{N}\sum_i |\hat{y}_i - y_i|
\]

- 最好解释；论文与复现最常报。
- 解读时务必写清数据集与协议（窗长、split）。

### RMSE

对大误差更敏感。常与 MAE 一并报告。

### Pearson \(r\)

预测与标签心率（或波形）的相关；高相关不等于低 MAE。

## 2. 协议比数字更重要

| 协议 | 含义 |
|------|------|
| **Subject-independent** | 按人划分：同一人不能同时进 train/test |
| **Intra-dataset** | 同一数据集内划分 |
| **Cross-dataset** | A 库训练、B 库测试，看泛化 |

验证闭环必须是：**ŝ → 与训练一致的带通 → 估 HR → 再算 MAE**。只报波形 MSE 会出现「loss 好看、BPM 仍歪」。

## 3. 实时 Demo vs 论文 MAE

- 论文：固定协议、整段/固定窗、与标签比。
- PulseCam HUD：短窗瞬时估计，会抖；先看 SQI / ROI / 光照，再怀疑权重。
