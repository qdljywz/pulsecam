# rPPG 推理链路

面向 **PulseCam** 的 **rPPG**（remote Photoplethysmography）推理说明。训练与面试向内容见 [rppg-training-study.html](rppg-training-study.html)；权属见 [NOTICE.md](../NOTICE.md)。

## 1. 在测什么

普通摄像头拍脸，从皮肤反射光里估计血容积变化，得到类似接触式 PPG 的 **BVP**（Blood Volume Pulse）波形，再估计心率 **HR（BPM）**。

## 2. 主链

```text
摄像头 / 视频
    → 人脸检测与 ROI
    → 时序帧堆叠 / 预处理
    → rPPG 模型前向 → BVP
    → 去趋势 / 带通
    → FFT 或峰检测 → HR
    → 可选：HRV、信号质量 SQI
```

## 3. ROI 与输入

- 检测人脸，裁额头/脸颊等 ROI，缩放到模型要求尺寸。
- PulseCam 默认权重输入约为 **36×36×3**（见 `server/model_loader.py`）。
- 实时路径多为滑动窗 + 流式 `step`；离线评测常用固定 clip 协议——两套数字不要混比。

## 4. 后处理

1. 模型输出波形 ŝ  
2. 去趋势 / 带通（约 0.75–2.5 Hz，对应常见静息～中等活动心率）  
3. FFT 主峰或峰检测 → BPM  
4. SQI：当前窗是否可信（运动、光照、ROI 丢失时先看这个）

## 5. 和传统方法的关系

CHROM / POS / GREEN 等用手写投影从 RGB 时序提信号；深度模型直接从 clip 回归 BVP。自学时两者都要懂：前者解释「信号从哪来」，后者是当前演示主路径。
