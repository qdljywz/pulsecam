# PulseCam

基于 **rPPG**（remote Photoplethysmography，远程光电容积描记）的本地心率实验项目：桌面 demo、Web HUD，以及可选的 LLM 情绪解读层。

![PulseCam Web HUD](docs/assets/pulsecam-hero.png)

> **免责声明**：仅供学习与演示，**非医疗器械**。心率与情绪解读均不能用于诊断或健康决策。

## 功能

- 桌面 OpenCV HUD：实时心率 / SQI / BVP
- **Web UI（React）**：浏览器监控台 + 情绪面板
- 情绪层：规则启发式（默认可用）+ 可选 LLM 文案增强
- Know-how 文档：推理链路、指标、训练自学页（含 FacePhys 深读）

第三方推理依赖与权属见 [NOTICE.md](NOTICE.md)。

## 环境

- Windows / macOS / Linux
- Python 3.9–3.13
- Node.js 18+（Web UI）
- 摄像头

## 安装

```bash
git clone https://github.com/qdljywz/pulsecam.git
cd pulsecam

python -m venv .venv
# Windows
.\.venv\Scripts\pip.exe install -r requirements.txt
# macOS / Linux
# .venv/bin/pip install -r requirements.txt

cd web
npm install
cd ..
```

默认权重已随仓库提供：`weights/PulseCam-HR-v1.weights.h5`（约 3 MB）。复制 `.env.example` 为 `.env` 即可；`PULSECAM_MODEL=PulseCam-HR-v1` 会加载该文件。

## Web UI（推荐）

开两个终端（在仓库根目录）：

**1) 后端（摄像头 + rPPG + API）**

```bash
# Windows
.\.venv\Scripts\python.exe -m uvicorn server.app:app --host 127.0.0.1 --port 8787
# macOS / Linux
# .venv/bin/python -m uvicorn server.app:app --host 127.0.0.1 --port 8787
```

**2) 前端（Vite）**

```bash
cd web
npm run dev
```

浏览器打开：http://127.0.0.1:5173

### 可选：LLM 情绪文案

在 `.env` 中填写 OpenAI 兼容接口：

```bash
OPENAI_API_KEY=sk-...
# OPENAI_BASE_URL=https://api.openai.com/v1
# PULSECAM_LLM_MODEL=gpt-4o-mini
```

不配置也能用：情绪面板走本地规则引擎。

## 桌面 Demo

```bash
.\.venv\Scripts\python.exe demos\realtime_webcam.py
.\.venv\Scripts\python.exe demos\process_video.py --video path\to\face.mp4
.\.venv\Scripts\python.exe demos\probe_webcam.py --seconds 25
```

## 文档

| 文档 | 内容 |
|------|------|
| [docs/rppg-training-study.html](docs/rppg-training-study.html) | **自学主页**（术语、自检、面试、FacePhys 训练深读） |
| [docs/01-rppg-pipeline.md](docs/01-rppg-pipeline.md) | rPPG 推理链路 |
| [docs/02-metrics.md](docs/02-metrics.md) | MAE / RMSE / 协议 |
| [docs/03-training-deep-dive.md](docs/03-training-deep-dive.md) | 训练要点摘要 |
| [docs/04-roadmap.md](docs/04-roadmap.md) | 后续路线 |

## 开源说明

- PulseCam 代码与文档：[MIT](LICENSE)
- 第三方组件与权重表述：[NOTICE.md](NOTICE.md)
- 模型对外 ID：`PulseCam-HR-v1`；加载走 open-rppg FacePhys 网络类（见 NOTICE）
