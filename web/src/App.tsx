import { useEffect, useMemo, useRef, useState } from 'react'

type Vitals = {
  hr: number | null
  sqi: number | null
  hrv_bpm: number | null
  latency_ms: number | null
  fps: number
  bvp: number[]
  has_face: boolean
  running: boolean
  error: string | null
  model: string
  gaze_x?: number
  gaze_y?: number
  gaze_label?: string
  motion?: number
  motion_label?: string
  presence?: number
  attention?: number
  expression?: string
  ts: number
}

type Emotion = {
  label: string
  confidence: number
  rationale: string
  source: string
  disclaimer: string
  features: Record<string, unknown>
}

const streamUrl = '/api/stream'

function Waveform({ samples }: { samples: number[] }) {
  const sig = samples.length
    ? `${samples.length}:${samples[0]?.toFixed?.(2)}:${samples[samples.length >> 1]?.toFixed?.(2)}:${samples[samples.length - 1]?.toFixed?.(2)}`
    : ''
  const points = useMemo(() => {
    if (!samples.length) return ''
    const vals = samples.map(Number)
    const mean = vals.reduce((a, b) => a + b, 0) / vals.length
    const centered = vals.map((v) => v - mean)
    const peak = Math.max(...centered.map((v) => Math.abs(v)), 1e-6)
    return centered
      .map((v, i) => {
        const x = (i / Math.max(1, centered.length - 1)) * 100
        const y = 50 - (v / peak) * 38
        return `${x},${y}`
      })
      .join(' ')
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sig])

  return (
    <svg className="wave" viewBox="0 0 100 100" preserveAspectRatio="none">
      <polyline
        fill="none"
        stroke="rgba(110,240,224,0.9)"
        strokeWidth="1.4"
        points={points || '0,50 100,50'}
      />
    </svg>
  )
}

function sqiHint(sqi: number | null): string {
  if (sqi == null) return '等待有效脉搏窗'
  if (sqi >= 0.5) return '信号较好，心率较可信'
  if (sqi >= 0.25) return '信号一般，注意光照与姿势'
  return '信号偏弱，先稳住脸与光线'
}

export default function App() {
  const [vitals, setVitals] = useState<Vitals | null>(null)
  const [emotion, setEmotion] = useState<Emotion | null>(null)
  const [useLlm, setUseLlm] = useState(true)
  const [connected, setConnected] = useState(false)
  const wsRef = useRef<WebSocket | null>(null)

  useEffect(() => {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws'
    const ws = new WebSocket(`${proto}://${location.host}/ws/live?use_llm=${useLlm ? 'true' : 'false'}`)
    wsRef.current = ws
    ws.onopen = () => setConnected(true)
    ws.onclose = () => setConnected(false)
    ws.onerror = () => setConnected(false)
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data)
        if (msg.type === 'live') {
          setVitals(msg.vitals)
          setEmotion(msg.emotion)
        }
      } catch {
        /* ignore */
      }
    }
    return () => ws.close()
  }, [useLlm])

  const sqi = vitals?.sqi ?? null
  const sqiPct = Math.round(Math.max(0, Math.min(1, sqi ?? 0)) * 100)
  const barClass =
    sqi == null ? 'bar' : sqi >= 0.5 ? 'bar' : sqi >= 0.25 ? 'bar warn' : 'bar bad'

  const expr = vitals?.expression ?? emotion?.label ?? '—'
  const rationale = (emotion?.rationale ?? '').trim()
  const shortRationale =
    rationale.length > 42 ? `${rationale.slice(0, 42)}…` : rationale || '根据心率与信号质量推断'

  const liveLabel = !connected
    ? '离线'
    : vitals?.running
      ? '实时监测中'
      : '引擎启动中…'

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand-block">
          <div className="brand">
            PulseCam
            <span>MONITOR</span>
          </div>
          <p className="tagline">摄像头 rPPG 心率与状态面板</p>
        </div>
        <div className="meta">
          <label className="toggle inline" title="开启后用大模型润色情绪文案">
            <input
              type="checkbox"
              checked={useLlm}
              onChange={(e) => setUseLlm(e.target.checked)}
            />
            LLM
          </label>
          <span className="live-pill">
            <span className={`status-dot ${connected && vitals?.running ? 'on' : ''}`} />
            {liveLabel}
          </span>
        </div>
      </header>

      <main className="stage">
        <section className="video-shell">
          <img src={streamUrl} alt="PulseCam" decoding="async" draggable={false} />
          <div className="hud-corner tl" />
          <div className="hud-corner tr" />
          <div className="hud-corner bl" />
          <div className="hud-corner br" />
          <div className="video-caption">
            正对镜头 · 稳定光线 · 黄色框为人脸 ROI
          </div>
        </section>

        <aside className="side">
          <div className="vitals-row">
            <div className="card vitals-hr">
              <h2>
                心率 <span>HR</span>
              </h2>
              <div className="hr-value">
                {vitals?.hr != null ? vitals.hr.toFixed(0) : '--'}
                <small>BPM</small>
              </div>
              <p className="hint">由脉搏波频谱估计</p>
              <div className="row compact">
                <span>人脸 {vitals?.has_face ? '已锁定' : '未检测到'}</span>
                <span>{(vitals?.fps ?? 0).toFixed(0)} FPS</span>
              </div>
            </div>
            <div className="card vitals-sqi">
              <h2>
                信号质量 <span>SQI</span>
              </h2>
              <div className={barClass}>
                <i style={{ width: `${sqiPct}%` }} />
              </div>
              <p className="hint">{sqiHint(sqi)}</p>
              <div className="row compact">
                <span>指数 {sqi != null ? sqi.toFixed(2) : '—'}</span>
                <span>HRV {vitals?.hrv_bpm != null ? `${vitals.hrv_bpm.toFixed(0)}` : '—'}</span>
              </div>
            </div>
          </div>

          <div className="card card-bvp">
            <div className="card-head">
              <h2>
                脉搏波 <span>BVP</span>
              </h2>
              <span className="chip">血容积变化</span>
            </div>
            <Waveform samples={vitals?.bvp ?? []} />
            <p className="hint">近期窗口波形，主峰对应心跳节律</p>
          </div>

          <div className="metric-grid">
            <div className="card metric">
              <h2>
                表情 <span>EXPR</span>
              </h2>
              <div className="metric-value amber">{expr}</div>
              <p className="hint">{shortRationale}</p>
              <div className="row compact">
                <span>来源 {emotion?.source ?? '—'}</span>
                <strong>
                  置信 {emotion?.confidence != null ? emotion.confidence.toFixed(2) : '—'}
                </strong>
              </div>
            </div>
            <div className="card metric">
              <h2>
                朝向 <span>GAZE</span>
              </h2>
              <div className="metric-value">{vitals?.gaze_label ?? '—'}</div>
              <p className="hint">相对惯常坐姿的头姿偏移</p>
              <div className="row compact">
                <span>水平 {vitals?.gaze_x != null ? vitals.gaze_x.toFixed(2) : '—'}</span>
                <span>垂直 {vitals?.gaze_y != null ? vitals.gaze_y.toFixed(2) : '—'}</span>
              </div>
            </div>
            <div className="card metric">
              <h2>
                动作 <span>MOVE</span>
              </h2>
              <div className="metric-value">{vitals?.motion_label ?? '—'}</div>
              <p className="hint">头部移动幅度</p>
              <div className="row compact">
                <span>运动 {vitals?.motion != null ? vitals.motion.toFixed(2) : '—'}</span>
                <span>专注 {vitals?.attention != null ? vitals.attention.toFixed(2) : '—'}</span>
              </div>
            </div>
            <div className="card metric">
              <h2>
                在场 <span>PRES</span>
              </h2>
              <div className="metric-value">
                {vitals?.presence != null ? `${Math.round(vitals.presence * 100)}%` : '—'}
              </div>
              <p className="hint">人脸稳定出现的比例</p>
              <div className="row compact">
                <span>{vitals?.has_face ? '跟踪中' : '目标丢失'}</span>
                <span>presence</span>
              </div>
            </div>
          </div>
        </aside>
      </main>

      <footer className="footer">
        <div>
          模型 {vitals?.model ?? '—'}
        </div>
        <div>{vitals?.error ? `错误: ${vitals.error}` : ''}</div>
      </footer>
    </div>
  )
}
