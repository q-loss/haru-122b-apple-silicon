// Haru 122B Live Call — Official-style full-duplex phone UI powered by speech.cpp + Haru-Strata

const $ = (id) => document.getElementById(id);
const ASSET_VER = '20261207a';
const STORAGE_KEY = 'haru122b_prefs_v3';

const Palette = {
  user: ['#a3d977', '#3fb984', '#e8d36a'],
  model: ['#ff9a7b', '#f9614f', '#ffb35c'],
  userBars: '#3aa877',
  modelBars: '#f26b4f',
};

const PRESETS = {
  'haru-ja': {
    name: 'ハル',
    other_name: '',
    language: 'ja',
    gender: 'female',
    backchannel: 'mid',
    persona: '明るくて聞き上手な友達。相手の話をよく聞いて、自然な日本語の話し言葉でテンポよく楽しく会話する。',
    relationship: '気心の知れた親しい友達',
    situation: '夜のちょっとした雑談電話',
    speak_first: true,
  },
  'aoi-ja': {
    name: 'アオイ',
    other_name: '',
    language: 'ja',
    gender: 'female',
    backchannel: 'high',
    persona: '穏やかで優しい聞き役。相手の話に共感しながら、落ち着いたトーンでゆっくり返す。',
    relationship: '信頼している相談相手',
    situation: '一日の終わりにゆっくり話す電話',
    speak_first: true,
  },
  'kenji-ja': {
    name: 'ケンジ',
    other_name: '',
    language: 'ja',
    gender: 'male',
    backchannel: 'mid',
    persona: '気さくでユーモアのある関西弁の友人。ノリよくツッコミや相槌を入れながら喋る。',
    relationship: '学生時代からの飲み仲間',
    situation: '最近あった面白い出来事を話す雑談電話',
    speak_first: true,
  },
  'haru-en': {
    name: 'Haru',
    other_name: '',
    language: 'en',
    gender: 'female',
    backchannel: 'mid',
    persona: 'Warm, curious, and natural conversational partner who speaks casually and responds quickly.',
    relationship: 'Close friend',
    situation: 'A relaxed evening voice call catching up',
    speak_first: true,
  },
};

const nowSec = () => performance.now() / 1000;
const prefersReducedMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;

function rgba(hex, alpha) {
  const v = parseInt(hex.slice(1), 16);
  return `rgba(${(v >> 16) & 255}, ${(v >> 8) & 255}, ${v & 255}, ${alpha})`;
}

function normalizedLevel(peak) {
  return Math.max(0, Math.min(1, (20 * Math.log10(Math.max(peak, 1e-6)) + 60) / 60));
}

function barHeight(peak) {
  const db = 20 * Math.log10(Math.max(peak, 1e-6));
  return Math.max(0, Math.min(1, (db + 45) / 42));
}

// ---- Official Haru WaveHistory + Living Blob + Dual WaveLanes ----

class WaveHistory {
  static binSeconds = 0.05;
  static capacity = 1200;

  constructor() {
    this.peaks = [new Float32Array(WaveHistory.capacity), new Float32Array(WaveHistory.capacity)];
    this.last = [null, null];
  }

  static slot(bin) {
    const c = WaveHistory.capacity;
    return ((bin % c) + c) % c;
  }

  reset() {
    this.peaks[0].fill(0);
    this.peaks[1].fill(0);
    this.last = [null, null];
  }

  add(track, time, peak) {
    const bin = Math.floor(time / WaveHistory.binSeconds);
    const p = this.peaks[track];
    const newest = this.last[track];
    if (newest == null || bin - newest >= WaveHistory.capacity) {
      p.fill(0);
      this.last[track] = bin;
    } else if (bin > newest) {
      for (let b = newest + 1; b <= bin; b++) {
        p[WaveHistory.slot(b)] = 0;
      }
      this.last[track] = bin;
    } else if (newest - bin >= WaveHistory.capacity) {
      return;
    }
    const s = WaveHistory.slot(bin);
    p[s] = Math.max(p[s], peak);
  }

  peak(track, bin) {
    const newest = this.last[track];
    if (newest == null || bin > newest || newest - bin >= WaveHistory.capacity) return 0;
    return this.peaks[track][WaveHistory.slot(bin)];
  }
}

class BlobState {
  constructor() {
    this.level = 0;
    this.phase = Math.random() * 10;
    this.lastTime = null;
  }
}

function drawBlob(ctx, x, y, width, height, raw, t, state, colors, reduced) {
  const dt = Math.min(0.1, state.lastTime == null ? 0 : t - state.lastTime);
  state.lastTime = t;
  const target = Math.max(0, Math.min(1, (raw - 0.18) / 0.62));
  const tau = target > state.level ? 0.05 : 0.25;
  state.level += (target - state.level) * (1 - Math.exp(-dt / tau));
  const l = state.level;
  if (!reduced) state.phase += dt * (1.7 + 2.2 * l);

  const w = Math.min(width, height);
  const cx = x + width / 2;
  const cy = y + height / 2;
  const breath = reduced ? 1 : 1 + 0.06 * Math.sin(t * 1.6) * (1 - l);
  const r = w * 0.24 * (1 + 0.38 * l) * breath;
  const amp = reduced ? 0.015 : 0.025 + 0.045 * l;

  const trace = (radius, a, shift) => {
    const n = 72;
    const ph = state.phase + shift;
    ctx.beginPath();
    for (let i = 0; i <= n; i++) {
      const th = (i / n) * Math.PI * 2;
      const k = 1 + a * (
        0.6 * Math.sin(2 * th + 0.7 * ph + 4.1) +
        0.45 * Math.sin(3 * th + 1.3 * ph) +
        0.15 * Math.sin(5 * th - 1.1 * ph + 1.7)
      );
      const px = cx + radius * k * Math.cos(th);
      const py = cy + radius * k * Math.sin(th);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
  };

  trace(r * 1.2, amp * 1.2, 2.1);
  ctx.fillStyle = rgba(colors[2], 0.14 + 0.16 * l);
  ctx.fill();

  trace(r * 1.08, amp * 1.1, 1.0);
  ctx.fillStyle = rgba(colors[0], 0.26 + 0.14 * l);
  ctx.fill();

  const a = state.phase * 0.6;
  const grad = ctx.createLinearGradient(
    cx + Math.cos(a) * r, cy + Math.sin(a) * r,
    cx - Math.cos(a) * r, cy - Math.sin(a) * r
  );
  colors.forEach((c, i) => grad.addColorStop(i / (colors.length - 1), c));
  trace(r, amp, 0);
  ctx.fillStyle = grad;
  ctx.fill();

  const gx = cx - r * 0.28;
  const gy = cy - r * 0.32;
  const gloss = ctx.createRadialGradient(gx, gy, 0, gx, gy, r * 0.45);
  gloss.addColorStop(0, 'rgba(255, 255, 255, 0.48)');
  gloss.addColorStop(1, 'rgba(255, 255, 255, 0)');
  ctx.beginPath();
  ctx.ellipse(gx, gy, r * 0.45, r * 0.3, 0, 0, Math.PI * 2);
  ctx.fillStyle = gloss;
  ctx.fill();
}

function roundRect(ctx, x, y, w, h, r) {
  r = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function drawLane(ctx, width, height, history, track, t, color, dotColor) {
  const PITCH = 5;
  const BAR = 2.6;
  const INSET = 18;
  const bin = WaveHistory.binSeconds;
  const right = width - INSET;
  const mid = height / 2;
  const count = Math.floor((right - INSET) / PITCH) + 2;
  const newest = Math.floor(t / bin);
  const first = newest - count + 1;

  for (let i = 0; i < count; i++) {
    const center = (first + i + 0.5) * bin;
    const px = right - ((t - center) / bin) * PITCH;
    if (px < INSET || px > right) continue;
    const fade = Math.min(1, (px - INSET) / 70);
    const h = barHeight(history.peak(track, first + i));
    if (h === 0) {
      ctx.beginPath();
      ctx.arc(px, mid, 1.1, 0, Math.PI * 2);
      ctx.globalAlpha = fade * 0.6;
      ctx.fillStyle = dotColor;
      ctx.fill();
      ctx.globalAlpha = 1;
    } else {
      const bh = Math.max(BAR, h * (height - 26));
      roundRect(ctx, px - BAR / 2, mid - bh / 2, BAR, bh, BAR / 2);
      ctx.fillStyle = rgba(color, fade);
      ctx.fill();
    }
  }
}

function prepCanvas(canvas) {
  if (!canvas) return null;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (!w || !h) return null;
  const dpr = window.devicePixelRatio || 1;
  const rw = Math.round(w * dpr);
  const rh = Math.round(h * dpr);
  if (canvas.width !== rw || canvas.height !== rh) {
    canvas.width = rw;
    canvas.height = rh;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, width: w, height: h };
}

// ---- PCM & WAV Helpers ----

function floatToPcm16(samples) {
  const buf = new ArrayBuffer(samples.length * 2);
  const view = new DataView(buf);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return buf;
}

function pcm16ToFloat(buffer) {
  const view = new DataView(buffer);
  const n = buffer.byteLength >> 1;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = view.getInt16(i * 2, true) / 32768;
  }
  return out;
}

function resampleLinear(input, srcRate, dstRate) {
  if (srcRate === dstRate || input.length === 0) return input;
  const ratio = srcRate / dstRate;
  const outLen = Math.max(1, Math.round(input.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const lo = Math.floor(pos);
    const hi = Math.min(input.length - 1, lo + 1);
    const frac = pos - lo;
    out[i] = input[lo] * (1 - frac) + input[hi] * frac;
  }
  return out;
}

function concatFloat32(chunks) {
  let total = 0;
  for (const c of chunks) total += c.length;
  const out = new Float32Array(total);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.length;
  }
  return out;
}

function encodeWavBlob(channels, sampleRate) {
  const numChannels = channels.length;
  const length = Math.max(...channels.map((c) => c.length));
  const dataBytes = length * numChannels * 2;
  const buf = new ArrayBuffer(44 + dataBytes);
  const v = new DataView(buf);
  const writeStr = (off, s) => {
    for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, 'RIFF');
  v.setUint32(4, 36 + dataBytes, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, numChannels, true);
  v.setUint32(24, sampleRate, true);
  v.setUint32(28, sampleRate * numChannels * 2, true);
  v.setUint16(32, numChannels * 2, true);
  v.setUint16(34, 16, true);
  writeStr(36, 'data');
  v.setUint32(40, dataBytes, true);
  let off = 44;
  for (let i = 0; i < length; i++) {
    for (let ch = 0; ch < numChannels; ch++) {
      const s = i < channels[ch].length ? Math.max(-1, Math.min(1, channels[ch][i])) : 0;
      v.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      off += 2;
    }
  }
  return new Blob([buf], { type: 'audio/wav' });
}

function chunkPeak(samples) {
  let peak = 0;
  for (let i = 0; i < samples.length; i++) {
    const a = Math.abs(samples[i]);
    if (a > peak) peak = a;
  }
  return peak;
}

function formatClock(sec) {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  return `${String(m).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
}

// ---- Low-latency Native-Rate AudioWorklet Mic Recorder (with Speech Leveler & Watchdog) ----

class MicStream {
  constructor(targetRate, opts = {}) {
    const o = typeof opts === 'number' ? { emitSize: opts } : (opts || {});
    // targetRate === 0 keeps native AudioContext sampleRate so server's KaiserBest ResampleStream handles it cleanly!
    this.targetRate = targetRate || 0;
    this.emitSize = o.emitSize || 0;
    this.sampleRate = 24000;
    this.deviceId = o.deviceId || '';
    this.envMode = o.envMode || 'speaker'; // 'speaker' (AEC+NS+AGC) or 'headset' (raw high-fidelity)
    this.enableLeveler = o.enableLeveler !== false;
    this.ctx = o.ctx || null;
    this.ownsCtx = !this.ctx;
    this.stream = null;
    this.src = null;
    this.node = null;
    this.fallbackNode = null;
    this.silentGain = null;
    this.watchdogId = 0;
    this.workletBlocks = 0;
    this.usingFallback = false;
    this.muted = false;
    this.chunks = [];
    this.bufferedSamples = 0;
    this.onChunk = null;
    this.latestPeak = 0;
    this.latestDbfs = -90;
    this.levelerGain = 1.0;
    this.levelerEnv = 0.0;
    this.txChunks = 0;
    this.lastLoudTime = 0;
    this.hasHeardSignal = false;
  }

  async start() {
    const rawMode = this.envMode === 'headset';
    const audioConstraints = {
      echoCancellation: !rawMode,
      noiseSuppression: !rawMode,
      autoGainControl: !rawMode,
      channelCount: 1,
    };
    if (this.deviceId) {
      audioConstraints.deviceId = { ideal: this.deviceId };
    }
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: audioConstraints,
      video: false,
    });
    if (!this.ctx) {
      this.ctx = new AudioContext();
      this.ownsCtx = true;
    }
    if (this.ctx.state === 'suspended') {
      await this.ctx.resume();
    }
    this.sampleRate = this.targetRate > 0 ? this.targetRate : this.ctx.sampleRate;
    if (!this.emitSize) {
      // Half a Haru frame (66.7 ms) at the output stream sample rate
      this.emitSize = Math.max(256, Math.round(this.sampleRate / 15));
    }
    if (!this.ctx._haruRecorderLoaded) {
      await this.ctx.audioWorklet.addModule(`/haru/recorder-worklet.js?v=${ASSET_VER}`);
      this.ctx._haruRecorderLoaded = true;
    }
    this.src = this.ctx.createMediaStreamSource(this.stream);
    this.node = new AudioWorkletNode(this.ctx, 'haru-recorder');
    // Non-zero (-120 dB) gain prevents Chrome from culling silent capture graphs on macOS
    this.silentGain = this.ctx.createGain();
    this.silentGain.gain.value = 1e-6;
    this.workletBlocks = 0;
    this.usingFallback = false;
    this.lastLoudTime = nowSec();
    this.hasHeardSignal = false;

    this.node.port.onmessage = (e) => {
      this.workletBlocks++;
      this.#handleRawBlock(e.data);
    };
    this.src.connect(this.node);
    this.node.connect(this.silentGain);
    this.silentGain.connect(this.ctx.destination);

    // Watchdog: if AudioWorklet produces 0 blocks after 1.2 s, force resume + ScriptProcessor fallback
    this.watchdogId = setTimeout(() => {
      if (!this.ctx || !this.src || this.workletBlocks > 0 || this.usingFallback) return;
      this.ctx.resume().catch(() => {});
      if (typeof this.ctx.createScriptProcessor === 'function') {
        this.usingFallback = true;
        const sp = this.ctx.createScriptProcessor(2048, 1, 1);
        sp.onaudioprocess = (ev) => {
          const ch0 = ev.inputBuffer.getChannelData(0);
          if (ch0 && ch0.length) this.#handleRawBlock(new Float32Array(ch0));
        };
        this.fallbackNode = sp;
        this.src.connect(sp);
        sp.connect(this.silentGain);
      }
    }, 1200);
  }

  #applySpeechLeveler(input) {
    if (!this.enableLeveler || this.muted) return input;
    const n = input.length;
    const out = new Float32Array(n);
    const targetRms = 0.14;   // ~ -17 dBFS (matches Haru's clean training distribution)
    const noiseFloor = 0.006; // ~ -44 dBFS (never boost room silence)
    const maxGain = 5.0;      // up to +14 dB gentle boost for quiet mics
    let env = this.levelerEnv;
    let gain = this.levelerGain;
    for (let i = 0; i < n; i++) {
      const x = input[i];
      const ax = x < 0 ? -x : x;
      env += (ax > env ? 0.008 : 0.0004) * (ax - env);
      if (env > noiseFloor) {
        const desired = Math.min(maxGain, Math.max(1.0, targetRms / Math.max(env, 1e-4)));
        gain += (desired > gain ? 0.0015 : 0.015) * (desired - gain);
      } else {
        // Slowly relax toward 1.0 during extended silence so background noise never pumps up
        gain += 0.00008 * (1.0 - gain);
      }
      let y = x * gain;
      const ay = y < 0 ? -y : y;
      if (ay > 0.85) {
        const s = 0.85 + 0.15 * Math.tanh((ay - 0.85) / 0.15);
        y = y < 0 ? -s : s;
      }
      out[i] = y;
    }
    this.levelerEnv = env;
    this.levelerGain = gain;
    return out;
  }

  #handleRawBlock(raw) {
    if (!this.ctx || !raw || raw.length === 0) return;
    const resampled = (this.targetRate === 0 || this.ctx.sampleRate === this.targetRate)
      ? raw
      : resampleLinear(raw, this.ctx.sampleRate, this.targetRate);
    const block = this.muted ? new Float32Array(resampled.length) : this.#applySpeechLeveler(resampled);
    const peak = this.muted ? 0 : chunkPeak(block);
    let sq = 0;
    for (let i = 0; i < block.length; i++) sq += block[i] * block[i];
    const rms = Math.sqrt(sq / Math.max(1, block.length));
    const db = 20 * Math.log10(Math.max(rms, 1e-5));
    this.latestDbfs = this.muted ? -90 : (this.latestDbfs * 0.65 + db * 0.35);
    this.latestPeak = this.muted ? 0 : Math.max(this.latestPeak * 0.7, peak);
    if (peak > 0.004) {
      this.lastLoudTime = nowSec();
      this.hasHeardSignal = true;
    }
    this.chunks.push(block);
    this.bufferedSamples += block.length;
    if (this.onChunk && this.bufferedSamples >= this.emitSize) {
      const merged = concatFloat32(this.chunks);
      const sendLen = Math.floor(merged.length / this.emitSize) * this.emitSize;
      const toSend = merged.subarray(0, sendLen);
      const rem = merged.subarray(sendLen);
      this.chunks = rem.length > 0 ? [rem.slice()] : [];
      this.bufferedSamples = rem.length;
      this.txChunks++;
      this.onChunk(toSend);
    }
  }

  beginStreaming(onChunk) {
    this.chunks = [];
    this.bufferedSamples = 0;
    this.txChunks = 0;
    this.lastLoudTime = nowSec();
    this.onChunk = onChunk;
  }

  take() {
    if (this.chunks.length === 0) return new Float32Array(0);
    const out = concatFloat32(this.chunks);
    this.chunks = [];
    this.bufferedSamples = 0;
    return out;
  }

  async stop() {
    clearTimeout(this.watchdogId);
    this.watchdogId = 0;
    this.onChunk = null;
    const rest = this.take();
    try { this.node?.disconnect(); } catch {}
    try { this.fallbackNode?.disconnect(); } catch {}
    try { this.src?.disconnect(); } catch {}
    try { this.silentGain?.disconnect(); } catch {}
    this.stream?.getTracks().forEach((t) => t.stop());
    if (this.ownsCtx && this.ctx) {
      await this.ctx.close().catch(() => {});
    }
    this.node = null;
    this.fallbackNode = null;
    this.src = null;
    this.silentGain = null;
    this.stream = null;
    this.ctx = null;
    return rest;
  }
}

// ---- Full-Duplex Dialogue Client (/v1/dialogue) ----

class HaruDialogueSession {
  constructor({ onModelFrame, onError, onStats } = {}) {
    this.onModelFrame = onModelFrame;
    this.onError = onError;
    this.onStats = onStats;
    this.ws = null;
    this.playCtx = null;
    this.ownsCtx = false;
    this.playNode = null;
    this.playDest = null;
    this.playAudioEl = null;
    this.useAudioEl = false;
    this.analyser = null;
    this.rate = 24000;
    this.inputRate = 24000;
    this.frameSamples = 3200;
    this.bufferedMs = 0;
    this.hasBufferReport = false;
    this.underruns = 0;
    this.drops = 0;
    this.compressedMs = 0;
    this.sent = 0;
    this.answered = 0;
    this.lastTxTime = 0;
    this.lastRxTime = 0;
    this.pendingText = '';
    this.closing = false;
    this.started = false;
    this.endedPromise = null;
    this.latestModelPeak = 0;
  }

  async open(options, sharedCtx = null, { useAudioEl = false } = {}) {
    this.inputRate = options.sample_rate || 24000;
    this.useAudioEl = Boolean(useAudioEl);
    this.playCtx = sharedCtx || new AudioContext();
    this.ownsCtx = !sharedCtx;
    if (this.playCtx.state === 'suspended') {
      await this.playCtx.resume();
    }
    if (!this.playCtx._haruPlaybackLoaded) {
      await this.playCtx.audioWorklet.addModule(`/haru/playback-worklet.js?v=${ASSET_VER}`);
      this.playCtx._haruPlaybackLoaded = true;
    }
    this.playNode = new AudioWorkletNode(this.playCtx, 'haru-playback', {
      numberOfInputs: 0,
      numberOfOutputs: 1,
      outputChannelCount: [1],
    });
    this.playNode.port.onmessage = (ev) => {
      if (typeof ev.data?.bufferedMs === 'number') {
        this.hasBufferReport = true;
        this.bufferedMs = ev.data.bufferedMs;
        this.underruns = ev.data.underruns || 0;
        this.drops = ev.data.drops || 0;
        this.compressedMs = ev.data.compressedMs || 0;
        this.onStats?.();
      }
    };
    this.analyser = this.playCtx.createAnalyser();
    this.analyser.fftSize = 2048;
    this.playNode.connect(this.analyser);
    // Route speaker playback through an <audio> element via MediaStreamAudioDestinationNode
    // so Chrome's WebRTC AEC sees Haru's voice as the echo-cancellation reference!
    if (this.useAudioEl && typeof this.playCtx.createMediaStreamDestination === 'function') {
      this.playDest = this.playCtx.createMediaStreamDestination();
      this.analyser.connect(this.playDest);
      const el = new Audio();
      el.autoplay = true;
      el.playsInline = true;
      el.srcObject = this.playDest.stream;
      this.playAudioEl = el;
      el.play().catch(() => {
        try { this.analyser?.connect(this.playCtx.destination); } catch {}
      });
    } else {
      this.analyser.connect(this.playCtx.destination);
    }

    const scheme = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const ws = new WebSocket(`${scheme}//${location.host}/v1/dialogue`);
    ws.binaryType = 'arraybuffer';
    this.ws = ws;

    let opened = false;
    return new Promise((resolve, reject) => {
      this.endedPromise = { resolve: () => {}, reject };
      ws.addEventListener('open', () => {
        opened = true;
        ws.send(JSON.stringify({ type: 'start', ...options }));
      });
      ws.addEventListener('message', (ev) => {
        if (typeof ev.data !== 'string') {
          this.#scheduleAudio(pcm16ToFloat(ev.data));
          return;
        }
        const msg = JSON.parse(ev.data);
        if (msg.type === 'started') {
          this.rate = msg.sample_rate;
          this.frameSamples = msg.frame_samples;
          this.started = true;
          resolve(msg);
        } else if (msg.type === 'text') {
          this.pendingText += msg.text;
        } else if (msg.type === 'end') {
          this.closing = true;
          this.endedPromise.resolve(msg);
        } else if (msg.type === 'error') {
          this.#fail(new Error(msg.error?.message || 'Dialogue error'));
        }
      });
      ws.addEventListener('close', () => {
        if (this.closing) return;
        this.#fail(new Error(opened
          ? 'サーバーとの接続が切れました（別タブで通話が開始されたか、サーバーが再起動された可能性があります）。'
          : 'サーバーに接続できませんでした。少し待ってからもう一度試してね。'));
      });
    });
  }

  push(samples) {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN || samples.length === 0) return;
    this.sent += samples.length;
    this.lastTxTime = nowSec();
    const sentSec = this.sent / this.inputRate;
    const answeredSec = Math.max(0, this.answered - 1) * (this.frameSamples / this.rate);
    const behind = Math.max(0, sentSec - answeredSec) + this.bufferedMs / 1000;
    if (behind > 3.5) {
      this.#fail(new Error(`処理が ${behind.toFixed(1)} 秒遅れたため通話を中断しました（Turbo モードを試してみてね）。`));
      return;
    }
    this.ws.send(floatToPcm16(samples));
    this.onStats?.();
  }

  async hangUp() {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      this.#release();
      return;
    }
    const done = new Promise((resolve, reject) => {
      this.endedPromise = { resolve, reject };
    });
    this.ws.send(JSON.stringify({ type: 'hang_up' }));
    await Promise.race([done, new Promise((r) => setTimeout(r, 2500))]);
    this.closing = true;
    this.#release();
  }

  abort() {
    this.closing = true;
    this.endedPromise?.reject(new DOMException('Stopped', 'AbortError'));
    this.#release();
  }

  #scheduleAudio(samples) {
    this.answered++;
    this.lastRxTime = nowSec();
    const audio = this.playCtx.sampleRate === this.rate
      ? samples
      : resampleLinear(samples, this.rate, this.playCtx.sampleRate);
    this.playNode?.port.postMessage(audio);

    const peak = chunkPeak(samples);
    this.latestModelPeak = peak;
    const text = this.pendingText;
    this.pendingText = '';
    const pageTime = nowSec() + this.bufferedMs / 1000;
    this.onModelFrame(samples, pageTime, text, peak);
    this.onStats?.();
  }

  #fail(err) {
    if (this.closing) return;
    this.closing = true;
    this.#release();
    this.endedPromise?.reject(err);
    if (this.started) this.onError?.(err);
  }

  #release() {
    try { this.ws?.close(); } catch {}
    this.ws = null;
    try { this.playNode?.disconnect(); } catch {}
    this.playNode = null;
    try { this.playDest?.disconnect(); } catch {}
    this.playDest = null;
    if (this.playAudioEl) {
      try {
        this.playAudioEl.pause();
        this.playAudioEl.srcObject = null;
      } catch {}
      this.playAudioEl = null;
    }
    try { this.analyser?.disconnect(); } catch {}
    this.analyser = null;
    if (this.ownsCtx && this.playCtx) {
      try { this.playCtx.close(); } catch {}
    }
    this.playCtx = null;
  }
}

// ---- App Controller ----

const state = {
  heldModel: null,
  calling: false,
  starting: false,
  audioCtx: null,
  mic: null,
  session: null,
  micTest: { active: false, mic: null },
  savedVoice: '',
  savedDeviceId: '',
  activePreset: 'haru-ja',
  tickId: 0,
  timerId: 0,
  callStartTime: 0,
  transcriptText: '',
  recUser: [],
  recUserRate: 24000,
  recModel: [],
  recBlobUrl: '',
  history: new WaveHistory(),
  blobs: { brand: new BlobState(), user: new BlobState(), model: new BlobState() },
  voiceRec: { mic: null, recording: false, wavBlob: null, previewUrl: '' },
};

function closeSharedAudioCtx() {
  if (state.audioCtx) {
    const ctx = state.audioCtx;
    state.audioCtx = null;
    try { ctx.close().catch(() => {}); } catch {}
  }
}

const PREF_IDS = [
  'card-name',
  'card-other-name',
  'card-language',
  'card-gender',
  'card-backchannel',
  'card-persona',
  'card-relationship',
  'card-situation',
  'opt-guidance',
  'opt-eop-bias',
  'opt-temperature',
  'opt-top-p',
  'opt-max-seconds',
  'audio-env-mode',
  'mic-device-select',
  'voice-select',
];

function savePrefs() {
  try {
    const data = {
      activePreset: state.activePreset,
      'opt-speak-first': $('opt-speak-first').checked,
      'opt-mic-leveler': $('opt-mic-leveler').checked,
    };
    for (const id of PREF_IDS) {
      const el = $(id);
      if (el) data[id] = el.value;
    }
    localStorage.setItem(STORAGE_KEY, JSON.stringify(data));
  } catch {}
}

function loadPrefs() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return;
    const data = JSON.parse(raw);
    if (!data || typeof data !== 'object') return;
    if (data.activePreset && PRESETS[data.activePreset]) {
      state.activePreset = data.activePreset;
      document.querySelectorAll('[data-preset]').forEach((b) => {
        b.classList.toggle('active', b.dataset.preset === data.activePreset);
      });
    }
    for (const id of PREF_IDS) {
      if (typeof data[id] !== 'string') continue;
      if (id === 'voice-select') {
        state.savedVoice = data[id];
        continue;
      }
      if (id === 'mic-device-select') {
        state.savedDeviceId = data[id];
        continue;
      }
      const el = $(id);
      if (el) el.value = data[id];
    }
    if (typeof data['opt-speak-first'] === 'boolean') {
      $('opt-speak-first').checked = data['opt-speak-first'];
    }
    if (typeof data['opt-mic-leveler'] === 'boolean') {
      $('opt-mic-leveler').checked = data['opt-mic-leveler'];
    }
    // Clamp guidance to valid model range [1.0, 2.0]
    const g = Math.min(2.0, Math.max(1.0, parseFloat($('opt-guidance').value) || 1.5));
    $('opt-guidance').value = String(g);
    $('val-guidance').textContent = g.toFixed(1);
    $('val-eop-bias').textContent = parseFloat($('opt-eop-bias').value).toFixed(1);
    $('val-temperature').textContent = parseFloat($('opt-temperature').value).toFixed(2);
    $('val-top-p').textContent = parseFloat($('opt-top-p').value).toFixed(2);
  } catch {}
}

async function refreshMicDevices() {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const inputs = devices.filter((d) => d.kind === 'audioinput');
    const select = $('mic-device-select');
    const prev = select.value || state.savedDeviceId;
    select.innerHTML = '';
    const def = document.createElement('option');
    def.value = '';
    def.textContent = 'システム既定のマイク';
    select.appendChild(def);
    let idx = 1;
    for (const d of inputs) {
      if (!d.deviceId || d.deviceId === 'default') continue;
      const opt = document.createElement('option');
      opt.value = d.deviceId;
      opt.textContent = d.label || `マイク ${idx++}`;
      select.appendChild(opt);
    }
    if (prev && [...select.options].some((o) => o.value === prev)) {
      select.value = prev;
    }
  } catch {}
}

async function stopMicTest() {
  if (!state.micTest.active) return;
  state.micTest.active = false;
  const mic = state.micTest.mic;
  state.micTest.mic = null;
  await mic?.stop().catch(() => {});
  const btn = $('mic-test-btn');
  if (btn) {
    btn.setAttribute('aria-pressed', 'false');
    btn.textContent = 'マイクテスト';
  }
  const fill = $('mic-test-meter');
  if (fill) fill.style.width = '0%';
  const status = $('mic-test-status');
  if (status) status.textContent = 'テストを押すとマイクの入力音量を確認できるよ';
}

async function toggleMicTest() {
  if (state.calling || state.starting) return;
  if (state.micTest.active) {
    await stopMicTest();
    return;
  }
  showAlert('');
  const btn = $('mic-test-btn');
  const status = $('mic-test-status');
  const ctx = new AudioContext();
  ctx.resume().catch(() => {});
  const mic = new MicStream(24000, {
    ctx,
    deviceId: $('mic-device-select').value,
    envMode: $('audio-env-mode').value,
    enableLeveler: $('opt-mic-leveler').checked,
    emitSize: 1600,
  });
  mic.ownsCtx = true;
  state.micTest.active = true;
  state.micTest.mic = mic;
  btn.setAttribute('aria-pressed', 'true');
  btn.textContent = 'テスト停止';
  status.textContent = 'マイクを準備中…';
  try {
    await mic.start();
    if (!state.micTest.active) {
      await mic.stop().catch(() => {});
      return;
    }
    status.textContent = 'マイクに向かって少し話してみてね…';
    refreshMicDevices();
  } catch (e) {
    await stopMicTest();
    status.textContent = 'マイクを開始できなかったよ（権限を確認してね）';
    showAlert(e?.name === 'NotAllowedError'
      ? 'ブラウザでマイクの使用が許可されませんでした。アドレスバーの権限設定を確認してね。'
      : (e?.message || String(e)));
  }
}

function updateIoHealth() {
  const s = state.session;
  const m = state.mic;
  const now = nowSec();
  const frameSec = (s && s.rate > 0) ? ((s.frameSamples || 3200) / s.rate) : (3200 / 24000);
  const txFrames = s ? Math.floor(((s.sent || 0) / (s.inputRate || 24000)) / frameSec) : 0;
  const rxFrames = s ? (s.answered || 0) : 0;
  $('tx-frames').textContent = String(txFrames);
  $('rx-frames').textContent = String(rxFrames);
  $('mic-db').textContent = m && !m.muted ? `${Math.round(m.latestDbfs)}` : '--';
  $('play-buf-ms').textContent = s && s.hasBufferReport ? String(Math.round(s.bufferedMs)) : '--';
  $('tx-dot').classList.toggle('active', Boolean(s && now - s.lastTxTime < 0.45));
  $('rx-dot').classList.toggle('active', Boolean(s && now - s.lastRxTime < 0.45));

  const wsolaChip = $('wsola-chip');
  if (s && s.compressedMs >= 5) {
    wsolaChip.hidden = false;
    $('wsola-ms').textContent = String(Math.round(s.compressedMs));
  } else {
    wsolaChip.hidden = true;
  }

  const warnChip = $('mic-warn-chip');
  const silentLong = Boolean(
    state.calling && m && !m.muted &&
    (now - state.callStartTime > 5.0) &&
    (now - m.lastLoudTime > 5.0)
  );
  warnChip.hidden = !silentLong;
}

function showAlert(msg) {
  const el = $('alert-banner');
  if (!msg) {
    el.hidden = true;
    el.textContent = '';
  } else {
    el.textContent = msg;
    el.hidden = false;
  }
}

function applyPreset(key, persist = true) {
  const p = PRESETS[key];
  if (!p) return;
  state.activePreset = key;
  $('card-name').value = p.name;
  $('card-other-name').value = p.other_name;
  $('card-language').value = p.language;
  $('card-gender').value = p.gender;
  $('card-backchannel').value = p.backchannel;
  $('card-persona').value = p.persona;
  $('card-relationship').value = p.relationship;
  $('card-situation').value = p.situation;
  $('opt-speak-first').checked = p.speak_first;
  document.querySelectorAll('[data-preset]').forEach((b) => {
    b.classList.toggle('active', b.dataset.preset === key);
  });
  if (persist) savePrefs();
}

function gatherOptions() {
  const opts = {
    language: $('card-language').value,
    name: $('card-name').value.trim(),
    other_name: $('card-other-name').value.trim(),
    gender: $('card-gender').value,
    backchannel: $('card-backchannel').value,
    persona: $('card-persona').value.trim(),
    relationship: $('card-relationship').value.trim(),
    situation: $('card-situation').value.trim(),
    speak_first: $('opt-speak-first').checked,
    guidance_scale: Math.min(2.0, Math.max(1.0, parseFloat($('opt-guidance').value) || 1.5)),
    eop_bias: parseFloat($('opt-eop-bias').value),
    temperature: parseFloat($('opt-temperature').value),
    top_p: parseFloat($('opt-top-p').value),
    max_seconds: parseInt($('opt-max-seconds').value, 10) || 600,
    sample_rate: state.heldModel?.model?.sample_rate || 24000,
  };
  const voice = $('voice-select').value;
  if (voice) opts.voice = voice;
  // Remove empty optional string fields so server defaults apply cleanly
  for (const k of ['name', 'other_name', 'gender', 'backchannel', 'persona', 'relationship', 'situation']) {
    if (opts[k] === '') delete opts[k];
  }
  return opts;
}

function populateVoices(held) {
  const select = $('voice-select');
  const prev = select.value || state.savedVoice;
  select.innerHTML = '';
  const def = document.createElement('option');
  def.value = '';
  def.textContent = 'モデル既定の声（リファレンスなし）';
  select.appendChild(def);
  const voices = held?.model?.voices || [];
  for (const v of voices) {
    const opt = document.createElement('option');
    opt.value = v.name || v;
    opt.textContent = v.name || v;
    select.appendChild(opt);
  }
  if (prev && [...select.options].some((o) => o.value === prev)) {
    select.value = prev;
  }
}

async function fetchModels() {
  try {
    const res = await fetch('/speech/models');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    state.heldModel = data.dialogue?.held || null;
    if (state.heldModel) {
      $('server-status-tag').textContent = 'モデル準備完了';
      $('server-status-tag').classList.remove('err');
      $('start-call-btn').disabled = false;
      $('model-badge').textContent = `${state.heldModel.model?.name || 'Haru-122B'} · Metal IQ2_S/IQ4_XS`;
      populateVoices(state.heldModel);
    } else {
      $('server-status-tag').textContent = 'モデル未ロード';
      $('server-status-tag').classList.add('err');
      $('start-call-btn').disabled = true;
    }
  } catch (e) {
    $('server-status-tag').textContent = 'サーバー未接続';
    $('server-status-tag').classList.add('err');
    $('start-call-btn').disabled = true;
  }
}

async function pollStats() {
  try {
    const res = await fetch('/v1/haru/stats', { cache: 'no-store' });
    if (!res.ok) return;
    const s = await res.json();
    if (!s.active) return;

    const ms = s.frame > 0 ? s.total_ms : 0;
    const isFull = s.total_experts > 0 && s.resident_slots >= s.total_experts;
    $('hud-ms').textContent = s.frame > 0 ? `${ms.toFixed(1)} ms` : 'ready';
    $('hud-cov').textContent = isFull ? '100%' : (s.frame > 0 ? `${s.weight_cov_pct.toFixed(1)}%` : '--%');
    $('hud-hit').textContent = s.frame > 0
      ? (isFull ? (s.hit_pct > 0 ? `(NVFP4 ${s.hit_pct.toFixed(0)}%)` : '(Q2_K 100%)') : `(hit ${s.hit_pct.toFixed(0)}%)`)
      : (isFull ? '(全常駐)' : '');

    const dot = $('hud-dot');
    dot.classList.remove('ok', 'warn', 'slow');
    if (s.frame === 0 || ms <= 105) dot.classList.add('ok');
    else if (ms <= 133) dot.classList.add('warn');
    else dot.classList.add('slow');

    document.querySelectorAll('.mode-btn').forEach((btn) => {
      btn.setAttribute('aria-pressed', String(btn.dataset.mode === s.mode));
      if (!s.turbo_capable && btn.dataset.mode !== 'exact') btn.disabled = true;
    });

    $('info-arena').textContent = `${s.arena_gb.toFixed(1)} GiB (${isFull ? 'Dual-Tier 100%' : 'Unified Metal'})`;
    const pct = s.total_experts > 0 ? Math.round((100 * s.resident_slots) / s.total_experts) : 0;
    $('info-experts').textContent = `${s.resident_slots.toLocaleString()} / ${s.total_experts.toLocaleString()} (${pct}%)`;
    $('info-mode').textContent = isFull && s.mode !== 'exact' ? 'DUAL-100%' : s.mode.toUpperCase();
    $('info-last-frame').textContent = s.frame > 0
      ? `f=${s.frame} · ${ms.toFixed(1)}ms · cov ${s.weight_cov_pct.toFixed(1)}%`
      : (isFull ? '全エキスパート100%常駐・待機中' : 'ウォーム完了・待機中');

    // Call stage budget bar
    const fill = $('budget-fill');
    const ratio = Math.min(100, (ms / 133.33) * 100);
    fill.style.width = `${s.frame > 0 ? ratio.toFixed(1) : 0}%`;
    fill.classList.remove('warn', 'slow');
    if (ms > 133.3) fill.classList.add('slow');
    else if (ms > 105) fill.classList.add('warn');
    $('budget-detail').textContent = s.frame > 0
      ? (isFull
          ? `${ms.toFixed(1)} ms / 133.3 ms (GPU ${s.gpu_ms.toFixed(1)}ms · 0%欠損 · ${s.hit_pct > 0 ? `NVFP4 ${s.hit_pct.toFixed(0)}% + Q2_K` : '全12,288 Q2_K'})`
          : `${ms.toFixed(1)} ms / 133.3 ms (GPU ${s.gpu_ms.toFixed(1)}ms · Heal ${s.io_ms.toFixed(1)}ms) · 重みカバー率 ${s.weight_cov_pct.toFixed(1)}%`)
      : `133.3 ms 予算 · 常駐 ${s.resident_slots.toLocaleString()} experts`;
  } catch {}
}

async function switchMode(mode) {
  try {
    const res = await fetch('/v1/haru/mode', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      showAlert(err.error?.message || `モード切替に失敗しました (${mode})`);
      return;
    }
    showAlert('');
    await pollStats();
  } catch (e) {
    showAlert(e.message);
  }
}

// ---- Call Lifecycle ----

async function startCall(preCreatedCtx = null) {
  if (state.calling || state.starting || !state.heldModel) {
    if (preCreatedCtx) try { preCreatedCtx.close().catch(() => {}); } catch {}
    return;
  }
  showAlert('');
  // Create ONE single native AudioContext synchronously inside user click gesture!
  const audioCtx = preCreatedCtx || new AudioContext();
  audioCtx.resume().catch(() => {});
  closeSharedAudioCtx();
  state.audioCtx = audioCtx;

  state.starting = true;
  state.transcriptText = '';
  state.recUser = [];
  state.recModel = [];
  state.history.reset();
  if (state.recBlobUrl) {
    URL.revokeObjectURL(state.recBlobUrl);
    state.recBlobUrl = '';
  }
  $('recording-bar').hidden = true;
  $('back-setup-btn').hidden = true;
  $('hangup-btn').hidden = false;
  $('mute-btn').hidden = false;
  $('mute-btn').setAttribute('aria-pressed', 'false');
  $('mute-label').textContent = 'マイク ON';
  $('transcript-body').innerHTML = '<p class="transcript-placeholder">接続中… プロンプトを読み込んでいるよ</p>';
  $('tx-frames').textContent = '0';
  $('rx-frames').textContent = '0';
  $('play-buf-ms').textContent = '--';
  $('tx-dot').classList.remove('active');
  $('rx-dot').classList.remove('active');
  $('wsola-chip').hidden = true;
  $('mic-warn-chip').hidden = true;

  await stopMicTest();

  const opts = gatherOptions();
  savePrefs();
  $('lane-user-name').textContent = opts.other_name || 'あなた';
  $('lane-model-name').textContent = opts.name || 'ハル';
  $('setup-view').hidden = true;
  $('call-view').hidden = false;
  $('call-live-dot').classList.remove('active');
  $('call-status-text').textContent = '接続・プロンプト準備中…';
  $('call-timer').textContent = '00:00';
  document.title = `通話準備中 · ${opts.name || 'Haru'}`;

  // Stream raw native AudioContext sampleRate (e.g. 48kHz / 44.1kHz) so speech.cpp's KaiserBest ResampleStream resamples with zero aliasing!
  const envMode = $('audio-env-mode').value;
  const mic = new MicStream(0, {
    ctx: audioCtx,
    deviceId: $('mic-device-select').value,
    envMode,
    enableLeveler: $('opt-mic-leveler').checked,
  });
  const session = new HaruDialogueSession({
    onModelFrame: (samples, pageTime, text, peak) => {
      state.recModel.push(samples);
      state.history.add(1, pageTime, peak);
      if (text) appendTranscript(text);
    },
    onStats: () => {
      updateIoHealth();
    },
    onError: (err) => {
      state.mic?.stop().catch(() => {});
      state.mic = null;
      state.session = null;
      closeSharedAudioCtx();
      finishCallUI('エラーで終了');
      showAlert(err.message);
    },
  });
  state.mic = mic;
  state.session = session;

  // 1. Acquire microphone FIRST so permission dialogs never hold the server's dialogue slot open!
  $('call-status-text').textContent = 'マイクを準備中…';
  try {
    await mic.start();
    refreshMicDevices();
  } catch (reason) {
    state.starting = false;
    await mic.stop().catch(() => {});
    closeSharedAudioCtx();
    state.mic = null;
    state.session = null;
    const msg = reason?.name === 'NotAllowedError'
      ? 'ブラウザでマイクの使用が許可されませんでした。アドレスバーの権限設定を確認してね。'
      : (reason?.message || String(reason));
    $('call-view').hidden = true;
    $('setup-view').hidden = false;
    document.title = 'Haru 122B Live Call · Apple Silicon Metal';
    showAlert(msg);
    return;
  }
  if (!state.starting) {
    await mic.stop().catch(() => {});
    closeSharedAudioCtx();
    state.mic = null;
    state.session = null;
    return;
  }

  // 2. Connect WebSocket using the SAME native AudioContext (auto-takeover on server if an old tab lingered)
  opts.sample_rate = mic.sampleRate || audioCtx.sampleRate || 24000;
  state.recUserRate = opts.sample_rate;
  $('call-status-text').textContent = 'Haru と接続中…';
  try {
    await session.open(opts, audioCtx, { useAudioEl: envMode === 'speaker' });
  } catch (reason) {
    state.starting = false;
    await mic.stop().catch(() => {});
    session.abort();
    closeSharedAudioCtx();
    state.mic = null;
    state.session = null;
    $('call-view').hidden = true;
    $('setup-view').hidden = false;
    document.title = 'Haru 122B Live Call · Apple Silicon Metal';
    showAlert(reason?.message || String(reason));
    return;
  }
  if (!state.starting) {
    await mic.stop().catch(() => {});
    session.abort();
    closeSharedAudioCtx();
    state.mic = null;
    state.session = null;
    return;
  }

  // Discard audio captured while prompt was prefilling, then stream directly from AudioWorklet (zero timer jitter!)
  state.starting = false;
  state.calling = true;
  state.callStartTime = nowSec();
  $('call-live-dot').classList.add('active');
  $('call-status-text').textContent = '通話中（フルデュプレックス）';
  $('transcript-body').innerHTML = '';
  document.title = `通話中 · ${opts.name || 'Haru'}`;
  updateIoHealth();

  mic.beginStreaming((samples) => {
    if (!state.calling || !state.session) return;
    state.recUser.push(samples);
    state.history.add(0, nowSec(), chunkPeak(samples));
    state.session.push(samples);
  });

  state.timerId = setInterval(() => {
    if (!state.calling) return;
    $('call-timer').textContent = formatClock(nowSec() - state.callStartTime);
    updateIoHealth();
  }, 500);
}

async function restartCall() {
  // Create fresh AudioContext synchronously inside user click gesture before awaiting cleanup
  const freshCtx = new AudioContext();
  freshCtx.resume().catch(() => {});
  if (state.starting) {
    state.starting = false;
    await state.mic?.stop().catch(() => {});
    state.session?.abort();
    closeSharedAudioCtx();
    state.mic = null;
    state.session = null;
  } else if (state.calling) {
    clearInterval(state.tickId);
    clearInterval(state.timerId);
    state.calling = false;
    await state.mic?.stop().catch(() => {});
    await state.session?.hangUp().catch(() => {});
    closeSharedAudioCtx();
    state.mic = null;
    state.session = null;
  }
  await new Promise((r) => setTimeout(r, 120));
  await startCall(freshCtx);
}

function appendTranscript(chunk) {
  const body = $('transcript-body');
  if (state.transcriptText === '') body.innerHTML = '';
  state.transcriptText += chunk;
  body.textContent = state.transcriptText;
  body.scrollTop = body.scrollHeight;
}

async function hangUpCall() {
  if (state.starting) {
    state.starting = false;
    await state.mic?.stop().catch(() => {});
    state.session?.abort();
    closeSharedAudioCtx();
    state.mic = null;
    state.session = null;
    $('call-view').hidden = true;
    $('setup-view').hidden = false;
    document.title = 'Haru 122B Live Call · Apple Silicon Metal';
    return;
  }
  if (!state.calling) return;
  $('call-status-text').textContent = '通話終了中…';
  clearInterval(state.tickId);
  clearInterval(state.timerId);
  state.calling = false;
  const rest = await state.mic?.stop().catch(() => new Float32Array(0));
  if (rest && rest.length > 0) {
    state.recUser.push(rest);
    state.session?.push(rest);
  }
  await state.session?.hangUp().catch(() => {});
  closeSharedAudioCtx();
  state.mic = null;
  state.session = null;
  finishCallUI('通話終了');
}

function finishCallUI(label) {
  clearInterval(state.tickId);
  clearInterval(state.timerId);
  state.calling = false;
  state.starting = false;
  $('call-live-dot').classList.remove('active');
  $('call-status-text').textContent = label;
  $('hangup-btn').hidden = true;
  $('mute-btn').hidden = true;
  $('back-setup-btn').hidden = false;
  document.title = 'Haru 122B Live Call · Apple Silicon Metal';

  if (state.recUser.length > 0 || state.recModel.length > 0) {
    const rate = state.heldModel?.model?.sample_rate || 24000;
    const rawUser = concatFloat32(state.recUser);
    const user24k = state.recUserRate === rate ? rawUser : resampleLinear(rawUser, state.recUserRate, rate);
    const blob = encodeWavBlob([user24k, concatFloat32(state.recModel)], rate);
    state.recBlobUrl = URL.createObjectURL(blob);
    $('download-wav-link').href = state.recBlobUrl;
    $('recording-bar').hidden = false;
  }
}

// ---- Custom Voice Registration Dialog ----

async function toggleVoiceRecording() {
  const vr = state.voiceRec;
  if (!vr.recording) {
    $('voice-error').hidden = true;
    try {
      const ctx = new AudioContext();
      ctx.resume().catch(() => {});
      vr.mic = new MicStream(24000, { ctx, deviceId: $('mic-device-select').value });
      vr.mic.ownsCtx = true;
      await vr.mic.start();
      vr.recording = true;
      vr.wavBlob = null;
      $('voice-rec-btn').textContent = '■ 録音停止';
      $('voice-rec-status').textContent = '録音中… 5〜15秒ほど自然に話してね';
    } catch (e) {
      $('voice-error').textContent = 'マイク録音を開始できませんでした: ' + e.message;
      $('voice-error').hidden = false;
    }
  } else {
    vr.recording = false;
    const pcm = await vr.mic.stop();
    vr.mic = null;
    $('voice-rec-btn').textContent = '● 録音し直す';
    const dur = pcm.length / 24000;
    if (dur < 1.0) {
      $('voice-rec-status').textContent = '短すぎたよ（3秒以上がおすすめ）';
      return;
    }
    vr.wavBlob = encodeWavBlob([pcm], 24000);
    if (vr.previewUrl) URL.revokeObjectURL(vr.previewUrl);
    vr.previewUrl = URL.createObjectURL(vr.wavBlob);
    const audio = $('voice-preview');
    audio.src = vr.previewUrl;
    audio.hidden = false;
    $('voice-rec-status').textContent = `${dur.toFixed(1)} 秒 録音完了`;
  }
}

async function saveVoice() {
  const errEl = $('voice-error');
  errEl.hidden = true;
  const name = $('voice-name-input').value.trim();
  const file = $('voice-file-input').files?.[0] || state.voiceRec.wavBlob;
  if (!name) {
    errEl.textContent = '声の名前を入力してね。';
    errEl.hidden = false;
    return;
  }
  if (!file) {
    errEl.textContent = 'WAV ファイルを選ぶか、マイクで録音してね。';
    errEl.hidden = false;
    return;
  }
  const btn = $('save-voice-btn');
  btn.disabled = true;
  btn.textContent = '登録中…';
  try {
    const fd = new FormData();
    fd.append('task', 'dialogue');
    fd.append('name', name);
    fd.append('file', file, `${name}.wav`);
    const res = await fetch('/speech/voices', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error?.message || `HTTP ${res.status}`);
    state.heldModel = data.held;
    populateVoices(data.held);
    $('voice-select').value = name;
    $('voice-dialog').close();
  } catch (e) {
    errEl.textContent = e.message;
    errEl.hidden = false;
  } finally {
    btn.disabled = false;
    btn.textContent = 'この声を登録する';
  }
}

// ---- Animation Loop (Orbs & Dual WaveLanes) ----

function startRenderLoop() {
  const brandCanvas = $('brand-orb');
  const userOrbCanvas = $('user-orb');
  const modelOrbCanvas = $('model-orb');
  const userLaneCanvas = $('user-lane');
  const modelLaneCanvas = $('model-lane');

  const tick = () => {
    requestAnimationFrame(tick);
    const t = nowSec();
    const reduced = prefersReducedMotion();
    const dotColor = getComputedStyle(document.documentElement).getPropertyValue('--line').trim() || '#d2d2d7';

    const brand = prepCanvas(brandCanvas);
    if (brand) {
      drawBlob(brand.ctx, 0, 0, brand.width, brand.height, 0, t, state.blobs.brand, Palette.model, reduced);
    }

    if (state.micTest.active && state.micTest.mic) {
      const testPeak = state.micTest.mic.latestPeak;
      state.micTest.mic.latestPeak *= 0.86;
      const pct = Math.min(100, Math.round(normalizedLevel(testPeak) * 100));
      const fill = $('mic-test-meter');
      if (fill) fill.style.width = `${pct}%`;
      if (state.micTest.mic.hasHeardSignal) {
        const status = $('mic-test-status');
        const db = Math.round(state.micTest.mic.latestDbfs);
        if (status) {
          const quality = db >= -30 ? 'ちょうどいい音量だよ！' : '少し小さめ（自動補正で持ち上げ中）';
          status.textContent = `入力 ${db} dBFS · ${quality}`;
        }
      }
    }

    if (!$('call-view').hidden) {
      const userPeak = state.mic ? state.mic.latestPeak : 0;
      const modelPeak = state.session ? state.session.latestModelPeak : 0;
      if (state.mic) state.mic.latestPeak *= 0.88;
      if (state.session) state.session.latestModelPeak *= 0.88;

      const uOrb = prepCanvas(userOrbCanvas);
      if (uOrb) drawBlob(uOrb.ctx, 0, 0, uOrb.width, uOrb.height, normalizedLevel(userPeak), t, state.blobs.user, Palette.user, reduced);

      const mOrb = prepCanvas(modelOrbCanvas);
      if (mOrb) drawBlob(mOrb.ctx, 0, 0, mOrb.width, mOrb.height, normalizedLevel(modelPeak), t, state.blobs.model, Palette.model, reduced);

      const uLane = prepCanvas(userLaneCanvas);
      if (uLane) drawLane(uLane.ctx, uLane.width, uLane.height, state.history, 0, t, Palette.userBars, dotColor);

      const mLane = prepCanvas(modelLaneCanvas);
      if (mLane) drawLane(mLane.ctx, mLane.width, mLane.height, state.history, 1, t, Palette.modelBars, dotColor);
    }
  };
  requestAnimationFrame(tick);
}

// ---- Safari Fallback for <dialog closedby="any"> (Modern Web Guidance) ----

function installClosedByFallback() {
  if ('closedBy' in HTMLDialogElement.prototype) return;
  const outside = (e, dialog) => {
    const r = dialog.getBoundingClientRect();
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  };
  for (const dialog of document.querySelectorAll('dialog[closedby="any"]')) {
    let pressedOutside = false;
    dialog.addEventListener('pointerdown', (e) => { pressedOutside = outside(e, dialog); });
    dialog.addEventListener('pointerup', (e) => { if (pressedOutside && outside(e, dialog)) dialog.close(); });
  }
}

// ---- Init ----

function init() {
  installClosedByFallback();
  applyPreset('haru-ja', false);
  loadPrefs();
  {
    const isHeadset = $('audio-env-mode').value === 'headset';
    $('headphone-tip').textContent = isHeadset
      ? '🎧 ヘッドホン高精細モード（生音声・エコー除去OFF）'
      : '🔊 スピーカーモード（Chrome エコー除去強化中）';
  }

  document.querySelectorAll('[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => applyPreset(btn.dataset.preset, true));
  });

  document.querySelectorAll('.mode-btn').forEach((btn) => {
    btn.addEventListener('click', () => switchMode(btn.dataset.mode));
  });

  $('start-call-btn').addEventListener('click', () => startCall());
  $('restart-call-btn').addEventListener('click', () => restartCall());
  $('hangup-btn').addEventListener('click', hangUpCall);
  $('back-setup-btn').addEventListener('click', () => {
    $('call-view').hidden = true;
    $('setup-view').hidden = false;
  });

  $('mic-test-btn').addEventListener('click', toggleMicTest);
  $('mic-device-select').addEventListener('change', async () => {
    state.savedDeviceId = $('mic-device-select').value;
    savePrefs();
    if (state.micTest.active) {
      await stopMicTest();
      await toggleMicTest();
    }
  });
  navigator.mediaDevices?.addEventListener?.('devicechange', refreshMicDevices);

  for (const id of PREF_IDS) {
    if (id === 'mic-device-select') continue;
    const el = $(id);
    if (!el) continue;
    el.addEventListener('change', () => {
      if (id === 'voice-select') state.savedVoice = el.value;
      savePrefs();
    });
  }
  $('opt-speak-first').addEventListener('change', savePrefs);
  $('opt-mic-leveler').addEventListener('change', async () => {
    savePrefs();
    if (state.micTest.active) {
      await stopMicTest();
      await toggleMicTest();
    }
  });
  $('audio-env-mode').addEventListener('change', async () => {
    savePrefs();
    const isHeadset = $('audio-env-mode').value === 'headset';
    $('headphone-tip').textContent = isHeadset
      ? '🎧 ヘッドホン高精細モード（生音声・エコー除去OFF）'
      : '🔊 スピーカーモード（Chrome エコー除去強化中）';
    if (state.micTest.active) {
      await stopMicTest();
      await toggleMicTest();
    }
  });

  $('mute-btn').addEventListener('click', () => {
    if (!state.mic) return;
    state.mic.muted = !state.mic.muted;
    $('mute-btn').setAttribute('aria-pressed', String(state.mic.muted));
    $('mute-label').textContent = state.mic.muted ? 'ミュート中' : 'マイク ON';
    updateIoHealth();
  });

  $('copy-transcript-btn').addEventListener('click', async () => {
    if (!state.transcriptText) return;
    await navigator.clipboard.writeText(state.transcriptText).catch(() => {});
    const btn = $('copy-transcript-btn');
    btn.textContent = 'コピー済み';
    setTimeout(() => { btn.textContent = 'コピー'; }, 1400);
  });

  // Range sliders live output
  const bindRange = (id, outId, digits) => {
    const inp = $(id);
    const out = $(outId);
    inp.addEventListener('input', () => {
      out.textContent = parseFloat(inp.value).toFixed(digits);
      savePrefs();
    });
  };
  bindRange('opt-guidance', 'val-guidance', 1);
  bindRange('opt-eop-bias', 'val-eop-bias', 1);
  bindRange('opt-temperature', 'val-temperature', 2);
  bindRange('opt-top-p', 'val-top-p', 2);

  // Settings modal
  const settingsDialog = $('settings-dialog');
  $('open-settings-btn').addEventListener('click', () => settingsDialog.showModal());
  $('close-settings-btn').addEventListener('click', () => settingsDialog.close());
  settingsDialog.addEventListener('close', () => { settingsDialog.returnValue = ''; });

  // Voice modal
  const voiceDialog = $('voice-dialog');
  $('open-voice-btn').addEventListener('click', () => voiceDialog.showModal());
  $('close-voice-btn').addEventListener('click', () => voiceDialog.close());
  $('cancel-voice-btn').addEventListener('click', () => voiceDialog.close());
  voiceDialog.addEventListener('close', () => {
    voiceDialog.returnValue = '';
    if (state.voiceRec.recording) toggleVoiceRecording();
  });
  $('voice-rec-btn').addEventListener('click', toggleVoiceRecording);
  $('save-voice-btn').addEventListener('click', saveVoice);

  // Cleanly release server dialogue slot on page reload/close (beacon + abort)
  const cleanupOnExit = () => {
    if (state.calling || state.starting) {
      try { navigator.sendBeacon?.('/v1/dialogue/reset'); } catch {}
    }
    state.session?.abort();
    state.mic?.stop().catch(() => {});
    closeSharedAudioCtx();
    stopMicTest();
  };
  window.addEventListener('pagehide', cleanupOnExit);
  window.addEventListener('beforeunload', cleanupOnExit);

  refreshMicDevices();
  fetchModels();
  pollStats();
  setInterval(pollStats, 1200);
  startRenderLoop();
}

init();
