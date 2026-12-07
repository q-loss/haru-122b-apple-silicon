// Glitch-free, WSOLA-paced, sampleRate-aware playback AudioWorkletProcessor
// Combines official Haru's WSOLA pitch-preserving catch-up with low-latency local playout (~95 ms target).
// Uses AudioWorkletGlobalScope.sampleRate (handles 24 kHz, 44.1 kHz, 48 kHz identically).

function asSamples(ms) {
  return Math.round((ms * sampleRate) / 1000);
}

// Pitch-preserving WSOLA time compression (0..0.20) adapted from official Haru client
function wsolaCompress(x, rate, win, tol) {
  const n = x.length;
  const outLen = Math.round(n * (1 - rate));
  const hop = win >> 1;
  if (rate <= 0 || n < 4 * win || outLen <= win) {
    return x;
  }
  const speed = n / outLen;
  const out = new Float32Array(outLen + win);
  const wsum = new Float32Array(outLen + win);
  const w = new Float32Array(win);
  for (let i = 0; i < win; i++) {
    w[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / win);
  }
  for (let i = 0; i < win; i++) {
    const wi = i < hop ? 1 : w[i];
    out[i] += x[i] * wi;
    wsum[i] += wi;
  }
  let prev = 0;
  for (let k = 1; k * hop + hop <= outLen; k++) {
    const nominal = Math.round(k * hop * speed);
    const natural = prev + hop;
    const hi = Math.min(n - win, nominal + tol);
    const lo = Math.min(Math.max(0, nominal - tol), hi);
    let best = nominal >= lo && nominal <= hi ? nominal : lo;
    if (natural + win <= n) {
      let bestCorr = -Infinity;
      for (let c = lo; c <= hi; c++) {
        let corr = 0;
        for (let i = 0; i < win; i++) {
          corr += x[c + i] * x[natural + i];
        }
        if (corr > bestCorr) {
          bestCorr = corr;
          best = c;
        }
      }
    }
    for (let i = 0; i < win; i++) {
      out[k * hop + i] += x[best + i] * w[i];
      wsum[k * hop + i] += w[i];
    }
    prev = best;
  }
  const y = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    y[i] = wsum[i] > 1e-3 ? out[i] / wsum[i] : 0;
  }
  for (let i = 0; i < hop; i++) {
    const r = (i + 1) / hop;
    y[outLen - hop + i] = y[outLen - hop + i] * (1 - r) + x[n - hop + i] * r;
  }
  return y;
}

class HaruPlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.cap = Math.max(96000, asSamples(6000));
    this.ring = new Float32Array(this.cap);

    // Localhost low-latency targets (Haru emits 133.33 ms frames; with ~45-65 ms compute, 95 ms absorbs jitter!)
    this.initialTarget = asSamples(95);
    this.catchupTarget = asSamples(115);
    this.catchupDeadband = asSamples(20);
    this.catchupFastAbove = asSamples(150);
    this.catchupWin = Math.max(64, asSamples(10));
    this.catchupTol = Math.max(16, asSamples(2.5));
    this.minWindowSamples = asSamples(333);
    this.maxBuffered = asSamples(450);
    this.trimTarget = asSamples(180);
    this.reportEvery = Math.max(16, Math.round(asSamples(200) / 128));

    this.resetState();

    this.port.onmessage = (ev) => {
      const msg = ev.data;
      if (msg && msg.type === 'reset') {
        if (typeof msg.startMs === 'number' && msg.startMs >= 40) {
          this.initialTarget = asSamples(msg.startMs);
        }
        if (typeof msg.catchupTargetMs === 'number' && msg.catchupTargetMs >= 60) {
          this.catchupTarget = asSamples(msg.catchupTargetMs);
        }
        this.resetState();
        return;
      }
      if (msg instanceof Float32Array) {
        this.push(msg);
      }
    };
  }

  resetState() {
    this.readPos = 0;
    this.writePos = 0;
    this.buffered = 0;
    this.primed = false;
    this.firstOut = false;
    this.underruns = 0;
    this.drops = 0;
    this.compressedMs = 0;
    this.minQueueCur = Infinity;
    this.minQueuePrev = Infinity;
    this.minWindowLeft = this.minWindowSamples;
    this.reportTick = 0;
  }

  recentMinQueue() {
    return Math.min(this.minQueueCur, this.minQueuePrev);
  }

  push(rawSamples) {
    let samples = rawSamples;
    if (samples.length === 0) return;

    // Smooth WSOLA latency catch-up whenever steady queue sits above catchupTarget
    if (this.primed) {
      const minQ = this.recentMinQueue();
      if (Number.isFinite(minQ)) {
        const excess = minQ - this.catchupTarget;
        if (excess > this.catchupDeadband) {
          const cap = excess > this.catchupFastAbove ? 0.20 : 0.10;
          const rate = Math.min(cap, excess / samples.length);
          const shorter = wsolaCompress(samples, rate, this.catchupWin, this.catchupTol);
          if (shorter.length < samples.length) {
            this.compressedMs += ((samples.length - shorter.length) * 1000) / sampleRate;
            samples = shorter;
          }
        }
      }
    }

    const n = samples.length;
    // Emergency hard cap only if queue explodes past 450 ms (click-free 8 ms crossfade)
    if (this.buffered + n > this.maxBuffered) {
      const drop = (this.buffered + n) - this.trimTarget;
      if (drop > 0 && drop < this.buffered) {
        const xf = Math.min(asSamples(8), this.buffered - drop);
        for (let i = 0; i < xf; i++) {
          const oldIdx = (this.readPos + i) % this.cap;
          const newIdx = (this.readPos + drop + i) % this.cap;
          const t = i / xf;
          this.ring[newIdx] = this.ring[oldIdx] * (1 - t) + this.ring[newIdx] * t;
        }
        this.readPos = (this.readPos + drop) % this.cap;
        this.buffered -= drop;
        this.drops++;
      }
    }

    for (let i = 0; i < n; i++) {
      this.ring[this.writePos] = samples[i];
      this.writePos = (this.writePos + 1) % this.cap;
    }
    this.buffered = Math.min(this.cap, this.buffered + n);
    if (!this.primed && this.buffered >= this.initialTarget) {
      this.primed = true;
      this.firstOut = true;
    }
  }

  process(_inputs, outputs) {
    const out = outputs[0]?.[0];
    if (!out) return true;
    const n = out.length;

    if (!this.primed) {
      out.fill(0);
    } else if (this.buffered >= n) {
      // Track recent minimum queue depth for WSOLA catch-up
      if (this.buffered < this.minQueueCur) this.minQueueCur = this.buffered;
      this.minWindowLeft -= n;
      if (this.minWindowLeft <= 0) {
        this.minQueuePrev = this.minQueueCur;
        this.minQueueCur = Infinity;
        this.minWindowLeft = this.minWindowSamples;
      }

      for (let i = 0; i < n; i++) {
        out[i] = this.ring[this.readPos];
        this.readPos = (this.readPos + 1) % this.cap;
      }
      if (this.firstOut) {
        this.firstOut = false;
        for (let i = 0; i < n; i++) out[i] *= i / n;
      }
      this.buffered -= n;
    } else {
      // Underrun: smooth fade-out and gently grow initialTarget (+15 ms up to 180 ms)
      const avail = this.buffered;
      for (let i = 0; i < avail; i++) {
        const fade = avail > 8 ? (1 - i / avail) : 1;
        out[i] = this.ring[this.readPos] * fade;
        this.readPos = (this.readPos + 1) % this.cap;
      }
      for (let i = avail; i < n; i++) out[i] = 0;
      this.buffered = 0;
      this.primed = false;
      this.underruns++;
      this.initialTarget = Math.min(asSamples(180), this.initialTarget + asSamples(15));
    }

    if (++this.reportTick >= this.reportEvery) {
      this.reportTick = 0;
      this.port.postMessage({
        bufferedMs: (this.buffered * 1000) / sampleRate,
        sampleRate,
        underruns: this.underruns,
        drops: this.drops,
        compressedMs: this.compressedMs,
      });
    }
    return true;
  }
}

registerProcessor('haru-playback', HaruPlaybackProcessor);
