# Haru-122B-A10B-Preview Real-Time Full-Duplex on Apple Silicon (64 GB)

A fork of [nyosegawa/speech.cpp](https://github.com/nyosegawa/speech.cpp) optimized to run **`higurashi-ai/Haru-122B-A10B-Preview`** (122B MoE / 10B active, 7.5 Hz / 133.3 ms frame budget) in **real-time full-duplex** with a browser phone-call Web UI on a **64 GB Apple M1 Max**.

## Measured Results (Apple M1 Max, 64 GB Unified Memory)

Using the official QAT-calibrated `haru-122b-preview:iq2_s` (`IQ2_S` gate/up + `IQ4_XS` down + `Q8_0` `ssm_out`, 54.56 GB) with our 36 GiB Metal Expert Arena (`10,484 / 12,288` experts GPU-resident):

| Metric | Result | Target / Budget |
|---|---|---|
| Per-frame inference latency (`p50` / `p95` / `max`) | **61–69 ms / 72 ms / 75 ms** | `< 133.3 ms` (7.5 Hz) |
| Frames over 133.3 ms real-time budget | **0 / 150+** | `0` |
| Router expert hit rate / weight coverage | **99.8–99.9% / 99.9%** | `~100%` |
| Cold 7-field character card prefill | **1.8–2.4 s** | — |
| Repeat-call cached KV + DeltaNet startup | **0.04 s** | `< 0.5 s` |
| Browser reload session takeover (`/v1/dialogue`) | **0.13 s** (`0x 409`) | Instant |
| Memory footprint (with Chrome open) | **~45 GiB** | Fits 64 GB Unified Memory |

### Why Official `IQ2_S-IQ4_XS` + Metal Expert Arena Beat Other Approaches

Tested on the same Japanese multi-topic prompt (*"渋谷でパンケーキ食べたんだよ。ハルは甘いもの好き？あと、明日の東京の天気ってどうなるかな？"*):

| Setup | Response Quality | Latency (`p50` / `max`) |
|---|---|---|
| DIY `NVFP4 -> Q2_K` + `Q4_K` Dense | Stuttering / hallucination (double-quantized `ffn_down_exps` + degraded DeltaNet memory) | 55.6 / 60.9 ms |
| Pure `NVFP4` Strata 28 GiB + `BF16` Dense | Understands topic & backchannels (`cov ~94%`) | 75.6 / 103.8 ms |
| **Official `IQ2_S-IQ4_XS` + 36 GiB Metal Arena** | **Natural backchannels + answers both topics directly (`cov 99.6–99.9%`)** | **61.2 / 67.6 ms** |

## Key Additions Over Upstream `speech.cpp`

1. **Haru-Strata Metal Expert Arena** (`src/common/expert-stream.{h,cpp}`, `src/common/qwen35-decoder.{h,cpp}`)
   - Keeps top hot MoE experts inside a single contiguous Metal Unified Memory buffer (`36 GiB` -> 85%+ of all 12,288 experts, **99.9% weight coverage**) with single-commit GPU `mul_mat_id` dispatch, LRU eviction, lookahead async SSD healing, and persistent routing profile (`.hprf`).
2. **Zero-Latency Repeat-Call KV + DeltaNet Cache** (`src/families/haru/dialogue.{h,cpp}`, `src/engines/haru-engine.cpp`)
   - Recycles the idle `haru::Dialogue` instance and rewinds KV + Gated DeltaNet states when reconnecting with the same character card (**2.4 s → 0.04 s**).
3. **Reload-Proof `/v1/dialogue` Server** (`tools/server/dialogue.{h,cpp}`, `tools/server/server.cpp`)
   - Seamless Auto-Takeover on reconnect (releases slot before `ws_.close()`, eliminating `409 conversation_in_progress` lockups on browser reload), `POST /v1/dialogue/reset` beacon endpoint, idle timeout cleanup, and `Cache-Control: no-store` for Web UI assets.
4. **Full-Duplex Phone-Call Web UI** (`web/`)
   - Single native-rate `AudioContext` (48 kHz / 44.1 kHz) shared across mic & playback with AudioWorklet watchdog + `ScriptProcessor` fallback.
   - Streams raw native PCM16 directly into `speech.cpp`'s built-in `torchaudio`-equivalent `KaiserBest` resampler (zero browser aliasing).
   - Pitch-preserving WSOLA low-latency playout (`playback-worklet.js`), dual live WaveLanes & voice orbs, mic selector & pre-call tester, live TX/RX/buffer HUD, and `localStorage` persistence.
5. **Apple Silicon Metal NVFP4 Kernels** (`patches/ggml-metal-nvfp4.patch`)
   - Optional 179-line patch enabling `GGML_TYPE_NVFP4` `mul_mv` / `mul_mv_id` / `mul_mm` directly on Metal.

## Quickstart (macOS Apple Silicon, 64 GB RAM recommended)

### 0. Clone (with `ggml` submodule!)
> **Important**: Use `git clone --recursive` (GitHub's "Download ZIP" does not include the `ggml` submodule).
```bash
git clone --recursive https://github.com/q-loss/haru-122b-apple-silicon.git
cd haru-122b-apple-silicon
```

### 1. Build
```bash
./scripts/build-mac.sh
```

### 2. Launch the Web UI Server
```bash
./scripts/run-haru-122b-web.sh
```
Or simply **double-click `Start-Haru-122B.command`** in Finder!
- On first run, `speech pull haru-122b-preview:iq2_s` downloads the official 54.56 GB model with SHA-256 verification into `~/Library/Caches/speech.cpp/models/`.
- Subsequent runs start in **~10 seconds** and open `http://127.0.0.1:8998/haru/`.
- Headphones are recommended for clean full-duplex barge-in.

### 3. Run End-to-End Verification
```bash
python3 ./scripts/verify_haru_e2e.py
```

## Credits & Licenses

- **Base runtime**: [nyosegawa/speech.cpp](https://github.com/nyosegawa/speech.cpp) — MIT License (`Copyright (c) 2026 Sakasegawa`, see [LICENSE](LICENSE)).
- **Model & official UI/WSOLA reference**: [higurashi-ai/Haru](https://github.com/higurashi-ai/Haru) (`Haru-122B-A10B-Preview`) — Apache License 2.0 (see [web/NOTICE](web/NOTICE)).
- **Tensor backend**: [ggml](https://github.com/ggml-org/ggml) — MIT License.
- **MoE streaming inspiration**: Strata GPU-assisted MoE expert streaming architecture.
