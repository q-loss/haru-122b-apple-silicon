#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"
#include "model-file.h"

/**
 * Strata-style Metal SSD Expert Streaming Arena with Haru real-time audio optimizations:
 *   - Keeps dense weights permanently resident on Metal GPU; routed experts stay on NVMe SSD.
 *   - Allocates a chunked resident Metal shared buffer ("arena") of LRU slots directly readable by Metal GPU
 *     and directly writable by CPU F_NOCACHE pread (zero staging copy, zero OS page-cache bloat).
 *   - Supports contiguous packed `<model>.gguf.experts` ("HRUX") files for 1 sequential read per expert,
 *     falling back to parallel 3-slice pread directly from the stock GGUF file.
 *   - Haru audio breakthroughs:
 *       1. Temporal inter-frame prefetch (prefetches next layer & next frame from previous frame's routing).
 *       2. Deadline-aware miss dropping (skips cold low-weight experts if approaching the 133 ms frame budget).
 *       3. Adaptive top-K (shrinks top-8 -> min_k on low-entropy / silence frames).
 *       4. Routing frequency profiler & profile pre-warming for Japanese dialogue.
 */
class ExpertStreamArena {
public:
    struct Config {
        uint64_t arena_bytes = 0;        // 0 = auto from free Metal memory
        int io_threads = 8;              // parallel F_NOCACHE pread workers
        int split = 2;                   // parallel slices per contiguous expert read
        bool prefetch = true;            // temporal next-layer / inter-frame prefetch
        bool prewarm_bias = true;        // fill remaining arena slots using blk.N.ffn_exp_probs_b at startup
        int prewarm_pct = 98;            // target arena fill percentage at startup (default 98%)
        double deadline_ms = 0.0;        // >0 enables deadline-aware cold-miss dropping (e.g., 105.0)
        float drop_weight = 0.06f;       // drop cold miss if normalized weight < drop_weight and rank >= min_topk
        bool adaptive_topk = false;      // shrink top-k when cumulative probability >= topk_cumprob
        float topk_cumprob = 0.85f;      // cumulative normalized prob threshold for adaptive top-k
        int min_topk = 4;                // minimum experts always evaluated per layer
        bool turbo = false;              // single-commit GPU-routed zero-stall mode (all 48 layers in 1 Metal submit!)
        bool turbo_prefill = false;      // optional experimental single-commit prefill (default off: Scratch-Band Exact Prefill preserves 100% prompt accuracy & zero arena eviction)
        bool turbo_fallback = false;     // optional GPU-side Cache-Aware Top-K Fallback (default off: A/B showed drop+renorm is cleaner)
        int lookahead_k = 12;            // top-K candidates exported from GPU (top_k..lookahead_k prefetched as next-frame candidates)
        int turbo_warmup = 0;            // frames of sync streaming before engaging turbo (0 = immediate if prewarmed)
        int turbo_bg_max = 64;           // max background miss fetches queued per turbo frame
        double turbo_heal_wait_ms = 0.0; // >0 (Balanced mode): wait up to N ms for high-weight misses when coverage dips
        float turbo_heal_cov_thresh = 0.88f; // trigger urgent sync heal when frame weight coverage < thresh
        int autosave_every = 200;        // periodically auto-save profile every N frames (0 = only on exit)
        bool cold_tier = true;           // load .experts.q2k for 100% Dual-Tier residency (Hot NVFP4 + Cold Q2_K, 0% drops, 0 SSD)
        double hot_gb = -1.0;            // Hot NVFP4 GiB when cold_tier active (-1 = auto 2.5 GiB, 0 = pure 100% Cold Q2_K)
        bool stats = false;              // print per-frame telemetry to stderr
        std::string profile_load;        // optional path to pre-warm arena with hot (layer, expert) pairs
        std::string profile_save;        // optional path to dump activation profile on destruction
    };

    struct ExpertView {
        int expert_id = -1;
        int slot_id = -1;
        float weight = 0.0f;
        float scale_gate = 1.0f;
        float scale_up = 1.0f;
        float scale_down = 1.0f;
        ggml_backend_buffer_t buffer = nullptr;
        uint8_t * gate_ptr = nullptr;
        uint8_t * up_ptr = nullptr;
        uint8_t * down_ptr = nullptr;
    };

    struct FrameStats {
        int hits = 0;
        int misses = 0;
        int dropped = 0;
        int adaptive_saved = 0;
        double weight_cov = 1.0;         // mean router probability weight covered by resident experts [0..1]
        uint64_t bytes_read = 0;
        double io_wait_ms = 0.0;
        double dense_ms = 0.0;
        double expert_ms = 0.0;
        double total_ms = 0.0;
    };

    struct LiveSnapshot {
        bool active = false;
        bool turbo_capable = false;
        std::string mode = "exact";      // "turbo", "balanced", or "exact"
        uint64_t frame = 0;
        double total_ms = 0.0;
        double gpu_ms = 0.0;
        double io_ms = 0.0;
        double hit_pct = 0.0;
        double weight_cov_pct = 0.0;
        int hits = 0;
        int misses = 0;
        int resident_slots = 0;
        int usable_slots = 0;
        int total_experts = 0;
        double arena_gb = 0.0;
        double bg_ssd_mb = 0.0;
    };

    /** Thread-safe process-wide snapshot of the active ExpertStreamArena for HTTP telemetry. */
    static LiveSnapshot global_snapshot();

    /** Switches runtime mode ("turbo", "balanced", "exact") on the active ExpertStreamArena. */
    static bool set_global_mode(const std::string & mode);

    /** Returns Config populated from HARU_* environment variables. */
    static Config config_from_env();

    /**
     * Whether streaming should be used for `m` on `backend`:
     *   - HARU_STREAM=0 -> false
     *   - HARU_STREAM=1 -> true (if model has experts)
     *   - unset/auto    -> true when Metal free memory cannot hold all weights + working_bytes.
     */
    static bool wanted(const ModelFile & m, uint64_t working_bytes, ggml_backend_t backend);

    ExpertStreamArena(const ModelFile & m, const std::string & prefix, ggml_backend_t backend, uint64_t working_bytes,
                      const Config & cfg);
    ~ExpertStreamArena();

    ExpertStreamArena(const ExpertStreamArena &) = delete;
    ExpertStreamArena & operator=(const ExpertStreamArena &) = delete;

    int layers() const { return n_layers_; }
    int num_experts() const { return n_experts_; }
    int top_k() const { return top_k_; }
    int64_t hidden_size() const { return h_; }
    int64_t inter_size() const { return inter_; }
    int num_slots() const { return n_slots_; }
    uint64_t arena_bytes() const { return arena_bytes_; }
    bool has_contiguous_pack() const { return cfd_ >= 0; }

    ggml_type gate_type(int l) const { return lay_[(size_t) l].gate_type; }
    ggml_type up_type(int l) const { return lay_[(size_t) l].up_type; }
    ggml_type down_type(int l) const { return lay_[(size_t) l].down_type; }

    /** Whether Single-Commit GPU-Routed Turbo mode is active for the next decode frame. */
    bool turbo_active() const;

    /** Whether Single-Commit Turbo Prefill should be used (keeps Arena warm and cuts card prefill from ~19s to <1s). */
    bool turbo_prefill_active() const;

    /** Sets runtime execution mode ("turbo", "balanced", "exact") safely between frames. */
    bool set_mode(const std::string & mode);

    /** Returns current runtime mode string ("turbo", "balanced", "exact"). */
    std::string mode_name() const;

    /** Whether Dual-Tier 100% Resident (Hot NVFP4 + Cold Q2_K) mode is active (0% expert drop, 0 SSD I/O!). */
    bool cold_tier_active() const;

    /** Whether Hot NVFP4 tier holds resident experts alongside the Cold Q2_K tier. */
    bool hot_tier_active() const { return cold_capable_ ? (n_hot_resident_ > 0) : turbo_capable_; }

    /** Persistent 3D Metal arena tensors for Turbo mode (nb[2] = slot_stride_, slot 0 = all zeros). */
    ggml_tensor * arena_gate() const { return arena_gate_; }
    ggml_tensor * arena_up() const { return arena_up_; }
    ggml_tensor * arena_down() const { return arena_down_; }
    ggml_tensor * cold_gate() const { return cold_gate_; }
    ggml_tensor * cold_up() const { return cold_up_; }
    ggml_tensor * cold_down() const { return cold_down_; }
    ggml_tensor * smap_layer(int l) const { return smap_layers_[(size_t) l]; }
    ggml_tensor * smap_cold_layer(int l) const { return smap_cold_layers_[(size_t) l]; }
    ggml_tensor * hmask_layer(int l) const { return hmask_layers_[(size_t) l]; }
    ggml_tensor * hpen_layer(int l) const { return hpen_layers_[(size_t) l]; }
    bool turbo_fallback() const { return cfg_.turbo_fallback; }
    int lookahead_k() const { return std::max(top_k_, std::min(cfg_.lookahead_k, n_experts_)); }

    /** Called right before submitting the single-commit Turbo graph: publishes completed background slots into smap/hmask/hpen. */
    void turbo_prepare_frame();

    /** Called right after the single-commit Turbo graph finishes: computes weight coverage, logs hits/misses, and heals misses + lookahead. */
    void turbo_commit_frame(const std::vector<int32_t> & chosen_all, const std::vector<float> & weights_all, int k_per_layer, double gpu_ms);

    /** Marks the start of a 133 ms decode frame (resets per-frame deadline clock & stats). */
    void begin_frame();

    /** Marks the end of a decode frame, logs stats if enabled, and starts inter-frame prefetch. */
    void end_frame(double dense_ms, double expert_ms);

    /**
     * Routes 1 decode token from `router_logits` (size n_experts_), applies selection bias, adaptive top-k,
     * and deadline-aware cold-miss dropping; fetches missing experts via F_NOCACHE pread; queues prefetch for l+1.
     * Returned views remain pinned until `release_layer()` is called.
     */
    std::vector<ExpertView> prepare_decode_layer(int l, const float * router_logits);

    /** Whether the Arena can hold an entire layer's active prefill experts for 1-commit batched mul_mat_id prefill. */
    bool can_batched_prefill() const { return turbo_capable_ && n_slots_ > n_experts_ + 8; }

    /**
     * Loads and pins all `unique_experts` for layer `l` in parallel via F_NOCACHE pread (zero-drop Exact).
     * Returns a lookup table `slot_map[e]` -> Arena slot index for each expert in `unique_experts`.
     * Slots remain pinned until `release_layer()` is called.
     */
    std::vector<int32_t> prepare_prefill_layer(int l, const std::vector<int> & unique_experts);

    /**
     * Ensures a single expert `(l, e)` is loaded in the arena (used by fallback expert-centric prefill).
     * Returns an ExpertView pinned until `release_layer()`.
     */
    ExpertView fetch_expert(int l, int e);

    /** Unpins slots from the current layer once Metal GPU finishes computing it. */
    void release_layer();

    /** Computes host-side top-K routing for one row (applies selection bias + softmax + optional norm). */
    void route_row(int l, const float * router_logits, int * out_ids, float * out_weights) const;

    /** Saves current activation profile to `path`. */
    bool save_profile(const std::string & path) const;

    const FrameStats & last_frame_stats() const { return last_stats_; }

private:
    struct LayerDesc {
        uint64_t g_off = 0, g_slice = 0;
        uint64_t u_off = 0, u_slice = 0;
        uint64_t d_off = 0, d_slice = 0;
        uint64_t off_g = 0, off_u = 0, off_d = 0;
        uint64_t contig_off = 0; // offset in .experts file
        ggml_type gate_type = GGML_TYPE_F32;
        ggml_type up_type = GGML_TYPE_F32;
        ggml_type down_type = GGML_TYPE_F32;
        std::vector<float> exp_bias;
        std::vector<float> scale_gate;
        std::vector<float> scale_up;
        std::vector<float> scale_down;
    };

    struct Slot {
        int layer = -1;
        int expert = -1;
        int prev = -1;
        int next = -1;
        int pending_parts = 0;
        int state = 0; // 0 = ready/idle, 1 = loading
        uint64_t pin_gen = 0;
        ggml_backend_buffer_t buffer = nullptr;
        uint8_t * ptr = nullptr;
    };

    struct IoJob {
        int slot = -1;
        int layer = -1;
        int expert = -1;
        int part = 0;
        int total_parts = 1;
        bool urgent = false;
    };

    void lru_unlink(int s);
    void lru_front(int s);
    void lru_back(int s);
    int evict_victim_locked();
    void enqueue_slot_read_locked(int s, int l, int e, bool urgent);
    void prefetch_experts_locked(int l, const std::vector<int> & experts);
    void io_worker();
    void read_job(const IoJob & j);
    void prewarm_arena();
    void prewarm_dual_tier(int hot_target);
    bool try_open_contiguous(const std::string & gguf_path, uint64_t gguf_size);
    bool try_open_cold_pack(const std::string & gguf_path, uint64_t gguf_size);

    Config cfg_;
    ggml_backend_t backend_ = nullptr;
    int n_layers_ = 0;
    int n_experts_ = 0;
    int top_k_ = 0;
    bool norm_topk_ = true;
    bool selection_bias_ = false;
    bool expert_scales_ = false;
    int64_t h_ = 0, inter_ = 0;

    int fd_ = -1;
    int cfd_ = -1;
    int q2fd_ = -1;
    ggml_type cold_type_ = GGML_TYPE_Q2_K;
    uint64_t cold_stride_ = 0, cold_off_g_ = 0, cold_off_u_ = 0, cold_off_d_ = 0;
    std::vector<uint64_t> cold_layer_offs_;
    int n_cold_slots_ = 0;
    int n_hot_resident_ = 0;
    uint64_t cold_arena_bytes_ = 0;
    bool cold_capable_ = false;
    uint64_t slot_stride_ = 0;
    uint64_t arena_bytes_ = 0;
    int n_slots_ = 0;
    bool turbo_capable_ = false;

    std::vector<LayerDesc> lay_;
    std::vector<std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>> chunks_;
    std::vector<Slot> slots_;
    std::vector<int> where_; // [n_layers_ * n_experts_] -> slot idx or -1
    int lru_head_ = -1;
    int lru_tail_ = -1;
    uint64_t gen_ = 1;

    // Turbo single-commit GPU tensors (shared Metal memory, zero-copy)
    std::unique_ptr<ggml_context, decltype(&ggml_free)> turbo_ctx_{nullptr, ggml_free};
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> tables_buf_{nullptr, ggml_backend_buffer_free};
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> cold_buf_{nullptr, ggml_backend_buffer_free};
    ggml_tensor * arena_gate_ = nullptr;
    ggml_tensor * arena_up_   = nullptr;
    ggml_tensor * arena_down_ = nullptr;
    ggml_tensor * cold_gate_  = nullptr;
    ggml_tensor * cold_up_    = nullptr;
    ggml_tensor * cold_down_  = nullptr;
    std::vector<ggml_tensor *> smap_layers_;
    std::vector<ggml_tensor *> smap_cold_layers_;
    std::vector<ggml_tensor *> hmask_layers_;
    std::vector<ggml_tensor *> hpen_layers_;
    int32_t * smap_host_      = nullptr;
    int32_t * smap_cold_host_ = nullptr;
    float   * hmask_host_     = nullptr;
    float   * hpen_host_      = nullptr;
    struct ReadySlot { int l; int e; int s; };
    std::vector<ReadySlot> ready_q_;

    // Temporal routing history & frequency profile
    std::vector<std::vector<int>> prev_chosen_;
    std::vector<uint64_t> freq_; // [n_layers_ * n_experts_]
    std::vector<int> prefill_scratch_; // reusable <=256 scratch slots for zero-eviction exact prefill

    // Per-frame timing & stats
    std::chrono::steady_clock::time_point frame_t0_;
    FrameStats cur_stats_;
    FrameStats last_stats_;
    uint64_t frame_count_ = 0;

    void publish_ready_locked();
    void update_global_snapshot_locked(double gpu_ms, bool turbo_used);

    // Runtime mode (0=exact, 1=turbo, 2=balanced)
    std::atomic<int> runtime_mode_{0};
    int resident_count_ = 0;

    // I/O thread pool
    std::mutex mu_;
    std::condition_variable cv_io_;
    std::condition_variable cv_done_;
    std::deque<IoJob> urgent_q_;
    std::deque<IoJob> pre_q_;
    bool stop_ = false;
    std::vector<std::thread> workers_;
};
