#include "expert-stream.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <numeric>
#include <sys/stat.h>
#include <unistd.h>

#include "error.h"
#include "expert-placement.h"
#include "log.h"

namespace {

constexpr uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1) & ~(a - 1);
}

int env_int(const char * name, int def) {
    const char * s = std::getenv(name);
    return s && *s ? std::atoi(s) : def;
}

double env_double(const char * name, double def) {
    const char * s = std::getenv(name);
    return s && *s ? std::atof(s) : def;
}

std::string env_str(const char * name) {
    const char * s = std::getenv(name);
    return s ? std::string(s) : std::string();
}

std::string layer_prefix(int l) {
    return "blk." + std::to_string(l) + ".";
}

bool pread_all(int fd, uint8_t * dst, uint64_t len, uint64_t off) {
    while (len > 0) {
        const ssize_t r = ::pread(fd, dst, (size_t) len, (off_t) off);
        if (r <= 0) return false;
        dst += (size_t) r;
        off += (uint64_t) r;
        len -= (uint64_t) r;
    }
    return true;
}

std::vector<float> read_tensor_f32(const ModelFile & m, const std::string & name) {
    ggml_tensor * t = m.tensor(name);
    const size_t n = (size_t) ggml_nelements(t);
    std::vector<float> out(n);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, n * sizeof(float));
    } else {
        std::vector<uint8_t> raw(ggml_nbytes(t));
        ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
        const auto * traits = ggml_get_type_traits(t->type);
        traits->to_float(raw.data(), out.data(), (int64_t) n);
    }
    return out;
}

std::mutex g_live_mu;
ExpertStreamArena * g_active_arena = nullptr;
ExpertStreamArena::LiveSnapshot g_live_snap;

}  // namespace

ExpertStreamArena::LiveSnapshot ExpertStreamArena::global_snapshot() {
    std::lock_guard<std::mutex> lk(g_live_mu);
    return g_live_snap;
}

bool ExpertStreamArena::set_global_mode(const std::string & mode) {
    std::lock_guard<std::mutex> lk(g_live_mu);
    if (!g_active_arena) return false;
    const bool ok = g_active_arena->set_mode(mode);
    if (ok) g_live_snap.mode = g_active_arena->mode_name();
    return ok;
}

ExpertStreamArena::Config ExpertStreamArena::config_from_env() {
    Config c;
    const double gb = env_double("HARU_ARENA_GB", 0.0);
    if (gb > 0.0) c.arena_bytes = (uint64_t) (gb * (double) (1ULL << 30));
    c.io_threads     = std::max(1, env_int("HARU_IO_THREADS", 8));
    c.split          = std::max(1, env_int("HARU_IO_SPLIT", 2));
    c.prefetch       = env_int("HARU_PREFETCH", 1) != 0;
    c.prewarm_bias   = env_int("HARU_PREWARM_BIAS", 1) != 0;
    c.prewarm_pct    = std::clamp(env_int("HARU_PREWARM_PCT", 98), 0, 99);
    c.deadline_ms    = env_double("HARU_DEADLINE_MS", 0.0);
    c.drop_weight    = (float) env_double("HARU_DROP_WEIGHT", 0.06);
    c.adaptive_topk  = env_int("HARU_ADAPTIVE_TOPK", 0) != 0;
    c.topk_cumprob   = (float) env_double("HARU_TOPK_CUMPROB", 0.85);
    c.min_topk       = std::max(1, env_int("HARU_MIN_TOPK", 4));
    c.turbo          = env_int("HARU_TURBO", 0) != 0;
    c.turbo_prefill  = env_int("HARU_TURBO_PREFILL", 0) != 0;
    c.turbo_fallback = env_int("HARU_TURBO_FALLBACK", 0) != 0;
    c.lookahead_k    = std::max(1, env_int("HARU_LOOKAHEAD_K", 12));
    const bool has_prewarm = c.prewarm_bias || !env_str("HARU_PROFILE_LOAD").empty();
    c.turbo_warmup   = std::max(0, env_int("HARU_TURBO_WARMUP", has_prewarm ? 0 : 15));
    c.turbo_bg_max   = std::max(0, env_int("HARU_TURBO_BG_MAX", 64));
    c.turbo_heal_wait_ms    = std::max(0.0, env_double("HARU_TURBO_HEAL_WAIT_MS", 0.0));
    c.turbo_heal_cov_thresh = (float) env_double("HARU_TURBO_HEAL_COV", 0.88);
    c.autosave_every = std::max(0, env_int("HARU_PROFILE_AUTOSAVE", 100));
    c.cold_tier      = env_int("HARU_COLD_TIER", 1) != 0;
    c.hot_gb         = env_double("HARU_HOT_GB", -1.0);
    c.stats          = env_int("HARU_STATS", 0) != 0;
    c.profile_load   = env_str("HARU_PROFILE_LOAD");
    c.profile_save   = env_str("HARU_PROFILE_SAVE");
    return c;
}

bool ExpertStreamArena::wanted(const ModelFile & m, uint64_t working_bytes, ggml_backend_t backend) {
    if (!m.has("haru.text.num_experts") || m.u32("haru.text.num_experts") == 0) return false;
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) return false;
    const char * s = std::getenv("HARU_STREAM");
    if (s && *s) return std::atoi(s) != 0;

    // Auto-enable on Metal (unified memory) when the full model does not fit in GPU free memory.
    const std::string bname = ggml_backend_name(backend);
    if (bname.find("Metal") == std::string::npos && bname.find("MTL") == std::string::npos) return false;
    size_t free_mem = 0, total_mem = 0;
    ggml_backend_dev_memory(dev, &free_mem, &total_mem);
    const uint64_t total_needed = m.weight_bytes() + working_bytes;
    return total_needed > (uint64_t) free_mem;
}

ExpertStreamArena::ExpertStreamArena(const ModelFile & m, const std::string & prefix, ggml_backend_t backend,
                                     uint64_t working_bytes, const Config & cfg)
    : cfg_(cfg), backend_(backend) {
    n_layers_       = m.count(prefix + "num_hidden_layers");
    n_experts_      = m.size(prefix + "num_experts");
    top_k_          = m.size(prefix + "num_experts_per_tok");
    norm_topk_      = m.boolean(prefix + "norm_topk_prob");
    selection_bias_ = m.has(prefix + "expert_selection_bias") && m.boolean(prefix + "expert_selection_bias");
    expert_scales_  = m.has(prefix + "expert_scales") && m.boolean(prefix + "expert_scales");
    h_              = m.size(prefix + "hidden_size");
    inter_          = m.size(prefix + "moe_intermediate_size");
    if (cfg_.min_topk > top_k_) cfg_.min_topk = top_k_;

    fd_ = ::open(m.path().c_str(), O_RDONLY);
    if (fd_ < 0) throw Error(Fault::Io, "expert-stream: cannot open " + m.path());
#ifdef __APPLE__
    ::fcntl(fd_, F_NOCACHE, 1);
    ::fcntl(fd_, F_RDAHEAD, 0);
#endif

    lay_.resize((size_t) n_layers_);
    uint64_t max_slot = 0;
    for (int l = 0; l < n_layers_; ++l) {
        const std::string p = layer_prefix(l);
        LayerDesc & d = lay_[(size_t) l];
        const auto [go, gsz] = m.tensor_file_range(p + "ffn_gate_exps");
        const auto [uo, usz] = m.tensor_file_range(p + "ffn_up_exps");
        const auto [do_, dsz] = m.tensor_file_range(p + "ffn_down_exps");
        d.g_off   = go;  d.g_slice = gsz / (uint64_t) n_experts_;
        d.u_off   = uo;  d.u_slice = usz / (uint64_t) n_experts_;
        d.d_off   = do_; d.d_slice = dsz / (uint64_t) n_experts_;
        d.off_g   = 0;
        d.off_u   = align_up(d.g_slice, 256);
        d.off_d   = align_up(d.off_u + d.u_slice, 256);
        d.gate_type = m.stored_type(p + "ffn_gate_exps");
        d.up_type   = m.stored_type(p + "ffn_up_exps");
        d.down_type = m.stored_type(p + "ffn_down_exps");
        max_slot = std::max(max_slot, align_up(d.off_d + d.d_slice, 4096));

        if (selection_bias_) d.exp_bias = read_tensor_f32(m, p + "ffn_exp_probs_b");
        if (expert_scales_) {
            d.scale_gate = read_tensor_f32(m, p + "ffn_gate_exps_scale");
            d.scale_up   = read_tensor_f32(m, p + "ffn_up_exps_scale");
            d.scale_down = read_tensor_f32(m, p + "ffn_down_exps_scale");
        }
    }
    slot_stride_ = max_slot;

    struct stat st {};
    ::fstat(fd_, &st);
    try_open_contiguous(m.path(), (uint64_t) st.st_size);
    const bool has_cold_file = cfg_.cold_tier && try_open_cold_pack(m.path(), (uint64_t) st.st_size);

    // Determine arena memory budget
    ggml_backend_dev_t dev = ggml_backend_get_device(backend_);
    size_t free_mem = 0, total_mem = 0;
    ggml_backend_dev_memory(dev, &free_mem, &total_mem);
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend_);
    const uint64_t dev_max_buf = ggml_backend_buft_get_max_size(buft);

    const int min_slots = std::max(64, top_k_ * 4);
    int dual_hot_target = 0;
    bool use_dual_tier = false;

    if (has_cold_file) {
        const double hot_gb = (cfg_.hot_gb >= 0.0) ? cfg_.hot_gb : 2.5;
        const int total_exp = n_layers_ * n_experts_;
        dual_hot_target = std::clamp((int) ((uint64_t) (hot_gb * (double) (1ULL << 30)) / slot_stride_), 0, total_exp);
        const int n_cold_usable = total_exp - dual_hot_target;
        const uint64_t need_cold = (uint64_t) (n_cold_usable + 1) * cold_stride_;
        if (need_cold <= dev_max_buf) {
            use_dual_tier = true;
            n_slots_ = std::max(min_slots, dual_hot_target + 1);
            n_cold_slots_ = n_cold_usable + 1;
        } else {
            log_message(LogLevel::Warn, "Haru-DualTier: Cold Q2_K buffer (" +
                                            std::to_string((double) need_cold / (double) (1ULL << 30)).substr(0, 5) +
                                            " GiB) exceeds Metal maxBufferLength; falling back to single NVFP4 Arena\n");
            ::close(q2fd_);
            q2fd_ = -1;
        }
    }

    if (!use_dual_tier) {
        uint64_t budget = cfg_.arena_bytes;
        if (budget == 0) {
            // Leave generous headroom (~9.5 GiB total with working_bytes) so desktop apps & Chrome never get OOM-killed.
            const uint64_t safety = 8ULL << 30;
            const uint64_t reserve = working_bytes + safety;
            budget = (uint64_t) free_mem > reserve ? (uint64_t) free_mem - reserve : (uint64_t) free_mem / 2;
        }
        // Cap at total experts + 1 dummy slot 0 (never over-allocate beyond full model!)
        const uint64_t max_useful = ((uint64_t) n_layers_ * (uint64_t) n_experts_ + 1ULL) * slot_stride_;
        if (budget > max_useful) budget = max_useful;

        n_slots_ = (int) (budget / slot_stride_);
        if (n_slots_ < min_slots) {
            throw Error(Fault::OutOfMemory, "expert-stream: not enough GPU memory for minimum expert arena (" +
                                                std::to_string((min_slots * slot_stride_) >> 20) + " MiB needed)");
        }
    }

    bool all_uniform = true;
    for (int l = 1; l < n_layers_; ++l) {
        if (lay_[(size_t) l].gate_type != lay_[0].gate_type || lay_[(size_t) l].up_type != lay_[0].up_type ||
            lay_[(size_t) l].down_type != lay_[0].down_type || lay_[(size_t) l].off_u != lay_[0].off_u ||
            lay_[(size_t) l].off_d != lay_[0].off_d) {
            all_uniform = false;
            break;
        }
    }

    slots_.resize((size_t) n_slots_);
    bool single_ok = false;
    if (all_uniform && (uint64_t) n_slots_ * slot_stride_ <= dev_max_buf) {
        const uint64_t total_bytes = (uint64_t) n_slots_ * slot_stride_;
        ggml_backend_buffer_t raw = ggml_backend_buft_alloc_buffer(buft, (size_t) total_bytes);
        if (raw) {
            uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(raw);
            if (base) {
                ggml_backend_buffer_set_usage(raw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                chunks_.emplace_back(raw, ggml_backend_buffer_free);
                for (int i = 0; i < n_slots_; ++i) {
                    slots_[(size_t) i].buffer = raw;
                    slots_[(size_t) i].ptr    = base + (uint64_t) i * slot_stride_;
                }
                single_ok = true;
            } else {
                ggml_backend_buffer_free(raw);
            }
        }
    }

    if (!single_ok) {
        const uint64_t max_buf_sz = std::min<uint64_t>(4ULL << 30, dev_max_buf);
        const int slots_per_chunk = std::max(1, (int) (max_buf_sz / slot_stride_));
        int placed = 0;
        while (placed < n_slots_) {
            const int take = std::min(slots_per_chunk, n_slots_ - placed);
            const uint64_t chunk_bytes = (uint64_t) take * slot_stride_;
            ggml_backend_buffer_t raw = ggml_backend_buft_alloc_buffer(buft, (size_t) chunk_bytes);
            if (!raw) {
                if (placed < min_slots) {
                    throw Error(Fault::OutOfMemory, "expert-stream: failed to allocate Metal arena buffer");
                }
                n_slots_ = placed;
                slots_.resize((size_t) n_slots_);
                break;
            }
            ggml_backend_buffer_set_usage(raw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(raw);
            if (!base) {
                ggml_backend_buffer_free(raw);
                throw Error(Fault::Device, "expert-stream: backend buffer has no shared host pointer");
            }
            chunks_.emplace_back(raw, ggml_backend_buffer_free);
            for (int i = 0; i < take; ++i) {
                Slot & s = slots_[(size_t) (placed + i)];
                s.buffer = raw;
                s.ptr    = base + (uint64_t) i * slot_stride_;
            }
            placed += take;
        }
    }
    arena_bytes_ = (uint64_t) n_slots_ * slot_stride_;

    // Set up Single-Commit Turbo GPU tensors if we have one contiguous Metal arena
    const int first_free_slot = (single_ok && all_uniform) ? 1 : 0;
    if (single_ok && all_uniform) {
        std::memset(slots_[0].ptr, 0, (size_t) slot_stride_); // Slot 0 = permanent all-zero dummy slot
        const size_t n_hdrs = (size_t) (4 * n_layers_ + 16);
        ggml_init_params tp = {ggml_tensor_overhead() * n_hdrs, nullptr, true};
        turbo_ctx_.reset(ggml_init(tp));
        if (turbo_ctx_) {
            ggml_backend_buffer_t abuf = chunks_[0].get();
            uint8_t * abase = (uint8_t *) ggml_backend_buffer_get_base(abuf);

            auto make_3d = [&](ggml_type type, int64_t ne0, int64_t ne1, int n_sl, uint64_t stride,
                               ggml_backend_buffer_t buf, uint8_t * base, uint64_t off) {
                ggml_tensor * t = ggml_new_tensor_3d(turbo_ctx_.get(), type, ne0, ne1, n_sl);
                t->nb[2] = (size_t) stride;
                t->nb[3] = (size_t) ((uint64_t) n_sl * stride);
                t->buffer = buf;
                t->data = base + off;
                return t;
            };
            arena_gate_ = make_3d(lay_[0].gate_type, h_, inter_, n_slots_, slot_stride_, abuf, abase, lay_[0].off_g);
            arena_up_   = make_3d(lay_[0].up_type,   h_, inter_, n_slots_, slot_stride_, abuf, abase, lay_[0].off_u);
            arena_down_ = make_3d(lay_[0].down_type, inter_, h_, n_slots_, slot_stride_, abuf, abase, lay_[0].off_d);

            // Allocate Cold-Tier Q2_K unified Metal buffer if dual-tier enabled (slot 0 = permanent all-zero dummy)
            if (use_dual_tier && n_cold_slots_ > 0) {
                const uint64_t cbytes = (uint64_t) n_cold_slots_ * cold_stride_;
                ggml_backend_buffer_t cbuf = ggml_backend_buft_alloc_buffer(buft, (size_t) cbytes);
                if (cbuf && ggml_backend_buffer_get_base(cbuf)) {
                    ggml_backend_buffer_set_usage(cbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                    cold_buf_.reset(cbuf);
                    uint8_t * cbase = (uint8_t *) ggml_backend_buffer_get_base(cbuf);
                    std::memset(cbase, 0, (size_t) cold_stride_);
                    cold_gate_ = make_3d(cold_type_, h_, inter_, n_cold_slots_, cold_stride_, cbuf, cbase, cold_off_g_);
                    cold_up_   = make_3d(cold_type_, h_, inter_, n_cold_slots_, cold_stride_, cbuf, cbase, cold_off_u_);
                    cold_down_ = make_3d(cold_type_, inter_, h_, n_cold_slots_, cold_stride_, cbuf, cbase, cold_off_d_);
                    cold_arena_bytes_ = cbytes;
                    cold_capable_ = true;
                } else {
                    if (cbuf) ggml_backend_buffer_free(cbuf);
                    use_dual_tier = false;
                }
            }

            // Allocate shared Metal buffer for smap, smap_cold, hmask, and hpen
            const uint64_t smap_bytes  = align_up((uint64_t) n_layers_ * (uint64_t) n_experts_ * sizeof(int32_t), 256);
            const uint64_t hmask_bytes = align_up((uint64_t) n_layers_ * (uint64_t) n_experts_ * sizeof(float), 256);
            const uint64_t hpen_bytes  = align_up((uint64_t) n_layers_ * (uint64_t) n_experts_ * sizeof(float), 256);
            const uint64_t total_tbytes = smap_bytes * 2 + hmask_bytes + hpen_bytes;
            ggml_backend_buffer_t tbuf = ggml_backend_buft_alloc_buffer(buft, (size_t) total_tbytes);
            if (tbuf && ggml_backend_buffer_get_base(tbuf)) {
                tables_buf_.reset(tbuf);
                uint8_t * tbase = (uint8_t *) ggml_backend_buffer_get_base(tbuf);
                std::memset(tbase, 0, (size_t) (smap_bytes * 2 + hmask_bytes));
                smap_host_      = (int32_t *) tbase;
                smap_cold_host_ = (int32_t *) (tbase + smap_bytes);
                hmask_host_     = (float *) (tbase + smap_bytes * 2);
                hpen_host_      = (float *) (tbase + smap_bytes * 2 + hmask_bytes);
                std::fill_n(hpen_host_, (size_t) n_layers_ * (size_t) n_experts_, -1e4f);
                smap_layers_.resize((size_t) n_layers_);
                smap_cold_layers_.resize((size_t) n_layers_);
                hmask_layers_.resize((size_t) n_layers_);
                hpen_layers_.resize((size_t) n_layers_);
                for (int l = 0; l < n_layers_; ++l) {
                    ggml_tensor * sm = ggml_new_tensor_2d(turbo_ctx_.get(), GGML_TYPE_I32, 1, n_experts_);
                    sm->buffer = tbuf;
                    sm->data = smap_host_ + (size_t) l * (size_t) n_experts_;
                    smap_layers_[(size_t) l] = sm;

                    ggml_tensor * smc = ggml_new_tensor_2d(turbo_ctx_.get(), GGML_TYPE_I32, 1, n_experts_);
                    smc->buffer = tbuf;
                    smc->data = smap_cold_host_ + (size_t) l * (size_t) n_experts_;
                    smap_cold_layers_[(size_t) l] = smc;

                    ggml_tensor * hm = ggml_new_tensor_2d(turbo_ctx_.get(), GGML_TYPE_F32, 1, n_experts_);
                    hm->buffer = tbuf;
                    hm->data = hmask_host_ + (size_t) l * (size_t) n_experts_;
                    hmask_layers_[(size_t) l] = hm;

                    ggml_tensor * hp = ggml_new_tensor_1d(turbo_ctx_.get(), GGML_TYPE_F32, n_experts_);
                    hp->buffer = tbuf;
                    hp->data = hpen_host_ + (size_t) l * (size_t) n_experts_;
                    hpen_layers_[(size_t) l] = hp;
                }
                turbo_capable_ = true;
            }
        }
    }

    // Initialize LRU list with all usable slots free (slot 0 reserved when turbo_capable_)
    where_.assign((size_t) n_layers_ * (size_t) n_experts_, -1);
    for (int s = first_free_slot; s < n_slots_; ++s) {
        slots_[(size_t) s].prev = (s > first_free_slot) ? (s - 1) : -1;
        slots_[(size_t) s].next = (s + 1 < n_slots_) ? (s + 1) : -1;
    }
    lru_head_ = first_free_slot;
    lru_tail_ = n_slots_ - 1;

    prev_chosen_.resize((size_t) n_layers_);
    freq_.assign((size_t) n_layers_ * (size_t) n_experts_, 0);

    // Launch I/O workers
    for (int i = 0; i < cfg_.io_threads; ++i) {
        workers_.emplace_back(&ExpertStreamArena::io_worker, this);
    }

    const int init_mode = (turbo_capable_ && cfg_.turbo) ? (cfg_.turbo_heal_wait_ms > 0.0 ? 2 : 1) : 0;
    runtime_mode_.store(init_mode, std::memory_order_relaxed);

    const int total_experts = n_layers_ * n_experts_;
    const double pct = 100.0 * (double) n_slots_ / (double) total_experts;
    if (cold_capable_) {
        prewarm_dual_tier(dual_hot_target);
        log_message(LogLevel::Info,
                    "Haru-DualTier 100% Resident Metal Arena: " + std::to_string(total_experts) + "/" +
                        std::to_string(total_experts) + " experts (100%!) = " + std::to_string(n_hot_resident_) +
                        " Hot NVFP4 (" +
                        std::to_string((double) arena_bytes_ / (double) (1ULL << 30)).substr(0, 4) + " GiB) + " +
                        std::to_string(total_experts - n_hot_resident_) + " Cold Q2_K (" +
                        std::to_string((double) cold_arena_bytes_ / (double) (1ULL << 30)).substr(0, 5) +
                        " GiB) | 0% expert drop, 0 SSD I/O\n");
    } else {
        log_message(LogLevel::Info,
                    "Haru-Strata Metal ExpertArena: " + std::to_string(n_slots_) + "/" + std::to_string(total_experts) +
                        " experts (" + std::to_string((int) std::round(pct)) + "%) in " +
                        std::to_string((double) arena_bytes_ / (double) (1ULL << 30)).substr(0, 5) + " GiB (" +
                        std::to_string(chunks_.size()) + " Metal chunks, " + std::to_string(cfg_.io_threads) + " I/O threads" +
                        (cfd_ >= 0 ? ", contiguous .experts" : ", direct GGUF F_NOCACHE") +
                        (init_mode == 2 ? ", BALANCED single-commit (heal<=" + std::to_string((int) cfg_.turbo_heal_wait_ms) + "ms)"
                                        : (init_mode == 1 ? ", TURBO single-commit (warmup=" + std::to_string(cfg_.turbo_warmup) + ")" : "")) +
                        (cfg_.deadline_ms > 0.0 ? ", deadline=" + std::to_string((int) cfg_.deadline_ms) + "ms" : "") +
                        (cfg_.adaptive_topk ? ", adaptive-topk" : "") + ")\n");
        prewarm_arena();
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        std::lock_guard<std::mutex> glk(g_live_mu);
        g_active_arena = this;
        update_global_snapshot_locked(0.0, init_mode != 0);
    }
}

ExpertStreamArena::~ExpertStreamArena() {
    {
        std::lock_guard<std::mutex> glk(g_live_mu);
        if (g_active_arena == this) {
            g_active_arena = nullptr;
            g_live_snap.active = false;
        }
    }
    if (!cfg_.profile_save.empty()) {
        save_profile(cfg_.profile_save);
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_io_.notify_all();
    for (auto & t : workers_) {
        if (t.joinable()) t.join();
    }
    if (q2fd_ >= 0) ::close(q2fd_);
    if (cfd_ >= 0) ::close(cfd_);
    if (fd_ >= 0) ::close(fd_);
}

bool ExpertStreamArena::try_open_cold_pack(const std::string & gguf_path, uint64_t gguf_size) {
    const std::string qp = gguf_path + ".experts.q2k";
    const int qfd = ::open(qp.c_str(), O_RDONLY);
    if (qfd < 0) return false;

    uint8_t hdr[64] = {};
    bool ok = pread_all(qfd, hdr, 64, 0) && std::memcmp(hdr, "HRQ2", 4) == 0;
    uint32_t ver = 0, nl = 0, ne = 0, qt = 0;
    uint64_t src_sz = 0, stride = 0, og = 0, ou = 0, od = 0;
    if (ok) {
        std::memcpy(&ver, hdr + 4, 4);
        std::memcpy(&nl, hdr + 8, 4);
        std::memcpy(&ne, hdr + 12, 4);
        std::memcpy(&src_sz, hdr + 16, 8);
        std::memcpy(&stride, hdr + 24, 8);
        std::memcpy(&og, hdr + 32, 8);
        std::memcpy(&ou, hdr + 40, 8);
        std::memcpy(&od, hdr + 48, 8);
        std::memcpy(&qt, hdr + 56, 4);
        ok = ver == 1 && (int) nl == n_layers_ && (int) ne == n_experts_ && src_sz == gguf_size &&
             stride > 0 && (ggml_type) qt == GGML_TYPE_Q2_K;
    }
    std::vector<uint64_t> offs((size_t) n_layers_, 0);
    if (ok) ok = pread_all(qfd, (uint8_t *) offs.data(), (uint64_t) n_layers_ * sizeof(uint64_t), 64);
    if (!ok) {
        ::close(qfd);
        return false;
    }
#ifdef __APPLE__
    ::fcntl(qfd, F_NOCACHE, 1);
    ::fcntl(qfd, F_RDAHEAD, 0);
#endif
    q2fd_ = qfd;
    cold_type_ = (ggml_type) qt;
    cold_stride_ = stride;
    cold_off_g_ = og;
    cold_off_u_ = ou;
    cold_off_d_ = od;
    cold_layer_offs_ = std::move(offs);
    return true;
}

bool ExpertStreamArena::try_open_contiguous(const std::string & gguf_path, uint64_t gguf_size) {
    if (env_int("HARU_CONTIG", 1) == 0) return false;
    const std::string cp = gguf_path + ".experts";
    const int cfd = ::open(cp.c_str(), O_RDONLY);
    if (cfd < 0) return false;

    uint8_t hdr[64] = {};
    bool ok = pread_all(cfd, hdr, 64, 0) && std::memcmp(hdr, "HRUX", 4) == 0;
    uint32_t ver = 0, nl = 0, ne = 0;
    uint64_t src_sz = 0, stride = 0, og = 0, ou = 0, od = 0;
    if (ok) {
        std::memcpy(&ver, hdr + 4, 4);
        std::memcpy(&nl, hdr + 8, 4);
        std::memcpy(&ne, hdr + 12, 4);
        std::memcpy(&src_sz, hdr + 16, 8);
        std::memcpy(&stride, hdr + 24, 8);
        std::memcpy(&og, hdr + 32, 8);
        std::memcpy(&ou, hdr + 40, 8);
        std::memcpy(&od, hdr + 48, 8);
        ok = ver == 1 && (int) nl == n_layers_ && (int) ne == n_experts_ && src_sz == gguf_size && stride == slot_stride_ &&
             og == lay_[0].off_g && ou == lay_[0].off_u && od == lay_[0].off_d;
    }
    std::vector<uint64_t> offs((size_t) n_layers_, 0);
    if (ok) ok = pread_all(cfd, (uint8_t *) offs.data(), (uint64_t) n_layers_ * sizeof(uint64_t), 64);
    if (ok) {
        // Spot-check first expert of layer 0 and last expert of last layer against GGUF
        for (const int l : {0, n_layers_ - 1}) {
            const int e = (l == 0) ? 0 : (n_experts_ - 1);
            const LayerDesc & d = lay_[(size_t) l];
            std::vector<uint8_t> a((size_t) d.g_slice), b((size_t) d.g_slice);
            ok = ok && pread_all(cfd, a.data(), d.g_slice, offs[(size_t) l] + (uint64_t) e * slot_stride_ + d.off_g) &&
                 pread_all(fd_, b.data(), d.g_slice, d.g_off + (uint64_t) e * d.g_slice) && a == b;
        }
    }
    if (!ok) {
        ::close(cfd);
        return false;
    }
#ifdef __APPLE__
    ::fcntl(cfd, F_NOCACHE, 1);
    ::fcntl(cfd, F_RDAHEAD, 0);
#endif
    cfd_ = cfd;
    for (int l = 0; l < n_layers_; ++l) lay_[(size_t) l].contig_off = offs[(size_t) l];
    return true;
}

bool ExpertStreamArena::turbo_active() const {
    const int mode = runtime_mode_.load(std::memory_order_relaxed);
    return turbo_capable_ && mode != 0 && (cold_capable_ || (int) frame_count_ >= cfg_.turbo_warmup);
}

bool ExpertStreamArena::cold_tier_active() const {
    const int mode = runtime_mode_.load(std::memory_order_relaxed);
    return cold_capable_ && turbo_capable_ && mode != 0;
}

bool ExpertStreamArena::turbo_prefill_active() const {
    const int mode = runtime_mode_.load(std::memory_order_relaxed);
    return turbo_capable_ && mode != 0 && (cold_capable_ || cfg_.turbo_prefill);
}

bool ExpertStreamArena::set_mode(const std::string & mode) {
    if (mode == "exact") {
        runtime_mode_.store(0, std::memory_order_relaxed);
        return true;
    }
    if (!turbo_capable_) return false;
    if (mode == "turbo") {
        runtime_mode_.store(1, std::memory_order_relaxed);
        return true;
    }
    if (mode == "balanced") {
        runtime_mode_.store(2, std::memory_order_relaxed);
        return true;
    }
    return false;
}

std::string ExpertStreamArena::mode_name() const {
    switch (runtime_mode_.load(std::memory_order_relaxed)) {
        case 1: return "turbo";
        case 2: return "balanced";
        default: return "exact";
    }
}

void ExpertStreamArena::publish_ready_locked() {
    if (!smap_host_) {
        ready_q_.clear();
        return;
    }
    for (const auto & r : ready_q_) {
        const size_t key = (size_t) r.l * (size_t) n_experts_ + (size_t) r.e;
        if (where_[key] == r.s && slots_[(size_t) r.s].state == 0) {
            smap_host_[key] = r.s;
            hmask_host_[key] = 1.0f;
            if (hpen_host_) hpen_host_[key] = 0.0f;
        }
    }
    ready_q_.clear();
}

void ExpertStreamArena::update_global_snapshot_locked(double gpu_ms, bool turbo_used) {
    const int tot = last_stats_.hits + last_stats_.misses;
    const int total_exp = n_layers_ * n_experts_;
    const int usable = cold_capable_ ? total_exp : std::max(1, n_slots_ - (turbo_capable_ ? 1 : 0));
    g_live_snap.active = true;
    g_live_snap.turbo_capable = turbo_capable_;
    g_live_snap.mode = mode_name();
    g_live_snap.frame = frame_count_;
    g_live_snap.total_ms = last_stats_.total_ms;
    g_live_snap.gpu_ms = turbo_used ? gpu_ms : (last_stats_.dense_ms + last_stats_.expert_ms);
    g_live_snap.io_ms = last_stats_.io_wait_ms;
    g_live_snap.hits = last_stats_.hits;
    g_live_snap.misses = last_stats_.misses;
    g_live_snap.hit_pct = tot > 0 ? 100.0 * (double) last_stats_.hits / (double) tot : 100.0;
    g_live_snap.weight_cov_pct = cold_capable_ ? 100.0 : (100.0 * last_stats_.weight_cov);
    g_live_snap.resident_slots = cold_capable_ ? total_exp : resident_count_;
    g_live_snap.usable_slots = usable;
    g_live_snap.total_experts = total_exp;
    g_live_snap.arena_gb = (double) (arena_bytes_ + cold_arena_bytes_) / (double) (1ULL << 30);
    g_live_snap.bg_ssd_mb = (double) last_stats_.bytes_read / (1024.0 * 1024.0);
}

void ExpertStreamArena::prewarm_dual_tier(int hot_target) {
    const int total = n_layers_ * n_experts_;
    hot_target = std::clamp(hot_target, 0, std::min(total, n_slots_ - 1));

    // Rank all 12,288 experts by observed profile frequency first, then learned exp_bias
    std::vector<uint8_t> is_hot((size_t) total, 0);
    std::vector<int> hot_keys;
    hot_keys.reserve((size_t) hot_target);

    if (!cfg_.profile_load.empty()) {
        FILE * f = std::fopen(cfg_.profile_load.c_str(), "rb");
        if (f) {
            char magic[4] = {};
            uint32_t nl = 0, ne = 0;
            bool ok = std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "HPRF", 4) == 0 &&
                      std::fread(&nl, 4, 1, f) == 1 && std::fread(&ne, 4, 1, f) == 1 &&
                      (int) nl == n_layers_ && (int) ne == n_experts_;
            std::vector<uint64_t> counts((size_t) total, 0);
            if (ok) ok = std::fread(counts.data(), sizeof(uint64_t), counts.size(), f) == counts.size();
            std::fclose(f);
            if (ok) {
                for (int i = 0; i < total; ++i) freq_[(size_t) i] = counts[(size_t) i];
                std::vector<int> order((size_t) total);
                std::iota(order.begin(), order.end(), 0);
                std::sort(order.begin(), order.end(), [&](int a, int b) { return counts[(size_t) a] > counts[(size_t) b]; });
                for (int key : order) {
                    if ((int) hot_keys.size() >= hot_target) break;
                    if (counts[(size_t) key] == 0) break;
                    is_hot[(size_t) key] = 1;
                    hot_keys.push_back(key);
                }
            }
        }
    }
    if ((int) hot_keys.size() < hot_target) {
        std::vector<std::pair<float, int>> cands;
        cands.reserve((size_t) total);
        for (int l = 0; l < n_layers_; ++l) {
            for (int e = 0; e < n_experts_; ++e) {
                const int key = l * n_experts_ + e;
                if (is_hot[(size_t) key]) continue;
                const float b = (selection_bias_ && (int) lay_[(size_t) l].exp_bias.size() == n_experts_)
                                    ? lay_[(size_t) l].exp_bias[(size_t) e]
                                    : 0.0f;
                cands.push_back({b, key});
            }
        }
        const size_t need = (size_t) (hot_target - (int) hot_keys.size());
        if (cands.size() > need) {
            std::nth_element(cands.begin(), cands.begin() + (std::ptrdiff_t) need, cands.end(),
                             [](const auto & a, const auto & b) { return a.first > b.first; });
            cands.resize(need);
        }
        for (const auto & c : cands) {
            is_hot[(size_t) c.second] = 1;
            hot_keys.push_back(c.second);
        }
    }

    std::sort(hot_keys.begin(), hot_keys.end());
    std::vector<int> cold_keys;
    cold_keys.reserve((size_t) (total - (int) hot_keys.size()));
    for (int key = 0; key < total; ++key) {
        if (!is_hot[(size_t) key]) cold_keys.push_back(key);
    }

    const auto t0 = std::chrono::steady_clock::now();

    // 1. Load Hot NVFP4 experts into Hot Metal Arena via existing I/O workers
    if (!hot_keys.empty()) {
        std::unique_lock<std::mutex> lk(mu_);
        for (int key : hot_keys) {
            const int l = key / n_experts_;
            const int e = key % n_experts_;
            const int s = evict_victim_locked();
            if (s < 0) break;
            enqueue_slot_read_locked(s, l, e, /*urgent=*/true);
            ++n_hot_resident_;
        }
        cv_io_.notify_all();
        cv_done_.wait(lk, [&] {
            for (int s = 0; s < n_slots_; ++s) {
                if (slots_[(size_t) s].state != 0) return false;
            }
            return true;
        });
        publish_ready_locked();
    }

    // 2. Load ALL remaining Cold Q2_K experts into Cold Metal Arena in parallel sequential reads
    if (!cold_keys.empty() && cold_buf_ && q2fd_ >= 0) {
        uint8_t * cbase = (uint8_t *) ggml_backend_buffer_get_base(cold_buf_.get());
        const int n_th = std::max(1, std::min(cfg_.io_threads, 8));
        std::atomic<size_t> idx{0};
        std::atomic<bool> failed{false};
        auto cworker = [&]() {
            while (!failed.load(std::memory_order_relaxed)) {
                const size_t i = idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= cold_keys.size()) break;
                const int key = cold_keys[i];
                const int l = key / n_experts_;
                const int e = key % n_experts_;
                const int cslot = (int) i + 1; // slot 0 = permanent all-zero dummy
                uint8_t * dst = cbase + (uint64_t) cslot * cold_stride_;
                if (!pread_all(q2fd_, dst, cold_stride_, cold_layer_offs_[(size_t) l] + (uint64_t) e * cold_stride_)) {
                    failed.store(true);
                    break;
                }
                smap_host_[(size_t) key] = 0;
                smap_cold_host_[(size_t) key] = cslot;
                hmask_host_[(size_t) key] = 1.0f;
                if (hpen_host_) hpen_host_[(size_t) key] = 0.0f;
            }
        };
        std::vector<std::thread> ths;
        for (int t = 0; t < n_th; ++t) ths.emplace_back(cworker);
        for (auto & th : ths) th.join();
        if (failed.load()) {
            throw Error(Fault::Io, "Haru-DualTier: failed reading Cold Q2_K pack into Metal buffer");
        }
        // Close cold pack fd — all 100% of Cold experts now live permanently in Unified Metal Memory!
        ::close(q2fd_);
        q2fd_ = -1;
    }

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double gb = (double) ((uint64_t) n_hot_resident_ * slot_stride_ + (uint64_t) cold_keys.size() * cold_stride_) /
                      (double) (1ULL << 30);
    log_message(LogLevel::Info, "Haru-DualTier: loaded 100% of " + std::to_string(total) + " experts (" +
                                    std::to_string(n_hot_resident_) + " Hot NVFP4 + " +
                                    std::to_string(cold_keys.size()) + " Cold Q2_K, " +
                                    std::to_string(gb).substr(0, 5) + " GiB) in " +
                                    std::to_string(sec).substr(0, 4) + " s\n");
}

void ExpertStreamArena::prewarm_arena() {
    const int total = n_layers_ * n_experts_;
    const int usable = std::max(0, n_slots_ - (turbo_capable_ ? 1 : 0));
    const int target_fill = std::min(total, (usable * cfg_.prewarm_pct) / 100);
    if (target_fill <= 0) return;

    std::vector<uint8_t> picked((size_t) total, 0);
    std::vector<int> plan;
    plan.reserve((size_t) target_fill);
    int from_profile = 0;

    // 1. First priority: observed activation profile (also seeds freq_ so knowledge accumulates across runs!)
    if (!cfg_.profile_load.empty()) {
        FILE * f = std::fopen(cfg_.profile_load.c_str(), "rb");
        if (!f) {
            log_message(LogLevel::Warn, "expert-stream: profile not found: " + cfg_.profile_load + "\n");
        } else {
            char magic[4] = {};
            uint32_t nl = 0, ne = 0;
            bool ok = std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "HPRF", 4) == 0 &&
                      std::fread(&nl, 4, 1, f) == 1 && std::fread(&ne, 4, 1, f) == 1 &&
                      (int) nl == n_layers_ && (int) ne == n_experts_;
            std::vector<uint64_t> counts((size_t) total, 0);
            if (ok) ok = std::fread(counts.data(), sizeof(uint64_t), counts.size(), f) == counts.size();
            std::fclose(f);
            if (!ok) {
                log_message(LogLevel::Warn, "expert-stream: invalid profile header in " + cfg_.profile_load + "\n");
            } else {
                for (int i = 0; i < total; ++i) freq_[(size_t) i] = counts[(size_t) i];
                std::vector<int> order((size_t) total);
                std::iota(order.begin(), order.end(), 0);
                std::sort(order.begin(), order.end(), [&](int a, int b) { return counts[(size_t) a] > counts[(size_t) b]; });
                for (int key : order) {
                    if ((int) plan.size() >= target_fill) break;
                    if (counts[(size_t) key] == 0) break;
                    picked[(size_t) key] = 1;
                    plan.push_back(key);
                    ++from_profile;
                }
            }
        }
    }

    // 2. Second priority: fill remaining Arena slots weighted by per-layer routing spread (entropy-aware)
    //    using Haru's learned exp_bias! Spread middle layers (e.g. L10-L17) get more slots than tight tail layers.
    int from_bias = 0;
    if (cfg_.prewarm_bias && (int) plan.size() < target_fill) {
        std::vector<double> spread((size_t) n_layers_, 1.0);
        if (from_profile > 0) {
            for (int l = 0; l < n_layers_; ++l) {
                int nz = 0;
                for (int e = 0; e < n_experts_; ++e) {
                    if (freq_[(size_t) l * (size_t) n_experts_ + (size_t) e] > 0) ++nz;
                }
                if (nz > 0) spread[(size_t) l] = std::max(0.5, (double) nz / (double) n_experts_);
            }
        }
        struct BiasCand { double prio; int key; };
        std::vector<BiasCand> cands;
        cands.reserve((size_t) total);
        for (int l = 0; l < n_layers_; ++l) {
            std::vector<int> v((size_t) n_experts_);
            std::iota(v.begin(), v.end(), 0);
            if (selection_bias_ && (int) lay_[(size_t) l].exp_bias.size() == n_experts_) {
                const auto & b = lay_[(size_t) l].exp_bias;
                std::sort(v.begin(), v.end(), [&](int a, int c) { return b[(size_t) a] > b[(size_t) c]; });
            }
            for (int r = 0; r < n_experts_; ++r) {
                const int key = l * n_experts_ + v[(size_t) r];
                if (picked[(size_t) key]) continue;
                cands.push_back(BiasCand{(double) (r + 1) / spread[(size_t) l], key});
            }
        }
        const size_t need = (size_t) (target_fill - (int) plan.size());
        if (cands.size() > need) {
            std::nth_element(cands.begin(), cands.begin() + (std::ptrdiff_t) need, cands.end(),
                             [](const BiasCand & a, const BiasCand & b) { return a.prio < b.prio; });
            cands.resize(need);
        }
        for (const auto & c : cands) {
            picked[(size_t) c.key] = 1;
            plan.push_back(c.key);
            ++from_bias;
        }
    }

    if (plan.empty()) return;

    // Sort load plan by (layer, expert) for SSD sequential locality during bulk startup load!
    // Leave remaining slots empty so early conversation misses land with zero eviction and empty pre_q_.
    std::vector<int> bias_plan(plan.begin() + from_profile, plan.end());
    std::vector<int> prof_plan(plan.begin(), plan.begin() + from_profile);
    std::sort(bias_plan.begin(), bias_plan.end());
    std::sort(prof_plan.begin(), prof_plan.end());

    int loaded = 0;
    const auto t0 = std::chrono::steady_clock::now();
    {
        std::unique_lock<std::mutex> lk(mu_);
        const auto load_batch = [&](const std::vector<int> & keys) {
            for (int key : keys) {
                const int l = key / n_experts_;
                const int e = key % n_experts_;
                const int s = evict_victim_locked();
                if (s < 0) break;
                enqueue_slot_read_locked(s, l, e, /*urgent=*/true);
                ++loaded;
            }
        };
        load_batch(bias_plan);
        load_batch(prof_plan);
        cv_io_.notify_all();
        cv_done_.wait(lk, [&] {
            for (int s = 0; s < n_slots_; ++s) {
                if (slots_[(size_t) s].state != 0) return false;
            }
            return true;
        });
        publish_ready_locked();
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double gb = (double) ((uint64_t) loaded * slot_stride_) / (double) (1ULL << 30);
    log_message(LogLevel::Info, "Haru-Strata: pre-warmed " + std::to_string(loaded) + "/" + std::to_string(usable) +
                                    " arena slots (" + std::to_string(from_profile) + " profile + " +
                                    std::to_string(from_bias) + " exp_bias, " + std::to_string(gb).substr(0, 4) +
                                    " GiB) in " + std::to_string(sec).substr(0, 4) + " s\n");
}

bool ExpertStreamArena::save_profile(const std::string & path) const {
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const uint32_t nl = (uint32_t) n_layers_;
    const uint32_t ne = (uint32_t) n_experts_;
    bool ok = std::fwrite("HPRF", 1, 4, f) == 4 && std::fwrite(&nl, 4, 1, f) == 1 && std::fwrite(&ne, 4, 1, f) == 1 &&
              std::fwrite(freq_.data(), sizeof(uint64_t), freq_.size(), f) == freq_.size();
    std::fclose(f);
    return ok;
}

void ExpertStreamArena::lru_unlink(int s) {
    Slot & x = slots_[(size_t) s];
    if (x.prev >= 0) slots_[(size_t) x.prev].next = x.next;
    else lru_head_ = x.next;
    if (x.next >= 0) slots_[(size_t) x.next].prev = x.prev;
    else lru_tail_ = x.prev;
    x.prev = x.next = -1;
}

void ExpertStreamArena::lru_front(int s) {
    lru_unlink(s);
    Slot & x = slots_[(size_t) s];
    x.next = lru_head_;
    x.prev = -1;
    if (lru_head_ >= 0) slots_[(size_t) lru_head_].prev = s;
    lru_head_ = s;
    if (lru_tail_ < 0) lru_tail_ = s;
}

void ExpertStreamArena::lru_back(int s) {
    lru_unlink(s);
    Slot & x = slots_[(size_t) s];
    x.prev = lru_tail_;
    x.next = -1;
    if (lru_tail_ >= 0) slots_[(size_t) lru_tail_].next = s;
    lru_tail_ = s;
    if (lru_head_ < 0) lru_head_ = s;
}

int ExpertStreamArena::evict_victim_locked() {
    // Sampled-LFU-LRU: prefer completely free slots first, otherwise inspect up to 16 LRU-tail candidates
    // and evict the one with the lowest activation frequency so hot core Japanese experts are protected!
    int best_s = -1;
    uint64_t best_freq = UINT64_MAX;
    int scanned = 0;
    for (int s = lru_tail_; s >= 0 && scanned < 16; s = slots_[(size_t) s].prev) {
        Slot & x = slots_[(size_t) s];
        if (x.state != 0 || x.pin_gen >= gen_) continue;
        if (x.layer < 0) {
            best_s = s;
            break;
        }
        const size_t key = (size_t) x.layer * (size_t) n_experts_ + (size_t) x.expert;
        const uint64_t f = freq_[key];
        if (best_s < 0 || f < best_freq) {
            best_s = s;
            best_freq = f;
            if (f == 0) break; // cannot beat frequency 0
        }
        ++scanned;
    }
    if (best_s < 0) return -1;
    Slot & v = slots_[(size_t) best_s];
    if (v.layer >= 0) {
        const size_t key = (size_t) v.layer * (size_t) n_experts_ + (size_t) v.expert;
        where_[key] = -1;
        if (smap_host_) {
            smap_host_[key] = 0;
            hmask_host_[key] = 0.0f;
            if (hpen_host_) hpen_host_[key] = -1e4f;
        }
        if (resident_count_ > 0) --resident_count_;
    }
    v.layer = -1;
    v.expert = -1;
    return best_s;
}

void ExpertStreamArena::enqueue_slot_read_locked(int s, int l, int e, bool urgent) {
    Slot & x = slots_[(size_t) s];
    x.layer  = l;
    x.expert = e;
    x.state  = 1;
    x.pin_gen = urgent ? gen_ : 0;
    where_[(size_t) l * (size_t) n_experts_ + (size_t) e] = s;
    ++resident_count_;
    lru_front(s);

    const int parts = (cfd_ >= 0) ? cfg_.split : 3;
    x.pending_parts = parts;
    auto & q = urgent ? urgent_q_ : pre_q_;
    for (int p = 0; p < parts; ++p) {
        q.push_back(IoJob{s, l, e, p, parts, urgent});
    }
}

void ExpertStreamArena::prefetch_experts_locked(int l, const std::vector<int> & experts) {
    if (!cfg_.prefetch || l < 0 || l >= n_layers_) return;
    // Keep prefetch queue bounded so we never starve urgent reads
    if ((int) pre_q_.size() > cfg_.io_threads * 4) return;
    for (int e : experts) {
        if (e < 0 || e >= n_experts_) continue;
        const int key = l * n_experts_ + e;
        if (where_[(size_t) key] >= 0) continue;
        const int s = evict_victim_locked();
        if (s < 0) break;
        enqueue_slot_read_locked(s, l, e, /*urgent=*/false);
    }
}

void ExpertStreamArena::read_job(const IoJob & j) {
    const LayerDesc & d = lay_[(size_t) j.layer];
    uint8_t * dst = slots_[(size_t) j.slot].ptr;
    uint64_t bytes = 0;

    if (cfd_ >= 0) {
        const uint64_t total = slot_stride_;
        const uint64_t a = align_up(total * (uint64_t) j.part / (uint64_t) j.total_parts, 4096);
        const uint64_t b = (j.part + 1 == j.total_parts)
                               ? total
                               : align_up(total * (uint64_t) (j.part + 1) / (uint64_t) j.total_parts, 4096);
        if (b > a) {
            const uint64_t src = d.contig_off + (uint64_t) j.expert * slot_stride_ + a;
            if (!pread_all(cfd_, dst + a, b - a, src)) {
                std::fprintf(stderr, "expert-stream: contiguous pread failed (l=%d e=%d)\n", j.layer, j.expert);
                std::abort();
            }
            bytes = b - a;
        }
    } else {
        uint64_t src = 0, len = 0, off = 0;
        if (j.part == 0) { src = d.g_off + (uint64_t) j.expert * d.g_slice; len = d.g_slice; off = d.off_g; }
        else if (j.part == 1) { src = d.u_off + (uint64_t) j.expert * d.u_slice; len = d.u_slice; off = d.off_u; }
        else { src = d.d_off + (uint64_t) j.expert * d.d_slice; len = d.d_slice; off = d.off_d; }
        if (!pread_all(fd_, dst + off, len, src)) {
            std::fprintf(stderr, "expert-stream: GGUF pread failed (l=%d e=%d part=%d)\n", j.layer, j.expert, j.part);
            std::abort();
        }
        bytes = len;
    }

    bool finished = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        cur_stats_.bytes_read += bytes;
        Slot & x = slots_[(size_t) j.slot];
        if (--x.pending_parts == 0) {
            x.state = 0;
            if (smap_host_ && x.layer >= 0) {
                ready_q_.push_back(ReadySlot{x.layer, x.expert, j.slot});
            }
            finished = true;
        }
    }
    if (finished) cv_done_.notify_all();
}

void ExpertStreamArena::io_worker() {
    for (;;) {
        IoJob job;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_io_.wait(lk, [&] { return stop_ || !urgent_q_.empty() || !pre_q_.empty(); });
            if (stop_) return;
            if (!urgent_q_.empty()) {
                job = urgent_q_.front();
                urgent_q_.pop_front();
            } else {
                job = pre_q_.front();
                pre_q_.pop_front();
            }
        }
        read_job(job);
    }
}

void ExpertStreamArena::route_row(int l, const float * router_logits, int * out_ids, float * out_weights) const {
    const LayerDesc & d = lay_[(size_t) l];

    // Stable softmax of unbiased router logits (matches Qwen35Decoder::experts)
    float mx = router_logits[0];
    for (int e = 1; e < n_experts_; ++e) {
        if (router_logits[e] > mx) mx = router_logits[e];
    }
    std::vector<float> probs((size_t) n_experts_);
    float sum = 0.0f;
    for (int e = 0; e < n_experts_; ++e) {
        probs[(size_t) e] = std::exp(router_logits[e] - mx);
        sum += probs[(size_t) e];
    }
    const float inv_sum = 1.0f / sum;
    for (int e = 0; e < n_experts_; ++e) probs[(size_t) e] *= inv_sum;

    // Selection score: router_logits + exp_bias (when selection_bias_) else probs
    std::vector<int> idx((size_t) n_experts_);
    std::iota(idx.begin(), idx.end(), 0);
    const auto score = [&](int e) -> float {
        return selection_bias_ ? (router_logits[e] + d.exp_bias[(size_t) e]) : probs[(size_t) e];
    };
    std::partial_sort(idx.begin(), idx.begin() + top_k_, idx.end(),
                      [&](int a, int b) {
                          const float sa = score(a), sb = score(b);
                          return sa != sb ? sa > sb : a < b;
                      });

    float wsum = 0.0f;
    for (int k = 0; k < top_k_; ++k) {
        out_ids[k] = idx[(size_t) k];
        out_weights[k] = probs[(size_t) idx[(size_t) k]];
        wsum += out_weights[k];
    }
    if (norm_topk_ && wsum > 0.0f) {
        const float inv = 1.0f / wsum;
        for (int k = 0; k < top_k_; ++k) out_weights[k] *= inv;
    }
}

void ExpertStreamArena::begin_frame() {
    frame_t0_ = std::chrono::steady_clock::now();
    cur_stats_ = FrameStats{};
}

void ExpertStreamArena::end_frame(double dense_ms, double expert_ms) {
    const double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - frame_t0_).count();
    cur_stats_.dense_ms = dense_ms;
    cur_stats_.expert_ms = expert_ms;
    cur_stats_.total_ms = total_ms;
    last_stats_ = cur_stats_;
    ++frame_count_;

    if (cfg_.stats) {
        const int tot = cur_stats_.hits + cur_stats_.misses;
        const double hit_pct = tot > 0 ? 100.0 * (double) cur_stats_.hits / (double) tot : 100.0;
        std::fprintf(stderr,
                     "[Haru-Strata f=%llu] total=%.1fms (dense=%.1f io=%.1f exp=%.1f) | hit=%d/%d (%.1f%%) drop=%d adap=%d | ssd=%.1fMB\n",
                     (unsigned long long) frame_count_, total_ms, dense_ms, cur_stats_.io_wait_ms, expert_ms,
                     cur_stats_.hits, tot, hit_pct, cur_stats_.dropped, cur_stats_.adaptive_saved,
                     (double) cur_stats_.bytes_read / (1024.0 * 1024.0));
    }

    // Inter-frame prefetch: warm layers 0..2 from last frame's routing while waiting for next 133 ms audio chunk
    {
        std::lock_guard<std::mutex> lk(mu_);
        publish_ready_locked();
        if (cfg_.prefetch) {
            for (int l = 0; l < std::min(3, n_layers_); ++l) {
                prefetch_experts_locked(l, prev_chosen_[(size_t) l]);
            }
            cv_io_.notify_all();
        }
        std::lock_guard<std::mutex> glk(g_live_mu);
        update_global_snapshot_locked(dense_ms + expert_ms, false);
    }
    if (!cfg_.profile_save.empty() && cfg_.autosave_every > 0 && (frame_count_ % (uint64_t) cfg_.autosave_every) == 0) {
        save_profile(cfg_.profile_save);
    }
}

std::vector<ExpertStreamArena::ExpertView> ExpertStreamArena::prepare_decode_layer(int l, const float * router_logits) {
    const auto io_t0 = std::chrono::steady_clock::now();

    std::vector<int> ids((size_t) top_k_);
    std::vector<float> weights((size_t) top_k_);
    route_row(l, router_logits, ids.data(), weights.data());

    // Record true activation frequencies for profiling
    for (int k = 0; k < top_k_; ++k) {
        freq_[(size_t) l * (size_t) n_experts_ + (size_t) ids[(size_t) k]]++;
    }

    // Optional Adaptive Top-K (shrink on low-entropy / silence frames)
    int active_k = top_k_;
    if (cfg_.adaptive_topk && active_k > cfg_.min_topk) {
        float cum = 0.0f;
        for (int k = 0; k < top_k_; ++k) {
            cum += weights[(size_t) k];
            if (k + 1 >= cfg_.min_topk && cum >= cfg_.topk_cumprob) {
                active_k = k + 1;
                cur_stats_.adaptive_saved += (top_k_ - active_k);
                break;
            }
        }
    }

    // Deadline pressure calculation
    bool deadline_tight = false;
    if (cfg_.deadline_ms > 0.0) {
        const double elapsed = std::chrono::duration<double, std::milli>(io_t0 - frame_t0_).count();
        const int rem_layers = std::max(1, n_layers_ - l);
        const double rem_budget = cfg_.deadline_ms - elapsed;
        // Consider tight if remaining budget per layer < 1.2 ms (or already past 80% of deadline)
        deadline_tight = (rem_budget / (double) rem_layers) < 1.2 || elapsed > cfg_.deadline_ms * 0.80;
    }

    std::vector<int> kept_ids;
    std::vector<float> kept_weights;
    std::vector<int> kept_slots;
    kept_ids.reserve((size_t) active_k);
    kept_weights.reserve((size_t) active_k);
    kept_slots.reserve((size_t) active_k);

    {
        std::unique_lock<std::mutex> lk(mu_);
        ++gen_;

        // First pass: check which chosen experts are already resident in the Metal Arena
        int resident_hits = 0;
        for (int k = 0; k < active_k; ++k) {
            const int key = l * n_experts_ + ids[(size_t) k];
            if (where_[(size_t) key] >= 0) ++resident_hits;
        }

        // Second pass: pin hits, apply deadline-aware cold-miss dropping if enabled, enqueue urgent reads
        bool enqueued = false;
        for (int k = 0; k < active_k; ++k) {
            const int e = ids[(size_t) k];
            const float w = weights[(size_t) k];
            const int key = l * n_experts_ + e;
            int s = where_[(size_t) key];

            if (s >= 0) {
                // Cache hit (or already being prefetched!)
                slots_[(size_t) s].pin_gen = gen_;
                lru_front(s);
                // If still queued in pre_q_, promote to urgent_q_ so it never waits behind other prefetches
                if (slots_[(size_t) s].state != 0 && !pre_q_.empty()) {
                    for (auto it = pre_q_.begin(); it != pre_q_.end(); ) {
                        if (it->slot == s) {
                            IoJob promoted = *it;
                            promoted.urgent = true;
                            urgent_q_.push_back(promoted);
                            it = pre_q_.erase(it);
                            enqueued = true;
                        } else {
                            ++it;
                        }
                    }
                }
                kept_ids.push_back(e);
                kept_weights.push_back(w);
                kept_slots.push_back(s);
                cur_stats_.hits++;
            } else {
                // Cache miss! Check Deadline-Aware Expert Miss Dropping:
                // Never drop if we would fall below min_topk (accounting for remaining hits).
                const bool can_drop = (cfg_.deadline_ms > 0.0) && (k >= cfg_.min_topk) &&
                                      ((int) kept_ids.size() >= cfg_.min_topk || resident_hits >= cfg_.min_topk) &&
                                      (w < cfg_.drop_weight || deadline_tight);
                if (can_drop) {
                    cur_stats_.dropped++;
                    continue;
                }
                s = evict_victim_locked();
                if (s < 0) {
                    // Wait for a prefetch slot to finish so we can evict it
                    cv_done_.wait(lk, [&] { return (s = evict_victim_locked()) >= 0; });
                }
                enqueue_slot_read_locked(s, l, e, /*urgent=*/true);
                enqueued = true;
                kept_ids.push_back(e);
                kept_weights.push_back(w);
                kept_slots.push_back(s);
                cur_stats_.misses++;
            }
        }

        // Queue temporal prefetch for next layer while we wait / while GPU computes this layer
        if (cfg_.prefetch && l + 1 < n_layers_ && !prev_chosen_[(size_t) (l + 1)].empty()) {
            prefetch_experts_locked(l + 1, prev_chosen_[(size_t) (l + 1)]);
            enqueued = true;
        }
        if (enqueued) cv_io_.notify_all();

        // Wait until all kept slots for THIS layer are ready (state == 0)
        cv_done_.wait(lk, [&] {
            for (int s : kept_slots) {
                if (slots_[(size_t) s].state != 0) return false;
            }
            return true;
        });
    }

    // Update temporal routing memory for next frame
    prev_chosen_[(size_t) l] = ids;

    // Renormalize weights if any experts were dropped or adaptive-trimmed
    if (norm_topk_ && (int) kept_weights.size() < top_k_) {
        float sum = 0.0f;
        for (float w : kept_weights) sum += w;
        if (sum > 0.0f) {
            const float inv = 1.0f / sum;
            for (float & w : kept_weights) w *= inv;
        }
    }

    const LayerDesc & d = lay_[(size_t) l];
    std::vector<ExpertView> views(kept_ids.size());
    for (size_t i = 0; i < kept_ids.size(); ++i) {
        const int e = kept_ids[i];
        const int s = kept_slots[i];
        ExpertView & v = views[i];
        v.expert_id  = e;
        v.slot_id    = s;
        v.weight     = kept_weights[i];
        v.scale_gate = expert_scales_ ? d.scale_gate[(size_t) e] : 1.0f;
        v.scale_up   = expert_scales_ ? d.scale_up[(size_t) e] : 1.0f;
        v.scale_down = expert_scales_ ? d.scale_down[(size_t) e] : 1.0f;
        v.buffer     = slots_[(size_t) s].buffer;
        v.gate_ptr   = slots_[(size_t) s].ptr + d.off_g;
        v.up_ptr     = slots_[(size_t) s].ptr + d.off_u;
        v.down_ptr   = slots_[(size_t) s].ptr + d.off_d;
    }

    cur_stats_.io_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - io_t0).count();
    return views;
}

std::vector<int32_t> ExpertStreamArena::prepare_prefill_layer(int l, const std::vector<int> & unique_experts) {
    std::vector<int32_t> slot_map((size_t) n_experts_, 0);
    if (unique_experts.empty()) return slot_map;

    std::vector<int> wait_slots;
    wait_slots.reserve(unique_experts.size());
    std::vector<int> scratch_loaded;
    scratch_loaded.reserve(unique_experts.size());

    {
        std::unique_lock<std::mutex> lk(mu_);
        ++gen_;
        if (l == 0) {
            // Keep cold scratch slots across prefills, pruning any slot later promoted to a hot conversation expert
            prefill_scratch_.erase(std::remove_if(prefill_scratch_.begin(), prefill_scratch_.end(), [&](int cand) {
                const Slot & cs = slots_[(size_t) cand];
                if (cs.layer < 0) return false;
                const size_t old_key = (size_t) cs.layer * (size_t) n_experts_ + (size_t) cs.expert;
                return freq_[old_key] > 0;
            }), prefill_scratch_.end());
        }

        // Pass 1: pin all already-resident experts first so Pass 2 never touches them
        std::vector<int> to_load;
        to_load.reserve(unique_experts.size());
        bool enqueued = false;
        for (int e : unique_experts) {
            if (e < 0 || e >= n_experts_) continue;
            const size_t key = (size_t) l * (size_t) n_experts_ + (size_t) e;
            const int s = where_[key];
            if (s >= 0) {
                slots_[(size_t) s].pin_gen = gen_;
                if (slots_[(size_t) s].state != 0 && !pre_q_.empty()) {
                    for (auto it = pre_q_.begin(); it != pre_q_.end(); ) {
                        if (it->slot == s) {
                            IoJob promoted = *it;
                            promoted.urgent = true;
                            urgent_q_.push_back(promoted);
                            it = pre_q_.erase(it);
                            enqueued = true;
                        } else {
                            ++it;
                        }
                    }
                }
                slot_map[(size_t) e] = s;
                wait_slots.push_back(s);
            } else {
                to_load.push_back(e);
            }
        }

        // Pass 2: Scratch-Band Exact Prefill — reuse <=256 cold scratch slots across layers so one-time text-prompt
        // misses NEVER evict our pre-warmed/hot conversation Arena!
        std::sort(to_load.begin(), to_load.end());
        size_t scratch_cursor = 0;
        for (int e : to_load) {
            int s = -1;
            while (scratch_cursor < prefill_scratch_.size()) {
                const int cand = prefill_scratch_[scratch_cursor++];
                Slot & cs = slots_[(size_t) cand];
                if (cs.state != 0 || cs.pin_gen >= gen_) continue;
                if (cs.layer >= 0) {
                    const size_t old_key = (size_t) cs.layer * (size_t) n_experts_ + (size_t) cs.expert;
                    if (freq_[old_key] > 0) continue; // promoted to hot conversation expert; protect it!
                    where_[old_key] = -1;
                    if (smap_host_) {
                        smap_host_[old_key] = 0;
                        hmask_host_[old_key] = 0.0f;
                        if (hpen_host_) hpen_host_[old_key] = -1e4f;
                    }
                    if (resident_count_ > 0) --resident_count_;
                    cs.layer = -1;
                    cs.expert = -1;
                }
                s = cand;
                break;
            }
            if (s < 0) {
                s = evict_victim_locked();
                if (s < 0) {
                    cv_done_.wait(lk, [&] { return (s = evict_victim_locked()) >= 0; });
                }
                prefill_scratch_.push_back(s);
                scratch_cursor = prefill_scratch_.size();
            }
            enqueue_slot_read_locked(s, l, e, /*urgent=*/true);
            enqueued = true;
            slot_map[(size_t) e] = s;
            wait_slots.push_back(s);
            scratch_loaded.push_back(s);
        }
        if (enqueued) cv_io_.notify_all();

        cv_done_.wait(lk, [&] {
            for (int s : wait_slots) {
                if (slots_[(size_t) s].state != 0) return false;
            }
            return true;
        });
        publish_ready_locked();
        // Keep one-time prefill scratch slots at LRU tail so hot conversation experts remain protected
        for (int s : scratch_loaded) {
            lru_back(s);
        }
    }
    return slot_map;
}

ExpertStreamArena::ExpertView ExpertStreamArena::fetch_expert(int l, int e) {
    int s = -1;
    {
        std::unique_lock<std::mutex> lk(mu_);
        ++gen_;
        const int key = l * n_experts_ + e;
        freq_[(size_t) key]++;
        s = where_[(size_t) key];
        if (s >= 0) {
            slots_[(size_t) s].pin_gen = gen_;
            lru_front(s);
        } else {
            s = evict_victim_locked();
            if (s < 0) {
                cv_done_.wait(lk, [&] { return (s = evict_victim_locked()) >= 0; });
            }
            enqueue_slot_read_locked(s, l, e, /*urgent=*/true);
            cv_io_.notify_all();
        }
        cv_done_.wait(lk, [&] { return slots_[(size_t) s].state == 0; });
        publish_ready_locked();
    }
    const LayerDesc & d = lay_[(size_t) l];
    ExpertView v;
    v.expert_id  = e;
    v.slot_id    = s;
    v.weight     = 1.0f;
    v.scale_gate = expert_scales_ ? d.scale_gate[(size_t) e] : 1.0f;
    v.scale_up   = expert_scales_ ? d.scale_up[(size_t) e] : 1.0f;
    v.scale_down = expert_scales_ ? d.scale_down[(size_t) e] : 1.0f;
    v.buffer     = slots_[(size_t) s].buffer;
    v.gate_ptr   = slots_[(size_t) s].ptr + d.off_g;
    v.up_ptr     = slots_[(size_t) s].ptr + d.off_u;
    v.down_ptr   = slots_[(size_t) s].ptr + d.off_d;
    return v;
}

void ExpertStreamArena::release_layer() {
    std::lock_guard<std::mutex> lk(mu_);
    ++gen_;
}

void ExpertStreamArena::turbo_prepare_frame() {
    frame_t0_ = std::chrono::steady_clock::now();
    cur_stats_ = FrameStats{};
    std::lock_guard<std::mutex> lk(mu_);
    publish_ready_locked();
    // Pin all currently mapped slots so background I/O cannot overwrite them during this GPU frame
    ++gen_;
}

void ExpertStreamArena::turbo_commit_frame(const std::vector<int32_t> & chosen_all,
                                           const std::vector<float> & weights_all, int k_per_layer, double gpu_ms) {
    // Fast-path for Dual-Tier 100% Resident mode: 0% expert drop, 0 SSD I/O, update profile & telemetry only!
    if (cold_tier_active()) {
        const int k_stride = std::max(top_k_, k_per_layer);
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (int l = 0; l < n_layers_; ++l) {
                for (int k = 0; k < top_k_; ++k) {
                    const size_t idx = (size_t) l * (size_t) k_stride + (size_t) k;
                    const int e = chosen_all[idx];
                    if (e < 0 || e >= n_experts_) continue;
                    const size_t key = (size_t) l * (size_t) n_experts_ + (size_t) e;
                    freq_[key]++;
                    if (smap_host_[key] > 0) cur_stats_.hits++;
                    else cur_stats_.misses++;
                }
            }
            cur_stats_.weight_cov = 1.0;
        }
        const double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - frame_t0_).count();
        cur_stats_.io_wait_ms = 0.0;
        cur_stats_.expert_ms = gpu_ms;
        cur_stats_.total_ms = total_ms;
        last_stats_ = cur_stats_;
        ++frame_count_;
        {
            std::lock_guard<std::mutex> lk(mu_);
            std::lock_guard<std::mutex> glk(g_live_mu);
            update_global_snapshot_locked(gpu_ms, true);
        }
        if (!cfg_.profile_save.empty() && cfg_.autosave_every > 0 && (frame_count_ % (uint64_t) cfg_.autosave_every) == 0) {
            save_profile(cfg_.profile_save);
        }
        if (cfg_.stats) {
            const int tot = cur_stats_.hits + cur_stats_.misses;
            const double nv_pct = tot > 0 ? 100.0 * (double) cur_stats_.hits / (double) tot : 0.0;
            std::fprintf(stderr,
                         "[Haru-100%% f=%llu] total=%.1fms (1-commit GPU=%.1fms) | cov=100.0%% (NVFP4=%.1f%% + Q2_K=%.1f%%) | ssd=0.0MB\n",
                         (unsigned long long) frame_count_, total_ms, gpu_ms, nv_pct, 100.0 - nv_pct);
        }
        return;
    }

    struct Miss { float weight; int rank; int l; int e; };
    std::vector<Miss> misses;
    std::vector<Miss> lookahead;
    misses.reserve(96);
    lookahead.reserve(64);
    const int k_stride = std::max(top_k_, k_per_layer);

    double cov_sum = 0.0;
    int cov_layers = 0;
    double heal_wait_actual_ms = 0.0;

    {
        std::unique_lock<std::mutex> lk(mu_);
        // Publish any slots that finished while GPU was busy
        publish_ready_locked();

        for (int l = 0; l < n_layers_; ++l) {
            double lw_tot = 0.0, lw_hit = 0.0;
            for (int k = 0; k < top_k_; ++k) {
                const size_t idx = (size_t) l * (size_t) k_stride + (size_t) k;
                const int e = chosen_all[idx];
                const float w = idx < weights_all.size() ? weights_all[idx] : 0.0f;
                if (e < 0 || e >= n_experts_) continue;
                lw_tot += (double) w;
                const size_t key = (size_t) l * (size_t) n_experts_ + (size_t) e;
                freq_[key]++;
                const int s = where_[key];
                if (s >= 0 && slots_[(size_t) s].state == 0 && smap_host_[key] == s) {
                    slots_[(size_t) s].pin_gen = gen_;
                    lru_front(s);
                    cur_stats_.hits++;
                    lw_hit += (double) w;
                } else {
                    cur_stats_.misses++;
                    if (s < 0) misses.push_back(Miss{w, k, l, e});
                }
            }
            // Collect lookahead candidates (rank top_k..k_stride-1) that may promote into top-K next frame
            for (int k = top_k_; k < k_stride; ++k) {
                const size_t idx = (size_t) l * (size_t) k_stride + (size_t) k;
                const int e = chosen_all[idx];
                const float w = idx < weights_all.size() ? weights_all[idx] : 0.0f;
                if (e < 0 || e >= n_experts_) continue;
                const size_t key = (size_t) l * (size_t) n_experts_ + (size_t) e;
                if (where_[key] < 0) lookahead.push_back(Miss{w, k, l, e});
            }
            if (lw_tot > 0.0) {
                cov_sum += lw_hit / lw_tot;
                ++cov_layers;
            }
        }
        cur_stats_.weight_cov = cov_layers > 0 ? (cov_sum / (double) cov_layers) : 1.0;

        // Prioritize misses by actual router probability weight (highest impact on accuracy first!)
        std::sort(misses.begin(), misses.end(), [](const Miss & a, const Miss & b) {
            if (a.weight != b.weight) return a.weight > b.weight;
            return a.rank != b.rank ? a.rank < b.rank : a.l < b.l;
        });

        // Coverage-Guarded Sync Heal (Balanced mode): if coverage dipped below threshold, urgently heal top-weight
        // misses within the spare frame budget (up to heal_wait_ms, never exceeding 118ms total frame time).
        const int mode = runtime_mode_.load(std::memory_order_relaxed);
        const double heal_budget = (mode == 2) ? std::max(cfg_.turbo_heal_wait_ms, 28.0) : cfg_.turbo_heal_wait_ms;
        const double elapsed_now = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - frame_t0_).count();
        const double allow_wait = std::min(heal_budget, std::max(0.0, 118.0 - elapsed_now));

        size_t next_miss = 0;
        std::vector<int> urgent_slots;
        if (allow_wait > 2.0 && cur_stats_.weight_cov < (double) cfg_.turbo_heal_cov_thresh && !misses.empty()) {
            // Heal more aggressively when coverage drops sharply (e.g. sudden speech onset on .experts pack!)
            const int max_urgent = (cur_stats_.weight_cov < 0.78) ? 32 : 20;
            urgent_slots.reserve((size_t) max_urgent);
            while (next_miss < misses.size() && (int) urgent_slots.size() < max_urgent) {
                const auto & m = misses[next_miss++];
                const size_t key = (size_t) m.l * (size_t) n_experts_ + (size_t) m.e;
                if (where_[key] >= 0) continue;
                const int s = evict_victim_locked();
                if (s < 0) break;
                enqueue_slot_read_locked(s, m.l, m.e, /*urgent=*/true);
                urgent_slots.push_back(s);
            }
        }

        // Enqueue remaining misses asynchronously in background.
        // Push newest frame's misses to the FRONT of pre_q_ when coverage is low so stale misses never starve fresh speech!
        int queued = 0;
        const bool low_cov = cur_stats_.weight_cov < (double) cfg_.turbo_heal_cov_thresh;
        const int max_q = low_cov ? std::max(cfg_.turbo_bg_max * 2, 96) : cfg_.turbo_bg_max;
        const int q_cap = low_cov ? (cfg_.io_threads * 48) : (cfg_.io_threads * 16);
        if ((int) pre_q_.size() < q_cap) {
            const size_t before_sz = pre_q_.size();
            for (; next_miss < misses.size() && queued < max_q; ++next_miss) {
                const auto & m = misses[next_miss];
                const size_t key = (size_t) m.l * (size_t) n_experts_ + (size_t) m.e;
                if (where_[key] >= 0) continue;
                const int s = evict_victim_locked();
                if (s < 0) break;
                enqueue_slot_read_locked(s, m.l, m.e, /*urgent=*/false);
                ++queued;
            }
            // Move freshly added misses ahead of older frames' queued jobs so live speech heals immediately
            if (low_cov && before_sz > 0 && pre_q_.size() > before_sz) {
                std::rotate(pre_q_.begin(), pre_q_.begin() + (std::ptrdiff_t) before_sz, pre_q_.end());
            }
            // Lookahead Prefetch: use spare background I/O headroom to pre-load highest-weight rank 9..12 candidates!
            if (cfg_.prefetch && !low_cov && !lookahead.empty() && (int) pre_q_.size() < cfg_.io_threads * 6) {
                std::sort(lookahead.begin(), lookahead.end(), [](const Miss & a, const Miss & b) {
                    return a.weight > b.weight;
                });
                int la_queued = 0;
                const int la_cap = 16;
                for (const auto & m : lookahead) {
                    if (la_queued >= la_cap || queued >= max_q) break;
                    const size_t key = (size_t) m.l * (size_t) n_experts_ + (size_t) m.e;
                    if (where_[key] >= 0) continue;
                    const int s = evict_victim_locked();
                    if (s < 0) break;
                    enqueue_slot_read_locked(s, m.l, m.e, /*urgent=*/false);
                    ++la_queued;
                    ++queued;
                }
            }
        }
        if (!urgent_slots.empty() || queued > 0) cv_io_.notify_all();

        if (!urgent_slots.empty()) {
            const auto hw0 = std::chrono::steady_clock::now();
            const auto deadline = hw0 + std::chrono::microseconds((int64_t) (allow_wait * 1000.0));
            cv_done_.wait_until(lk, deadline, [&] {
                for (int s : urgent_slots) {
                    if (slots_[(size_t) s].state != 0) return false;
                }
                return true;
            });
            publish_ready_locked();
            heal_wait_actual_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - hw0).count();
        }
    }

    const double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - frame_t0_).count();
    cur_stats_.io_wait_ms = heal_wait_actual_ms;
    cur_stats_.expert_ms = gpu_ms;
    cur_stats_.total_ms = total_ms;
    last_stats_ = cur_stats_;
    ++frame_count_;

    {
        std::lock_guard<std::mutex> lk(mu_);
        std::lock_guard<std::mutex> glk(g_live_mu);
        update_global_snapshot_locked(gpu_ms, true);
    }

    if (!cfg_.profile_save.empty() && cfg_.autosave_every > 0 && (frame_count_ % (uint64_t) cfg_.autosave_every) == 0) {
        save_profile(cfg_.profile_save);
    }

    if (cfg_.stats) {
        const int tot = cur_stats_.hits + cur_stats_.misses;
        const double hit_pct = tot > 0 ? 100.0 * (double) cur_stats_.hits / (double) tot : 100.0;
        const double cov_pct = 100.0 * cur_stats_.weight_cov;
        std::fprintf(stderr,
                     "[Haru-%s f=%llu] total=%.1fms (1-commit GPU=%.1fms heal=%.1fms) | hit=%d/%d (%.1f%%) cov=%.1f%% | bg_ssd=%.1fMB\n",
                     runtime_mode_.load(std::memory_order_relaxed) == 2 ? "BALANC" : "TURBO ",
                     (unsigned long long) frame_count_, total_ms, gpu_ms, heal_wait_actual_ms,
                     cur_stats_.hits, tot, hit_pct, cov_pct,
                     (double) cur_stats_.bytes_read / (1024.0 * 1024.0));
    }
}
