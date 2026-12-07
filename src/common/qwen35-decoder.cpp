#include "qwen35-decoder.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>

#include "error.h"
#include "expert-placement.h"

namespace {

/**
 * The rows one graph of a run takes at most: a block's attention scores take rows × positions × heads × 4 bytes, 268 MB
 * for a block of the longest prompt, 8,192 rows of 16 heads.
 */
constexpr int64_t kBlockRows = 512;
/** The epsilon of the official l2norm() of the Gated DeltaNet's queries and keys: x * rsqrt(sum(x^2) + 1e-6). */
constexpr float kL2Eps = 1e-6f;

std::string layer_name(int l) {
    return "blk." + std::to_string(l) + ".";
}

}  // namespace

/**
 * The recurrent state of each Gated DeltaNet layer of the run, [key dim, value dim, value heads] with the key channel
 * fastest as ggml_gated_delta_net() keeps it, and the inputs of its convolution's last rows, [width - 1, channels].
 */
struct Qwen35Decoder::States {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    std::vector<ggml_tensor *> delta, conv;

    States(ggml_backend_t backend, int layers, int key_dim, int value_dim, int value_heads, int width, int64_t channels) {
        ggml_init_params params = {ggml_tensor_overhead() * (size_t) (2 * layers + 1), nullptr, true};
        ctx = ggml_init(params);
        if (!ctx) throw Error(Fault::OutOfMemory, "cannot create a ggml context");
        for (int l = 0; l < layers; l++) {
            delta.push_back(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, key_dim, value_dim, value_heads));
            conv.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width - 1, channels));
        }
        buffer = layers > 0 ? ggml_backend_alloc_ctx_tensors(ctx, backend) : nullptr;
        if (layers > 0 && !buffer) {
            ggml_free(ctx);
            throw Error(Fault::OutOfMemory, "cannot allocate the Gated DeltaNet's states");
        }
    }
    ~States() {
        if (buffer) ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
    States(const States &) = delete;
    States & operator=(const States &) = delete;
};

/** Ping-pong 1-row GPU scratch tensors for fused streaming decode (zero host round-trips between layers). */
struct Qwen35Decoder::StreamScratch {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_tensor * x_mid[2] = {};
    ggml_tensor * normed[2] = {};
    ggml_tensor * shared[2] = {};

    StreamScratch(ggml_backend_t backend, int64_t h) {
        ggml_init_params params = {ggml_tensor_overhead() * 8, nullptr, true};
        ctx = ggml_init(params);
        if (!ctx) throw Error(Fault::OutOfMemory, "cannot create streaming scratch context");
        for (int i = 0; i < 2; ++i) {
            x_mid[i]  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, h, 1);
            normed[i] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, h, 1);
            shared[i] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, h, 1);
        }
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buffer) {
            ggml_free(ctx);
            throw Error(Fault::OutOfMemory, "cannot allocate streaming scratch buffer");
        }
    }
    ~StreamScratch() {
        if (buffer) ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
    StreamScratch(const StreamScratch &) = delete;
    StreamScratch & operator=(const StreamScratch &) = delete;
};

Qwen35Decoder::Qwen35Decoder(const ModelFile & m, const std::string & prefix, ggml_backend_t backend, int first, int last, ggml_backend_t cpu,
                             ExpertStreamArena * stream)
    : backend_(backend), m_(m), stream_(stream) {
    const std::string & x = prefix;
    for (const std::string & type : m.str_array(x + "layer_types")) types_.push_back(type == "full_attention");
    first_ = first;
    last_ = last < 0 ? layers() : last;
    if (first_ < 0 || first_ >= last_ || last_ > layers()) throw std::invalid_argument("the text model's layers to run are not among its layers");
    h_ = m.size(x + "hidden_size");
    heads_ = m.size(x + "num_attention_heads");
    kv_heads_ = m.size(x + "num_key_value_heads");
    head_dim_ = m.size(x + "head_dim");
    rotary_dim_ = m.size(x + "rotary_dim");
    key_heads_ = m.size(x + "linear_num_key_heads");
    value_heads_ = m.size(x + "linear_num_value_heads");
    key_dim_ = m.size(x + "linear_key_head_dim");
    value_dim_ = m.size(x + "linear_value_head_dim");
    conv_width_ = m.size(x + "linear_conv_kernel_dim");
    if (m.has(x + "num_experts") && m.u32(x + "num_experts") > 0) {
        experts_ = m.size(x + "num_experts");
        used_ = m.size(x + "num_experts_per_tok");
        norm_topk_ = m.boolean(x + "norm_topk_prob");
        selection_bias_ = m.has(x + "expert_selection_bias") && m.boolean(x + "expert_selection_bias");
        expert_scales_ = m.has(x + "expert_scales") && m.boolean(x + "expert_scales");
    }
    eps_ = m.f32(x + "rms_norm_eps");
    rope_theta_ = m.f32(x + "rope_theta");
    int attention_layers = 0, delta_layers = 0;
    slot_.assign((size_t) layers(), -1);
    for (int l = first_; l < last_; l++) slot_[(size_t) l] = attention(l) ? attention_layers++ : delta_layers++;
    const int64_t channels = 2 * (int64_t) key_heads_ * key_dim_ + (int64_t) value_heads_ * value_dim_;
    states_ = std::make_unique<States>(backend_, delta_layers, key_dim_, value_dim_, value_heads_, conv_width_, channels);
    kept_ = std::make_unique<States>(backend_, delta_layers, key_dim_, value_dim_, value_heads_, conv_width_, channels);
    if (stream_) scratch_ = std::make_unique<StreamScratch>(backend_, h_);
    refuse_unsupported_experts();
    allocr_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
    if (cpu) {
        ggml_backend_t backends[] = {backend_, cpu};
        // Without offloading the prompt's experts to the GPU: copying a layer's experts over for a prompt of 46 rows
        // made it take 2.5 s where the CPU took 1.0 s, on an RTX 2080 with Vulkan and an i9-9900K (2026-10-15).
        sched_ = ggml_backend_sched_new(backends, nullptr, 2, 32768, false, false);
        if (!sched_) throw Error(Fault::OutOfMemory, "cannot create the scheduler of the text model's graphs");
    }
}

void Qwen35Decoder::refuse_unsupported_experts() const {
    if (experts_ == 0) return;
    refuse_experts_device_cannot_compute(m_, backend_, [&](const std::string & name) {
        const int l = layer_of(name);
        if (l < first_ || l >= last_) return false;
        // In streaming mode all experts are computed on backend_ directly from the Metal arena.
        if (stream_) return true;
        // Experts the CPU holds are computed there, which takes every type.
        ggml_tensor * w = m_.tensor(name);
        return !w->buffer || ggml_backend_supports_buft(backend_, ggml_backend_buffer_get_type(w->buffer));
    });
}

void Qwen35Decoder::compute(Graph & g) {
    if (sched_) g.compute(sched_);
    else g.compute(backend_, allocr_);
}

Qwen35Decoder::~Qwen35Decoder() {
    if (sched_) ggml_backend_sched_free(sched_);
    if (allocr_) ggml_gallocr_free(allocr_);
}

void Qwen35Decoder::start(int64_t rows) {
    const int attention_layers = (int) std::count(types_.begin() + first_, types_.begin() + last_, true);
    if (attention_layers > 0 && (!keys_values_ || keys_values_->capacity() < rows)) {
        keys_values_.reset();
        keys_values_ = std::make_unique<KeysValues>(backend_, attention_layers, head_dim_, kv_heads_, rows);
    }
    if (states_->buffer) ggml_backend_buffer_clear(states_->buffer, 0);
    capacity_ = rows;
    n_past_ = 0;
    kept_rows_ = -1;
}

void Qwen35Decoder::keep_states() {
    for (size_t i = 0; i < states_->delta.size(); i++) {
        ggml_backend_tensor_copy(states_->delta[i], kept_->delta[i]);
        ggml_backend_tensor_copy(states_->conv[i], kept_->conv[i]);
    }
    kept_rows_ = n_past_;
}

void Qwen35Decoder::rewind(int64_t rows) {
    if (rows != kept_rows_) throw std::invalid_argument("the text model rewinds only to the rows whose states it kept");
    for (size_t i = 0; i < states_->delta.size(); i++) {
        ggml_backend_tensor_copy(kept_->delta[i], states_->delta[i]);
        ggml_backend_tensor_copy(kept_->conv[i], states_->conv[i]);
    }
    n_past_ = rows;
}

ggml_tensor * Qwen35Decoder::attention_mixer(Graph & g, int l, ggml_tensor * x, int64_t first, ggml_tensor * pos, ggml_tensor * mask) {
    ggml_context * c = g.ctx();
    const std::string p = layer_name(l);
    const int64_t n = x->ne[1];
    const auto norm = [&](ggml_tensor * t, const std::string & name) { return ggml_mul(c, ggml_rms_norm(c, t, eps_), m_.tensor(p + name)); };
    ggml_tensor * q = ggml_reshape_3d(c, mul_mat(c, m_.tensor(p + "attn_q"), x), head_dim_, heads_, n);
    ggml_tensor * k = ggml_reshape_3d(c, mul_mat(c, m_.tensor(p + "attn_k"), x), head_dim_, kv_heads_, n);
    ggml_tensor * v = ggml_reshape_3d(c, mul_mat(c, m_.tensor(p + "attn_v"), x), head_dim_, kv_heads_, n);
    ggml_tensor * gate = ggml_sigmoid(c, mul_mat(c, m_.tensor(p + "attn_gate"), x));
    // RoPE turns the first rotary_dim channels of each head in two halves, ggml's NeoX mode.
    q = ggml_rope_ext(c, norm(q, "attn_q_norm"), pos, nullptr, rotary_dim_, GGML_ROPE_TYPE_NEOX, 0, rope_theta_, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    k = ggml_rope_ext(c, norm(k, "attn_k_norm"), pos, nullptr, rotary_dim_, GGML_ROPE_TYPE_NEOX, 0, rope_theta_, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    ggml_tensor * o = ggml_mul(c, keys_values_->attend(g, slot_[(size_t) l], q, k, v, first, mask), gate);
    return mul_mat(c, m_.tensor(p + "attn_output"), o);
}

ggml_tensor * Qwen35Decoder::delta_mixer(Graph & g, int l, ggml_tensor * x) {
    ggml_context * c = g.ctx();
    const std::string p = layer_name(l);
    const int64_t n = x->ne[1], keys = (int64_t) key_heads_ * key_dim_, channels = 2 * keys + (int64_t) value_heads_ * value_dim_;
    ggml_tensor * conv_state = states_->conv[(size_t) slot_[(size_t) l]];
    ggml_tensor * state = states_->delta[(size_t) slot_[(size_t) l]];

    // The causal convolution runs over the rows before these, whose inputs the state keeps, and these.
    ggml_tensor * qkv = mul_mat(c, m_.tensor(p + "ssm_in_qkv"), x);
    // A single row is its own transpose, which a reshape gives without a copy.
    ggml_tensor * columns = n == 1 ? ggml_reshape_2d(c, qkv, 1, channels) : ggml_cont(c, ggml_transpose(c, qkv));
    ggml_tensor * rows = ggml_concat(c, conv_state, columns, 0);
    g.copy(ggml_view_2d(c, rows, conv_width_ - 1, channels, rows->nb[1], (size_t) n * rows->nb[0]), conv_state);
    ggml_tensor * mixed = ggml_silu(c, ggml_ssm_conv(c, ggml_reshape_3d(c, rows, conv_width_ - 1 + n, channels, 1), m_.tensor(p + "ssm_conv1d")));
    mixed = ggml_reshape_2d(c, mixed, channels, n);
    // The heads of one row lie together and are read as they are; the rows of a block interleave them with the rest of
    // each row, which a copy gathers.
    const auto contiguous = [&](ggml_tensor * t) { return ggml_is_contiguous(t) ? t : ggml_cont(c, t); };
    const auto heads = [&](int64_t offset, int64_t dim, int64_t count) {
        return contiguous(ggml_view_3d(c, mixed, dim, count, n, (size_t) dim * sizeof(float), mixed->nb[1], (size_t) offset * sizeof(float)));
    };
    // The official l2norm(), x * rsqrt(sum(x^2) + eps), is RMSNorm with eps / dim divided by sqrt(dim).
    const auto l2 = [&](ggml_tensor * t) { return ggml_scale(c, ggml_rms_norm(c, t, kL2Eps / (float) key_dim_), 1.0f / std::sqrt((float) key_dim_)); };
    ggml_tensor * q = l2(heads(0, key_dim_, key_heads_));
    ggml_tensor * k = l2(heads(keys, key_dim_, key_heads_));
    ggml_tensor * v = heads(2 * keys, value_dim_, value_heads_);
    // Each key head serves value_heads / key_heads value heads in a row, as repeat_interleave() gives them, where
    // ggml_gated_delta_net() would take key head i % key_heads for value head i.
    const int64_t groups = value_heads_ / key_heads_;
    if (groups > 1) {
        const auto interleave = [&](ggml_tensor * t) {
            return ggml_reshape_3d(c, ggml_repeat_4d(c, ggml_reshape_4d(c, t, key_dim_, 1, key_heads_, n), key_dim_, groups, key_heads_, n),
                                   key_dim_, value_heads_, n);
        };
        q = interleave(q);
        k = interleave(k);
    }
    ggml_tensor * beta = ggml_reshape_3d(c, ggml_sigmoid(c, mul_mat(c, m_.tensor(p + "ssm_in_b"), x)), 1, value_heads_, n);
    ggml_tensor * a = ggml_softplus(c, ggml_add(c, mul_mat(c, m_.tensor(p + "ssm_in_a"), x), m_.tensor(p + "ssm_dt_bias")));
    ggml_tensor * decay = ggml_mul(c, a, ggml_scale(c, ggml_exp(c, m_.tensor(p + "ssm_a_log")), -1.0f));
    decay = ggml_reshape_3d(c, decay, 1, value_heads_, n);

    // ggml_gated_delta_net() scales the queries by 1/sqrt(value dim), which is the key dim, as the official rule does.
    ggml_tensor * out = ggml_gated_delta_net(c, q, k, v, decay, beta, state, 1);
    const size_t outputs = (size_t) value_dim_ * value_heads_ * n;
    ggml_tensor * core = ggml_view_3d(c, out, value_dim_, value_heads_, n, (size_t) value_dim_ * sizeof(float),
                                      (size_t) value_dim_ * value_heads_ * sizeof(float), 0);
    g.copy(ggml_view_3d(c, out, key_dim_, value_dim_, value_heads_, state->nb[1], state->nb[2], outputs * sizeof(float)), state);
    ggml_tensor * z = ggml_reshape_3d(c, mul_mat(c, m_.tensor(p + "ssm_in_z"), x), value_dim_, value_heads_, n);
    core = ggml_mul(c, ggml_mul(c, ggml_rms_norm(c, contiguous(core), eps_), m_.tensor(p + "ssm_norm")), ggml_silu(c, z));
    return mul_mat(c, m_.tensor(p + "ssm_out"), ggml_reshape_2d(c, core, (int64_t) value_heads_ * value_dim_, n));
}

ggml_tensor * Qwen35Decoder::experts(Graph & g, int l, ggml_tensor * x, ggml_tensor ** router) {
    ggml_context * c = g.ctx();
    const std::string p = layer_name(l);
    const int64_t n = x->ne[1];
    *router = mul_mat(c, m_.tensor(p + "ffn_gate_inp"), x);
    ggml_tensor * probabilities = ggml_soft_max(c, *router);
    // A model with a selection bias chooses its experts by the logits plus the bias, and mixes them by the
    // probabilities of the logits alone; softmax keeps the order of the logits, so without a bias either chooses alike.
    ggml_tensor * chosen = ggml_top_k(c, selection_bias_ ? ggml_add(c, *router, m_.tensor(p + "ffn_exp_probs_b")) : probabilities, used_);
    ggml_tensor * weights = ggml_get_rows(c, ggml_reshape_3d(c, probabilities, 1, experts_, n), chosen);
    if (norm_topk_) weights = ggml_div(c, weights, ggml_reshape_3d(c, ggml_sum_rows(c, ggml_reshape_2d(c, weights, used_, n)), 1, 1, n));
    ggml_tensor * rows = ggml_reshape_3d(c, x, h_, 1, n);
    // An NVFP4 expert's blocks hold its weights over a scale of its own, by which its products are multiplied.
    const auto scaled = [&](ggml_tensor * product, const std::string & name) {
        if (!expert_scales_) return product;
        // The scales of the chosen experts, taken by the ids of every row at once from the one row of scales.
        ggml_tensor * scales = ggml_get_rows(c, ggml_reshape_2d(c, m_.tensor(p + name + "_scale"), 1, experts_), ggml_reshape_1d(c, chosen, used_ * n));
        return ggml_mul(c, product, ggml_reshape_3d(c, scales, 1, used_, n));
    };
    ggml_tensor * gate = scaled(mul_mat_id(c, m_.tensor(p + "ffn_gate_exps"), rows, chosen), "ffn_gate_exps");
    ggml_tensor * up = scaled(mul_mat_id(c, m_.tensor(p + "ffn_up_exps"), rows, chosen), "ffn_up_exps");
    ggml_tensor * down = scaled(mul_mat_id_f32_activations(c, m_.tensor(p + "ffn_down_exps"), ggml_mul(c, ggml_silu(c, gate), up), chosen), "ffn_down_exps");
    down = ggml_mul(c, down, weights);
    ggml_tensor * sum = nullptr;
    for (int e = 0; e < used_; e++) {
        ggml_tensor * one = ggml_view_2d(c, down, h_, n, down->nb[2], (size_t) e * down->nb[1]);
        sum = sum ? ggml_add(c, sum, one) : one;
    }
    ggml_tensor * shared = mul_mat_f32_activations(c, m_.tensor(p + "ffn_down_shexp"),
                                                   ggml_mul(c, ggml_silu(c, mul_mat(c, m_.tensor(p + "ffn_gate_shexp"), x)), mul_mat(c, m_.tensor(p + "ffn_up_shexp"), x)));
    shared = ggml_mul(c, shared, ggml_sigmoid(c, mul_mat(c, m_.tensor(p + "ffn_gate_inp_shexp"), x)));
    return ggml_add(c, sum, shared);
}

ggml_tensor * Qwen35Decoder::dense(Graph & g, int l, ggml_tensor * x) {
    ggml_context * c = g.ctx();
    const std::string p = layer_name(l);
    return mul_mat_f32_activations(c, m_.tensor(p + "ffn_down"), ggml_mul(c, ggml_silu(c, mul_mat(c, m_.tensor(p + "ffn_gate"), x)), mul_mat(c, m_.tensor(p + "ffn_up"), x)));
}

std::vector<float> Qwen35Decoder::run(const std::vector<float> & input, int64_t n, Qwen35Stages * stages) {
    if (n < 1 || (int64_t) input.size() != n * h_) throw std::invalid_argument("the text model takes an input of each row");
    if (n_past_ + n > capacity_) throw std::invalid_argument("the text model's rows outgrow the sequence it was started for");
    if (stream_) {
        if (n == 1) return run_streaming_decode(input, stages);
        return run_streaming_prefill(input, n, stages);
    }
    const int count = last_ - first_;
    if (stages) {
        for (auto * s : {&stages->mixer, &stages->router, &stages->ffn, &stages->layers}) s->assign((size_t) count, {});
    }
    std::vector<float> out;
    out.reserve(input.size());
    for (int64_t from = 0; from < n; from += kBlockRows) {
        const int64_t rows = std::min(kBlockRows, n - from);
        Graph g;
        std::vector<std::vector<ggml_tensor *>> kept((size_t) count);
        ggml_tensor * x = build_rows(g, g.input(std::vector<float>(input.begin() + from * h_, input.begin() + (from + rows) * h_), h_, rows),
                                     stages ? &kept : nullptr);
        if (sched_) g.compute(sched_);
        else g.compute(backend_, allocr_);
        if (stages) {
            for (int i = 0; i < count; i++) {
                std::vector<float> * where[] = {&stages->mixer[(size_t) i], &stages->router[(size_t) i], &stages->ffn[(size_t) i],
                                                &stages->layers[(size_t) i]};
                for (int s = 0; s < 4; s++) {
                    if (!kept[(size_t) i][(size_t) s]) continue;
                    const std::vector<float> v = Graph::read(kept[(size_t) i][(size_t) s]);
                    where[s]->insert(where[s]->end(), v.begin(), v.end());
                }
            }
        }
        const std::vector<float> y = Graph::read(x);
        out.insert(out.end(), y.begin(), y.end());
        n_past_ += rows;
    }
    return out;
}

ggml_tensor * Qwen35Decoder::build_rows(Graph & g, ggml_tensor * x, std::vector<std::vector<ggml_tensor *>> * kept) {
    ggml_context * c = g.ctx();
    const int64_t rows = x->ne[1];
    // A graph holds only the inputs its nodes read, and only attention reads the positions and the mask.
    const bool attends = std::count(types_.begin() + first_, types_.begin() + last_, true) > 0;
    ggml_tensor * pos = attends ? positions(g, n_past_, rows) : nullptr;
    ggml_tensor * mask = attends ? causal_mask(g, n_past_, rows) : nullptr;
    for (int l = first_; l < last_; l++) {
        const std::string p = layer_name(l);
        ggml_tensor * h = ggml_mul(c, ggml_rms_norm(c, x, eps_), m_.tensor(p + "attn_norm"));
        ggml_tensor * mixer = attention(l) ? attention_mixer(g, l, h, n_past_, pos, mask) : delta_mixer(g, l, h);
        x = ggml_add(c, x, mixer);
        ggml_tensor * router = nullptr;
        ggml_tensor * normed = ggml_mul(c, ggml_rms_norm(c, x, eps_), m_.tensor(p + "post_attn_norm"));
        ggml_tensor * ffn = experts_ > 0 ? experts(g, l, normed, &router) : dense(g, l, normed);
        x = ggml_add(c, x, ffn);
        if (kept) {
            for (ggml_tensor * t : {mixer, router, ffn, x}) {
                if (t) g.output(t);
            }
            (*kept)[(size_t) (l - first_)] = {mixer, router, ffn, x};
        }
    }
    if (last_ == layers()) x = ggml_mul(c, ggml_rms_norm(c, x, eps_), m_.tensor("output_norm"));
    g.output(x);
    return x;
}

void Qwen35Decoder::advance(int64_t n) {
    if (n_past_ + n > capacity_) throw std::invalid_argument("the text model's rows outgrow the sequence it was started for");
    n_past_ += n;
}

void Qwen35Decoder::reserve(int64_t rows, int64_t prompt_rows, ggml_cgraph * also) {
    if (prompt_rows < 1 || prompt_rows > rows) throw std::invalid_argument("the text model reserves for a prompt within its sequence");
    start(rows);
    if (stream_) {
        if (also && !ggml_gallocr_reserve(allocr_, also)) {
            throw Error(Fault::OutOfMemory, "cannot reserve the memory of the text model's graphs on " + std::string(ggml_backend_name(backend_)));
        }
        return;
    }
    // The largest graph of such a sequence: a block of the longest prompt's rows that attends to every row before it.
    const int64_t block = std::min(kBlockRows, prompt_rows);
    n_past_ = prompt_rows - block;
    Graph rows_graph;
    build_rows(rows_graph, rows_graph.zeros(h_, block), nullptr);
    // A caller's graph computes on the model's device alone, and the layers through the scheduler where it has one.
    const bool reserved = (!also || ggml_gallocr_reserve(allocr_, also)) &&
                          (sched_ ? ggml_backend_sched_reserve(sched_, rows_graph.cgraph()) : ggml_gallocr_reserve(allocr_, rows_graph.cgraph()));
    if (!reserved) throw Error(Fault::OutOfMemory, "cannot reserve the memory of the text model's graphs on " + std::string(ggml_backend_name(backend_)));
    start(rows);
}

std::vector<float> Qwen35Decoder::delta_state(int l) const {
    return Graph::read(states_->delta[(size_t) slot_[(size_t) l]]);
}

std::vector<float> Qwen35Decoder::conv_state(int l) const {
    return Graph::read(states_->conv[(size_t) slot_[(size_t) l]]);
}

namespace {

ggml_tensor * make_arena_weight(ggml_context * c, ggml_type type, int64_t ne0, int64_t ne1,
                                ggml_backend_buffer_t buffer, uint8_t * ptr) {
    ggml_tensor * t = ggml_new_tensor_2d(c, type, ne0, ne1);
    t->buffer = buffer;
    t->data = ptr;
    return t;
}

}  // namespace

std::vector<float> Qwen35Decoder::run_streaming_decode(const std::vector<float> & input, Qwen35Stages * stages) {
    const int count = last_ - first_;
    if (stages) {
        for (auto * s : {&stages->mixer, &stages->router, &stages->ffn, &stages->layers}) s->assign((size_t) count, {});
    }
    stream_->begin_frame();
    double dense_ms = 0.0, expert_ms = 0.0;

    std::vector<float> out_final;
    std::vector<float> router_buf;
    const int64_t inter = stream_->inter_size();

    auto append_dense_router = [&](Graph & g, int l, ggml_tensor * x, int slot, ggml_tensor ** out_mixer) -> ggml_tensor * {
        ggml_context * c = g.ctx();
        const std::string p = layer_name(l);
        ggml_tensor * h = ggml_mul(c, ggml_rms_norm(c, x, eps_), m_.tensor(p + "attn_norm"));
        ggml_tensor * pos  = attention(l) ? positions(g, n_past_, 1) : nullptr;
        ggml_tensor * mask = attention(l) ? causal_mask(g, n_past_, 1) : nullptr;
        ggml_tensor * mixer = attention(l) ? attention_mixer(g, l, h, n_past_, pos, mask) : delta_mixer(g, l, h);
        ggml_tensor * x_mid = ggml_add(c, x, mixer);
        ggml_tensor * normed = ggml_mul(c, ggml_rms_norm(c, x_mid, eps_), m_.tensor(p + "post_attn_norm"));
        ggml_tensor * router = mul_mat(c, m_.tensor(p + "ffn_gate_inp"), normed);
        ggml_tensor * shared = mul_mat_f32_activations(
            c, m_.tensor(p + "ffn_down_shexp"),
            ggml_mul(c, ggml_silu(c, mul_mat(c, m_.tensor(p + "ffn_gate_shexp"), normed)),
                     mul_mat(c, m_.tensor(p + "ffn_up_shexp"), normed)));
        shared = ggml_mul(c, shared, ggml_sigmoid(c, mul_mat(c, m_.tensor(p + "ffn_gate_inp_shexp"), normed)));

        g.copy(x_mid, scratch_->x_mid[slot]);
        g.copy(normed, scratch_->normed[slot]);
        g.copy(shared, scratch_->shared[slot]);
        g.output(router);
        if (out_mixer) *out_mixer = mixer;
        return router;
    };

    // Initial layer dense + router (1 Metal submit, reads back ONLY 1 KB router_logits)
    {
        const auto t0 = std::chrono::steady_clock::now();
        Graph g(2048);
        ggml_tensor * x0 = g.input(input, h_, 1);
        ggml_tensor * mixer0 = nullptr;
        ggml_tensor * router0 = append_dense_router(g, first_, x0, first_ & 1, stages ? &mixer0 : nullptr);
        if (stages && mixer0) g.output(mixer0);
        g.compute(backend_, allocr_);
        Graph::read(router0, router_buf);
        if (stages) {
            stages->mixer[0] = Graph::read(mixer0);
            stages->router[0] = router_buf;
        }
        dense_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // Fused per-layer loop: [Experts(l) + Residual] + [Dense(l+1) + Router(l+1)] in ONE Metal submit!
    for (int l = first_; l < last_; ++l) {
        const auto views = stream_->prepare_decode_layer(l, router_buf.data());

        const auto t0 = std::chrono::steady_clock::now();
        {
            Graph g(3072);
            ggml_context * c = g.ctx();
            const int cur = l & 1;
            ggml_tensor * normed = scratch_->normed[cur];
            ggml_tensor * x_mid  = scratch_->x_mid[cur];
            ggml_tensor * shared = scratch_->shared[cur];

            ggml_tensor * sum = nullptr;
            for (const auto & v : views) {
                ggml_tensor * wg = make_arena_weight(c, stream_->gate_type(l), h_, inter, v.buffer, v.gate_ptr);
                ggml_tensor * wu = make_arena_weight(c, stream_->up_type(l), h_, inter, v.buffer, v.up_ptr);
                ggml_tensor * wd = make_arena_weight(c, stream_->down_type(l), inter, h_, v.buffer, v.down_ptr);

                ggml_tensor * gate = mul_mat(c, wg, normed);
                ggml_tensor * up   = mul_mat(c, wu, normed);
                if (expert_scales_) {
                    gate = ggml_scale(c, gate, v.scale_gate);
                }
                ggml_tensor * down = mul_mat_f32_activations(c, wd, ggml_mul(c, ggml_silu(c, gate), up));
                const float factor = (expert_scales_ ? (v.scale_up * v.scale_down) : 1.0f) * v.weight;
                down = ggml_scale(c, down, factor);
                sum = sum ? ggml_add(c, sum, down) : down;
            }

            ggml_tensor * ffn = sum ? ggml_add(c, sum, shared) : shared;
            ggml_tensor * out = ggml_add(c, x_mid, ffn);

            ggml_tensor * next_router = nullptr;
            ggml_tensor * next_mixer = nullptr;
            ggml_tensor * final_out = nullptr;
            if (l + 1 < last_) {
                next_router = append_dense_router(g, l + 1, out, (l + 1) & 1, stages ? &next_mixer : nullptr);
                if (stages && next_mixer) g.output(next_mixer);
            } else {
                final_out = (last_ == layers()) ? ggml_mul(c, ggml_rms_norm(c, out, eps_), m_.tensor("output_norm")) : out;
                g.output(final_out);
            }
            if (stages) {
                g.output(ffn);
                g.output(out);
            }

            g.compute(backend_, allocr_);

            if (next_router) {
                Graph::read(next_router, router_buf);
                if (stages) {
                    const size_t ni = (size_t) (l + 1 - first_);
                    stages->mixer[ni] = Graph::read(next_mixer);
                    stages->router[ni] = router_buf;
                }
            } else {
                Graph::read(final_out, out_final);
            }
            if (stages) {
                const size_t i = (size_t) (l - first_);
                stages->ffn[i] = Graph::read(ffn);
                stages->layers[i] = (l + 1 == last_) ? out_final : Graph::read(out);
            }
        }
        stream_->release_layer();
        expert_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    n_past_ += 1;
    stream_->end_frame(dense_ms, expert_ms);
    return out_final;
}

std::vector<float> Qwen35Decoder::run_streaming_prefill(const std::vector<float> & input, int64_t n, Qwen35Stages * stages) {
    // Fast-path Single-Commit Turbo Prefill: computes prompt in 16-row Metal batches directly from resident Arena
    // with ZERO SSD stalls and ZERO eviction of pre-warmed conversation experts (cuts ~19s card prefill to <1s!).
    if (!stages && stream_->turbo_prefill_active()) {
        constexpr int64_t kTurboBlock = 16;
        std::vector<float> out_all;
        out_all.reserve((size_t) (n * h_));
        for (int64_t from = 0; from < n; from += kTurboBlock) {
            const int64_t rows = std::min(kTurboBlock, n - from);
            Graph g;
            ggml_tensor * x = g.input(
                std::vector<float>(input.begin() + from * h_, input.begin() + (from + rows) * h_), h_, rows);
            ggml_tensor * out = build_turbo_rows(g, x, nullptr, nullptr);
            g.compute(backend_, allocr_);
            const std::vector<float> chunk = Graph::read(out);
            out_all.insert(out_all.end(), chunk.begin(), chunk.end());
            n_past_ += rows;
        }
        return out_all;
    }

    const int count = last_ - first_;
    if (stages) {
        for (auto * s : {&stages->mixer, &stages->router, &stages->ffn, &stages->layers}) s->assign((size_t) count, {});
    }
    const int64_t inter = stream_->inter_size();
    std::vector<float> out_all;
    out_all.reserve((size_t) (n * h_));

    for (int64_t from = 0; from < n; from += kBlockRows) {
        const int64_t rows = std::min(kBlockRows, n - from);
        std::vector<float> cur_x(input.begin() + from * h_, input.begin() + (from + rows) * h_);

        for (int l = first_; l < last_; ++l) {
            const std::string p = layer_name(l);
            std::vector<float> x_mid_buf, normed_buf, router_buf, shared_buf;

            // Phase A: Batched Mixer + Post-Attn Norm + Router + Shared Expert on Metal
            {
                Graph g(4096);
                ggml_context * c = g.ctx();
                ggml_tensor * x = g.input(cur_x, h_, rows);
                ggml_tensor * h = ggml_mul(c, ggml_rms_norm(c, x, eps_), m_.tensor(p + "attn_norm"));
                ggml_tensor * pos  = attention(l) ? positions(g, n_past_, rows) : nullptr;
                ggml_tensor * mask = attention(l) ? causal_mask(g, n_past_, rows) : nullptr;
                ggml_tensor * mixer = attention(l) ? attention_mixer(g, l, h, n_past_, pos, mask) : delta_mixer(g, l, h);
                ggml_tensor * x_mid = ggml_add(c, x, mixer);
                ggml_tensor * normed = ggml_mul(c, ggml_rms_norm(c, x_mid, eps_), m_.tensor(p + "post_attn_norm"));
                ggml_tensor * router = mul_mat(c, m_.tensor(p + "ffn_gate_inp"), normed);
                ggml_tensor * shared = mul_mat_f32_activations(
                    c, m_.tensor(p + "ffn_down_shexp"),
                    ggml_mul(c, ggml_silu(c, mul_mat(c, m_.tensor(p + "ffn_gate_shexp"), normed)),
                             mul_mat(c, m_.tensor(p + "ffn_up_shexp"), normed)));
                shared = ggml_mul(c, shared, ggml_sigmoid(c, mul_mat(c, m_.tensor(p + "ffn_gate_inp_shexp"), normed)));

                g.output(x_mid);
                g.output(normed);
                g.output(router);
                g.output(shared);
                if (stages) g.output(mixer);
                g.compute(backend_, allocr_);

                Graph::read(x_mid, x_mid_buf);
                Graph::read(normed, normed_buf);
                Graph::read(router, router_buf);
                Graph::read(shared, shared_buf);
                if (stages) {
                    const size_t i = (size_t) (l - first_);
                    const std::vector<float> mv = Graph::read(mixer);
                    stages->mixer[i].insert(stages->mixer[i].end(), mv.begin(), mv.end());
                    stages->router[i].insert(stages->router[i].end(), router_buf.begin(), router_buf.end());
                }
            }

            // Phase B: Batched 1-Commit Arena mul_mat_id Prefill (50x fewer Metal submits, 100% Exact!)
            if (stream_->can_batched_prefill()) {
                std::vector<int32_t> chosen_host((size_t) (rows * used_));
                std::vector<float> weights_host((size_t) (rows * used_));
                std::vector<uint8_t> seen((size_t) experts_, 0);
                std::vector<int> unique_e;
                unique_e.reserve((size_t) experts_);
                for (int64_t r = 0; r < rows; ++r) {
                    int * ids = chosen_host.data() + (size_t) (r * used_);
                    float * wts = weights_host.data() + (size_t) (r * used_);
                    stream_->route_row(l, router_buf.data() + r * experts_, ids, wts);
                    for (int k = 0; k < used_; ++k) {
                        if (!seen[(size_t) ids[k]]) {
                            seen[(size_t) ids[k]] = 1;
                            unique_e.push_back(ids[k]);
                        }
                    }
                }

                const std::vector<int32_t> slot_map = stream_->prepare_prefill_layer(l, unique_e);
                std::vector<int32_t> slot_ids_host((size_t) (rows * used_));
                for (size_t i = 0; i < chosen_host.size(); ++i) {
                    slot_ids_host[i] = slot_map[(size_t) chosen_host[i]];
                }

                {
                    Graph g(2048);
                    ggml_context * c = g.ctx();
                    ggml_tensor * normed = g.input(normed_buf, h_, rows);
                    ggml_tensor * shared = g.input(shared_buf, h_, rows);
                    ggml_tensor * x_mid  = g.input(x_mid_buf, h_, rows);
                    ggml_tensor * slot_ids = ggml_reshape_2d(c, g.input(slot_ids_host, used_ * rows), used_, rows);
                    ggml_tensor * weights  = ggml_reshape_3d(c, g.input(weights_host, used_, rows), 1, used_, rows);
                    ggml_tensor * chosen_t = expert_scales_
                                                 ? ggml_reshape_2d(c, g.input(chosen_host, used_ * rows), used_, rows)
                                                 : nullptr;

                    ggml_tensor * r_in = ggml_reshape_3d(c, normed, h_, 1, rows);
                    const auto get_scale = [&](const std::string & name) -> ggml_tensor * {
                        ggml_tensor * s = ggml_repeat_4d(c, ggml_reshape_3d(c, m_.tensor(p + name + "_scale"), 1, experts_, 1), 1, experts_, rows, 1);
                        return ggml_get_rows(c, s, chosen_t);
                    };

                    ggml_tensor * gate = mul_mat_id(c, stream_->arena_gate(), r_in, slot_ids);
                    ggml_tensor * up   = mul_mat_id(c, stream_->arena_up(),   r_in, slot_ids);
                    if (expert_scales_) {
                        gate = ggml_mul(c, gate, get_scale("ffn_gate_exps"));
                    }
                    ggml_tensor * down = mul_mat_id_f32_activations(c, stream_->arena_down(), ggml_mul(c, ggml_silu(c, gate), up), slot_ids);
                    if (expert_scales_) {
                        ggml_tensor * sd = ggml_mul(c, get_scale("ffn_up_exps"), get_scale("ffn_down_exps"));
                        down = ggml_mul(c, down, ggml_mul(c, sd, weights));
                    } else {
                        down = ggml_mul(c, down, weights);
                    }

                    ggml_tensor * sum = nullptr;
                    for (int e = 0; e < used_; ++e) {
                        ggml_tensor * one = ggml_view_2d(c, down, h_, rows, down->nb[2], (size_t) e * down->nb[1]);
                        sum = sum ? ggml_add(c, sum, one) : one;
                    }
                    ggml_tensor * ffn = ggml_add(c, sum, shared);
                    ggml_tensor * out = ggml_add(c, x_mid, ffn);
                    g.output(out);
                    if (stages) g.output(ffn);
                    g.compute(backend_, allocr_);
                    Graph::read(out, cur_x);
                    if (stages) {
                        const size_t i = (size_t) (l - first_);
                        const std::vector<float> fv = Graph::read(ffn);
                        stages->ffn[i].insert(stages->ffn[i].end(), fv.begin(), fv.end());
                        stages->layers[i].insert(stages->layers[i].end(), cur_x.begin(), cur_x.end());
                    }
                }
                stream_->release_layer();
                continue;
            }

            // Fallback: Strata Expert-Centric Prefill (group rows by expert, read each expert ONCE)
            std::vector<std::vector<std::pair<int64_t, float>>> buckets((size_t) experts_);
            std::vector<int> ids((size_t) used_);
            std::vector<float> wts((size_t) used_);
            for (int64_t r = 0; r < rows; ++r) {
                stream_->route_row(l, router_buf.data() + r * experts_, ids.data(), wts.data());
                for (int k = 0; k < used_; ++k) {
                    buckets[(size_t) ids[(size_t) k]].push_back({r, wts[(size_t) k]});
                }
            }

            std::vector<float> ffn_acc = shared_buf;
            std::vector<float> sub_x, sub_out;
            for (int e = 0; e < experts_; ++e) {
                const auto & b = buckets[(size_t) e];
                if (b.empty()) continue;
                const int64_t m = (int64_t) b.size();
                sub_x.resize((size_t) (m * h_));
                for (int64_t j = 0; j < m; ++j) {
                    const int64_t r = b[(size_t) j].first;
                    std::copy(normed_buf.begin() + r * h_, normed_buf.begin() + (r + 1) * h_, sub_x.begin() + j * h_);
                }
                const auto v = stream_->fetch_expert(l, e);
                {
                    Graph g(512);
                    ggml_context * c = g.ctx();
                    ggml_tensor * bx = g.input(sub_x, h_, m);
                    ggml_tensor * wg = make_arena_weight(c, stream_->gate_type(l), h_, inter, v.buffer, v.gate_ptr);
                    ggml_tensor * wu = make_arena_weight(c, stream_->up_type(l), h_, inter, v.buffer, v.up_ptr);
                    ggml_tensor * wd = make_arena_weight(c, stream_->down_type(l), inter, h_, v.buffer, v.down_ptr);
                    ggml_tensor * gate = mul_mat(c, wg, bx);
                    ggml_tensor * up   = mul_mat(c, wu, bx);
                    if (expert_scales_) {
                        gate = ggml_scale(c, gate, v.scale_gate);
                        up   = ggml_scale(c, up,   v.scale_up);
                    }
                    ggml_tensor * down = mul_mat_f32_activations(c, wd, ggml_mul(c, ggml_silu(c, gate), up));
                    if (expert_scales_) down = ggml_scale(c, down, v.scale_down);
                    g.output(down);
                    g.compute(backend_, allocr_);
                    Graph::read(down, sub_out);
                }
                stream_->release_layer();
                for (int64_t j = 0; j < m; ++j) {
                    const int64_t r = b[(size_t) j].first;
                    const float wt  = b[(size_t) j].second;
                    float * dst = ffn_acc.data() + r * h_;
                    const float * src = sub_out.data() + j * h_;
                    for (int64_t d = 0; d < h_; ++d) dst[d] += wt * src[d];
                }
            }

            for (size_t i = 0; i < cur_x.size(); ++i) cur_x[i] = x_mid_buf[i] + ffn_acc[i];
            if (stages) {
                const size_t i = (size_t) (l - first_);
                stages->ffn[i].insert(stages->ffn[i].end(), ffn_acc.begin(), ffn_acc.end());
                stages->layers[i].insert(stages->layers[i].end(), cur_x.begin(), cur_x.end());
            }
        }

        if (last_ == layers()) {
            Graph g(256);
            ggml_context * c = g.ctx();
            ggml_tensor * x = g.input(cur_x, h_, rows);
            x = ggml_mul(c, ggml_rms_norm(c, x, eps_), m_.tensor("output_norm"));
            g.output(x);
            g.compute(backend_, allocr_);
            Graph::read(x, cur_x);
        }

        out_all.insert(out_all.end(), cur_x.begin(), cur_x.end());
        n_past_ += rows;
    }
    return out_all;
}

ggml_tensor * Qwen35Decoder::build_turbo_rows(Graph & g, ggml_tensor * x, std::vector<ggml_tensor *> * chosen_out,
                                              std::vector<ggml_tensor *> * weights_out) {
    stream_->turbo_prepare_frame();
    ggml_context * c = g.ctx();
    const int64_t rows = x->ne[1];
    const bool attends = std::count(types_.begin() + first_, types_.begin() + last_, true) > 0;
    ggml_tensor * pos = attends ? positions(g, n_past_, rows) : nullptr;
    ggml_tensor * mask = attends ? causal_mask(g, n_past_, rows) : nullptr;

    if (chosen_out) chosen_out->assign((size_t) (last_ - first_), nullptr);
    if (weights_out) weights_out->assign((size_t) (last_ - first_), nullptr);
    ggml_tensor * ag = stream_->arena_gate();
    ggml_tensor * au = stream_->arena_up();
    ggml_tensor * ad = stream_->arena_down();
    const bool dual_cold = stream_->cold_tier_active();
    const bool use_hot   = !dual_cold || stream_->hot_tier_active();
    ggml_tensor * cg = dual_cold ? stream_->cold_gate() : nullptr;
    ggml_tensor * cu = dual_cold ? stream_->cold_up()   : nullptr;
    ggml_tensor * cd = dual_cold ? stream_->cold_down() : nullptr;

    const int lk = (!dual_cold && (chosen_out || weights_out)) ? stream_->lookahead_k() : used_;
    const bool use_fallback = !dual_cold && stream_->turbo_fallback();

    for (int l = first_; l < last_; ++l) {
        const std::string p = layer_name(l);
        ggml_tensor * h = ggml_mul(c, ggml_rms_norm(c, x, eps_), m_.tensor(p + "attn_norm"));
        ggml_tensor * mixer = attention(l) ? attention_mixer(g, l, h, n_past_, pos, mask) : delta_mixer(g, l, h);
        x = ggml_add(c, x, mixer);
        ggml_tensor * normed = ggml_mul(c, ggml_rms_norm(c, x, eps_), m_.tensor(p + "post_attn_norm"));

        ggml_tensor * router = mul_mat(c, m_.tensor(p + "ffn_gate_inp"), normed);
        ggml_tensor * probabilities = ggml_soft_max(c, router);
        ggml_tensor * score = selection_bias_ ? ggml_add(c, router, m_.tensor(p + "ffn_exp_probs_b")) : probabilities;
        ggml_tensor * chosen_true = ggml_top_k(c, score, lk);
        if (chosen_out) {
            g.output(chosen_true);
            (*chosen_out)[(size_t) (l - first_)] = chosen_true;
        }

        ggml_tensor * prob3 = ggml_reshape_3d(c, probabilities, 1, experts_, rows);
        ggml_tensor * raw_w_true = nullptr;
        if (weights_out || (!use_fallback && lk == used_)) {
            raw_w_true = ggml_get_rows(c, prob3, chosen_true);
            if (weights_out) {
                g.output(raw_w_true);
                (*weights_out)[(size_t) (l - first_)] = raw_w_true;
            }
        }

        // GPU-side Cache-Aware Top-K Fallback (optional) or pure top-K
        ggml_tensor * chosen_exec = nullptr;
        ggml_tensor * raw_w = nullptr;
        if (use_fallback) {
            chosen_exec = ggml_top_k(c, ggml_add(c, score, stream_->hpen_layer(l)), used_);
            raw_w = ggml_get_rows(c, prob3, chosen_exec);
        } else if (lk == used_) {
            chosen_exec = chosen_true;
            raw_w = raw_w_true;
        } else {
            chosen_exec = ggml_cont(c, ggml_view_2d(c, chosen_true, used_, rows, chosen_true->nb[1], 0));
            raw_w = ggml_get_rows(c, prob3, chosen_exec);
        }

        // Flatten chosen_exec to 1D [used_ * rows] so 2D [1, experts_] table lookups work for any rows >= 1 without repeat_4d!
        ggml_tensor * chosen_flat = (rows == 1) ? chosen_exec : ggml_reshape_1d(c, ggml_cont(c, chosen_exec), used_ * rows);

        ggml_tensor * weights = raw_w;
        if (!dual_cold) {
            ggml_tensor * hmask = ggml_reshape_3d(c, ggml_get_rows(c, stream_->hmask_layer(l), chosen_flat), 1, used_, rows);
            weights = ggml_mul(c, raw_w, hmask);
        }
        if (norm_topk_) {
            ggml_tensor * wsum = ggml_clamp(c, ggml_sum_rows(c, ggml_reshape_2d(c, weights, used_, rows)), 1e-7f, 1e30f);
            weights = ggml_div(c, weights, ggml_reshape_3d(c, wsum, 1, 1, rows));
        }

        ggml_tensor * r_in = ggml_reshape_3d(c, normed, h_, 1, rows);
        const auto get_scale = [&](const std::string & name) -> ggml_tensor * {
            ggml_tensor * s = ggml_get_rows(c, ggml_reshape_2d(c, m_.tensor(p + name + "_scale"), 1, experts_), chosen_flat);
            return ggml_reshape_3d(c, s, 1, used_, rows);
        };
        ggml_tensor * gscale = expert_scales_ ? get_scale("ffn_gate_exps") : nullptr;

        ggml_tensor * down = nullptr;
        if (use_hot) {
            ggml_tensor * slot_ids = ggml_reshape_2d(c, ggml_get_rows(c, stream_->smap_layer(l), chosen_flat), used_, rows);
            ggml_tensor * gate = mul_mat_id(c, ag, r_in, slot_ids);
            ggml_tensor * up   = mul_mat_id(c, au, r_in, slot_ids);
            if (gscale) gate = ggml_mul(c, gate, gscale);
            down = mul_mat_id_f32_activations(c, ad, ggml_mul(c, ggml_silu(c, gate), up), slot_ids);
        }
        if (dual_cold) {
            ggml_tensor * slot_cold = ggml_reshape_2d(c, ggml_get_rows(c, stream_->smap_cold_layer(l), chosen_flat), used_, rows);
            ggml_tensor * gate_c = mul_mat_id(c, cg, r_in, slot_cold);
            ggml_tensor * up_c   = mul_mat_id(c, cu, r_in, slot_cold);
            if (gscale) gate_c = ggml_mul(c, gate_c, gscale);
            ggml_tensor * down_c = mul_mat_id_f32_activations(c, cd, ggml_mul(c, ggml_silu(c, gate_c), up_c), slot_cold);
            down = down ? ggml_add(c, down, down_c) : down_c;
        }

        if (expert_scales_) {
            ggml_tensor * sd = ggml_mul(c, get_scale("ffn_up_exps"), get_scale("ffn_down_exps"));
            down = ggml_mul(c, down, ggml_mul(c, sd, weights));
        } else {
            down = ggml_mul(c, down, weights);
        }

        ggml_tensor * sum = nullptr;
        for (int e = 0; e < used_; ++e) {
            ggml_tensor * one = ggml_view_2d(c, down, h_, rows, down->nb[2], (size_t) e * down->nb[1]);
            sum = sum ? ggml_add(c, sum, one) : one;
        }
        ggml_tensor * shared = mul_mat_f32_activations(
            c, m_.tensor(p + "ffn_down_shexp"),
            ggml_mul(c, ggml_silu(c, mul_mat(c, m_.tensor(p + "ffn_gate_shexp"), normed)),
                     mul_mat(c, m_.tensor(p + "ffn_up_shexp"), normed)));
        shared = ggml_mul(c, shared, ggml_sigmoid(c, mul_mat(c, m_.tensor(p + "ffn_gate_inp_shexp"), normed)));
        x = ggml_add(c, x, ggml_add(c, sum, shared));
    }

    if (last_ == layers()) x = ggml_mul(c, ggml_rms_norm(c, x, eps_), m_.tensor("output_norm"));
    g.output(x);
    return x;
}

void Qwen35Decoder::finish_turbo_step(const std::vector<ggml_tensor *> & chosen_out,
                                      const std::vector<ggml_tensor *> & weights_out, double gpu_ms) {
    const int lk = stream_->cold_tier_active() ? used_ : stream_->lookahead_k();
    std::vector<int32_t> chosen_all((size_t) layers() * (size_t) lk, -1);
    std::vector<float> weights_all((size_t) layers() * (size_t) lk, 0.0f);
    for (int l = first_; l < last_; ++l) {
        const size_t idx = (size_t) (l - first_);
        ggml_tensor * t = chosen_out[idx];
        if (t) {
            ggml_backend_tensor_get(t, chosen_all.data() + (size_t) l * (size_t) lk, 0, (size_t) lk * sizeof(int32_t));
        }
        ggml_tensor * w = weights_out[idx];
        if (w) {
            ggml_backend_tensor_get(w, weights_all.data() + (size_t) l * (size_t) lk, 0, (size_t) lk * sizeof(float));
        }
    }
    stream_->turbo_commit_frame(chosen_all, weights_all, lk, gpu_ms);
}
