#include "aether/c_api.h"
#include "aether/engine.hpp"
#include "aether/grammar.hpp"
#include "aether/kv_cache.hpp"
#include "aether/model_loader.hpp"
#include "aether/quantization.hpp"
#include "aether/scheduler.hpp"
#include "aether/speculative.hpp"
#include "aether/tokenizer.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace aether;

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                                      \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " -> " << #cond << "\n"; \
            ++g_failures;                                                                      \
            return;                                                                            \
        }                                                                                      \
    } while (0)

#define EXPECT_NEAR(a, b, tol)                                                                 \
    do {                                                                                       \
        const double _va = static_cast<double>(a);                                             \
        const double _vb = static_cast<double>(b);                                             \
        if (std::fabs(_va - _vb) > static_cast<double>(tol)) {                                 \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " -> |" << _va << " - "   \
                      << _vb << "| > " << (tol) << "\n";                                       \
            ++g_failures;                                                                      \
            return;                                                                            \
        }                                                                                      \
    } while (0)

float cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na == 0.0 || nb == 0.0) return 0.0f;
    return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb)));
}

void test_fp16_conversion() {
    const float samples[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 3.140625f, -42.5f, 1e-4f, 65504.0f};
    for (float v : samples) {
        const uint16_t h = fp32_to_fp16(v);
        const float back = fp16_to_fp32(h);
        const float tol = std::max(1e-5f, std::fabs(v) * 1e-3f);
        EXPECT_NEAR(back, v, tol);
    }
    std::cout << "[PASS] test_fp16_conversion\n";
}

void test_quantization_and_gemv() {
    std::mt19937 rng(12345);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    const std::size_t rows = 64;
    const std::size_t cols = 256;
    std::vector<float> W(rows * cols);
    std::vector<float> x(cols);
    for (float& v : W) v = dist(rng);
    for (float& v : x) v = dist(rng);

    std::vector<float> y_ref(rows, 0.0f);
    for (std::size_t r = 0; r < rows; ++r) {
        float acc = 0.0f;
        for (std::size_t c = 0; c < cols; ++c) acc += W[r * cols + c] * x[c];
        y_ref[r] = acc;
    }

    // Q4_0
    const std::size_t q4_bpr = q4_0_block_count(cols);
    std::vector<BlockQ4_0> W_q4(rows * q4_bpr);
    for (std::size_t r = 0; r < rows; ++r) {
        quantize_row_q4_0(&W[r * cols], &W_q4[r * q4_bpr], cols);
    }
    std::vector<float> y_q4(rows, 0.0f);
    gemv_q4_0_f32(W_q4.data(), x.data(), y_q4.data(), rows, cols);
    const float cos_q4 = cosine_similarity(y_ref, y_q4);
    EXPECT_TRUE(cos_q4 > 0.992f);

    // LUT4 (Core ML / ANE 4-bit palettization parity)
    const std::size_t lut4_bpr = lut4_block_count(cols);
    std::vector<BlockLUT4> W_lut4(rows * lut4_bpr);
    for (std::size_t r = 0; r < rows; ++r) {
        quantize_row_lut4(&W[r * cols], &W_lut4[r * lut4_bpr], cols);
    }
    std::vector<float> y_lut4(rows, 0.0f);
    gemv_lut4_f32(W_lut4.data(), x.data(), y_lut4.data(), rows, cols);
    const float cos_lut4 = cosine_similarity(y_ref, y_lut4);
    EXPECT_TRUE(cos_lut4 > 0.995f);

    // Q8_0 (KV-cache compression)
    std::vector<BlockQ8_0> x_q8(q8_0_block_count(cols));
    quantize_row_q8_0(x.data(), x_q8.data(), cols);
    std::vector<float> x_rec(cols);
    dequantize_row_q8_0(x_q8.data(), x_rec.data(), cols);
    const float cos_q8 = cosine_similarity(x, x_rec);
    EXPECT_TRUE(cos_q8 > 0.9999f);

    std::printf("[PASS] test_quantization_and_gemv (cos_q4=%.5f, cos_lut4=%.5f, cos_q8=%.6f)\n",
                cos_q4, cos_lut4, cos_q8);
}

void test_paged_kv_cache_compression_and_sink_eviction() {
    PagedKVConfig cfg{};
    cfg.num_layers = 2;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 32;
    cfg.page_size = 16;
    cfg.max_pages = 8;
    cfg.sink_pages = 1;

    PagedKVCache kv(cfg);
    const uint32_t kv_dim = cfg.num_kv_heads * cfg.head_dim;

    // Populate 6 full pages (96 tokens) with deterministic patterns so we can verify
    // Attention-Sink retention and recent-window retention after eviction.
    for (uint32_t t = 0; t < 96; ++t) {
        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            std::vector<float> k(kv_dim), v(kv_dim);
            for (uint32_t i = 0; i < kv_dim; ++i) {
                k[i] = std::sin(static_cast<float>(t * 17 + l * 31 + i) * 0.05f);
                v[i] = std::cos(static_cast<float>(t * 13 + l * 29 + i) * 0.07f);
            }
            EXPECT_TRUE(kv.append_layer_kv(l, k.data(), v.data()) == StatusCode::Ok);
        }
        EXPECT_TRUE(kv.commit_token() == StatusCode::Ok);
    }

    const auto before = kv.stats();
    EXPECT_TRUE(before.active_pages == 6);
    EXPECT_TRUE(before.fp16_pages == 6);
    EXPECT_TRUE(before.q8_pages == 0);
    EXPECT_TRUE(before.cached_tokens == 96);

    // Save exact reference query-key dot product on token 5 (inside sink page 0)
    // and token 35 (inside cold middle page 2) before compression.
    std::vector<float> q_head(cfg.head_dim, 0.5f);
    const float dot_t5_fp16 = kv.dot_query_key(0, 5, 0, q_head.data());
    const float dot_t35_fp16 = kv.dot_query_key(0, 35, 0, q_head.data());

    // Compress cold pages, keeping the 2 most recent pages in FP16.
    const uint32_t newly_compressed = kv.compress_cold_pages_to_q8(2);
    EXPECT_TRUE(newly_compressed == 4);

    const auto after_comp = kv.stats();
    EXPECT_TRUE(after_comp.q8_pages == 4);
    EXPECT_TRUE(after_comp.fp16_pages == 2);
    // Q8_0 saves ~46.875% per compressed page (34 bytes vs 64 bytes per 32 elems).
    EXPECT_TRUE(after_comp.memory_bytes < before.memory_bytes * 75 / 100);

    // Verify Q8_0 compressed dot product closely matches FP16.
    const float dot_t5_q8 = kv.dot_query_key(0, 5, 0, q_head.data());
    const float dot_t35_q8 = kv.dot_query_key(0, 35, 0, q_head.data());
    EXPECT_NEAR(dot_t5_fp16, dot_t5_q8, 0.05f);
    EXPECT_NEAR(dot_t35_fp16, dot_t35_q8, 0.05f);

    // Trigger Attention-Sink + Sliding-Window eviction down to 3 pages:
    // Keeps logical page 0 (sink tokens 0..15) + last 2 pages (tokens 64..95).
    const uint32_t evicted_tokens = kv.evict_middle_pages(3);
    EXPECT_TRUE(evicted_tokens == 48); // 3 middle pages * 16 tokens

    const auto after_evict = kv.stats();
    EXPECT_TRUE(after_evict.active_pages == 3);
    EXPECT_TRUE(after_evict.free_pages == 5);
    EXPECT_TRUE(after_evict.cached_tokens == 48);
    EXPECT_TRUE(after_evict.total_seen_tokens == 96);

    // Verify sink token #5 is still at logical index 5!
    const float dot_t5_after_evict = kv.dot_query_key(0, 5, 0, q_head.data());
    EXPECT_NEAR(dot_t5_after_evict, dot_t5_q8, 1e-5f);

    // Verify the final token (originally token 95) now sits at index 47 and matches its pattern.
    std::vector<float> k_last(kv_dim), v_last(kv_dim);
    kv.read_token_kv(0, 47, k_last.data(), v_last.data());
    EXPECT_NEAR(k_last[0], std::sin(static_cast<float>(95 * 17) * 0.05f), 2e-3f);

    std::printf("[PASS] test_paged_kv_cache (fp16_bytes=%llu -> q8_bytes=%llu -> evicted_bytes=%llu)\n",
                static_cast<unsigned long long>(before.memory_bytes),
                static_cast<unsigned long long>(after_comp.memory_bytes),
                static_cast<unsigned long long>(after_evict.memory_bytes));
}

void test_heterogeneous_scheduler() {
    DeviceCapabilities caps{};
    caps.has_ane_vision = true;
    caps.has_ane_prefill = true;
    caps.has_ane_decode = false;
    caps.has_metal_gpu = true;
    caps.preferred_ane_chunk_size = 128;

    HeterogeneousScheduler sched(caps);

    RuntimeTelemetry nominal{};
    nominal.available_memory_bytes = 2048ULL * 1024 * 1024;
    nominal.thermal_state = ThermalState::Nominal;
    nominal.memory_pressure = MemoryPressure::Normal;
    nominal.is_foreground = true;
    nominal.active_kv_pages = 40;

    // 1. Vision -> ANE
    auto p_vis = sched.plan(WorkloadPhase::VisionEncode, 1, nominal);
    EXPECT_TRUE(p_vis.backend == BackendKind::ANE);
    EXPECT_TRUE(p_vis.pacing_delay_ms == 0);

    // 2. Long Prefill -> ANE chunked 128
    auto p_pre = sched.plan(WorkloadPhase::Prefill, 256, nominal);
    EXPECT_TRUE(p_pre.backend == BackendKind::ANE);
    EXPECT_TRUE(p_pre.chunk_size == 128);

    // 3. Decode Nominal -> Metal GPU peak bandwidth
    auto p_dec = sched.plan(WorkloadPhase::Decode, 1, nominal);
    EXPECT_TRUE(p_dec.backend == BackendKind::MetalGPU);
    EXPECT_TRUE(p_dec.pacing_delay_ms == 0);
    EXPECT_TRUE(p_dec.kv_action == KVAction::None);

    // 4. Decode Serious Thermal (no ANE decode) -> Metal GPU duty-cycle paced
    RuntimeTelemetry serious = nominal;
    serious.thermal_state = ThermalState::Serious;
    auto p_ser = sched.plan(WorkloadPhase::Decode, 1, serious);
    EXPECT_TRUE(p_ser.backend == BackendKind::MetalGPU);
    EXPECT_TRUE(p_ser.pacing_delay_ms >= 10);

    // 5. Decode Serious Thermal (with ANE stateful decode) -> ANE
    caps.has_ane_decode = true;
    HeterogeneousScheduler sched_ane_dec(caps);
    auto p_ane_dec = sched_ane_dec.plan(WorkloadPhase::Decode, 1, serious);
    EXPECT_TRUE(p_ane_dec.backend == BackendKind::ANE);

    // 6. Decode Critical Thermal (without ANE decode) -> CPU cooldown
    RuntimeTelemetry critical = nominal;
    critical.thermal_state = ThermalState::Critical;
    auto p_crit = sched.plan(WorkloadPhase::Decode, 1, critical);
    EXPECT_TRUE(p_crit.backend == BackendKind::AccelerateCPU);
    EXPECT_TRUE(p_crit.pacing_delay_ms >= 25);

    // 7. iOS Background -> NEVER MetalGPU
    RuntimeTelemetry bg = nominal;
    bg.is_foreground = false;
    auto p_bg = sched.plan(WorkloadPhase::Decode, 1, bg);
    EXPECT_TRUE(p_bg.backend == BackendKind::AccelerateCPU);

    // 8. Jetsam Memory Governance escalation
    RuntimeTelemetry warn_mem = nominal;
    warn_mem.available_memory_bytes = 400ULL * 1024 * 1024;
    auto p_warn = sched.plan(WorkloadPhase::Decode, 1, warn_mem);
    EXPECT_TRUE(p_warn.kv_action == KVAction::CompressColdPagesToQ8);
    EXPECT_TRUE(p_warn.kv_dtype == DType::Q8_0);

    RuntimeTelemetry crit_mem = nominal;
    crit_mem.available_memory_bytes = 200ULL * 1024 * 1024;
    auto p_cmem = sched.plan(WorkloadPhase::Decode, 1, crit_mem);
    EXPECT_TRUE(p_cmem.kv_action == KVAction::EvictMiddleWindowPages);

    RuntimeTelemetry abort_mem = nominal;
    abort_mem.available_memory_bytes = 64ULL * 1024 * 1024;
    auto p_abort = sched.plan(WorkloadPhase::Decode, 1, abort_mem);
    EXPECT_TRUE(p_abort.kv_action == KVAction::AbortBeforeJetsam);

    std::cout << "[PASS] test_heterogeneous_scheduler\n";
}

void write_synthetic_model(const std::string& path,
                           const TransformerConfig& cfg,
                           DType linear_dtype,
                           uint32_t seed) {
    std::mt19937 rng(seed);
    const float residual_scale = 1.0f / std::sqrt(2.0f * static_cast<float>(cfg.num_layers));

    AethModelWriter writer(cfg);

    auto add_f32_vec = [&](const std::string& name, std::size_t n, float fill_val = 1.0f) {
        std::vector<float> buf(n, fill_val);
        writer.add_tensor(name, DType::FP32, {n}, buf.data(), buf.size() * sizeof(float));
    };

    auto add_linear = [&](const std::string& name,
                          uint32_t out_dim,
                          uint32_t in_dim,
                          float scale_mult = 1.0f) {
        const float std_dev = (1.0f / std::sqrt(static_cast<float>(in_dim))) * scale_mult;
        std::normal_distribution<float> dist(0.0f, std_dev);
        std::vector<float> mat(static_cast<std::size_t>(out_dim) * in_dim);
        for (float& v : mat) v = dist(rng);

        if (linear_dtype == DType::FP32) {
            writer.add_tensor(name, DType::FP32, {out_dim, in_dim},
                              mat.data(), mat.size() * sizeof(float));
        } else if (linear_dtype == DType::FP16) {
            std::vector<uint16_t> h(mat.size());
            for (std::size_t i = 0; i < mat.size(); ++i) h[i] = fp32_to_fp16(mat[i]);
            writer.add_tensor(name, DType::FP16, {out_dim, in_dim},
                              h.data(), h.size() * sizeof(uint16_t));
        } else if (linear_dtype == DType::Q4_0) {
            const std::size_t bpr = q4_0_block_count(in_dim);
            std::vector<BlockQ4_0> q(out_dim * bpr);
            for (uint32_t r = 0; r < out_dim; ++r) {
                quantize_row_q4_0(&mat[static_cast<std::size_t>(r) * in_dim], &q[r * bpr], in_dim);
            }
            writer.add_tensor(name, DType::Q4_0, {out_dim, in_dim},
                              q.data(), q.size() * sizeof(BlockQ4_0));
        } else if (linear_dtype == DType::LUT4) {
            const std::size_t bpr = lut4_block_count(in_dim);
            std::vector<BlockLUT4> q(out_dim * bpr);
            for (uint32_t r = 0; r < out_dim; ++r) {
                quantize_row_lut4(&mat[static_cast<std::size_t>(r) * in_dim], &q[r * bpr], in_dim);
            }
            writer.add_tensor(name, DType::LUT4, {out_dim, in_dim},
                              q.data(), q.size() * sizeof(BlockLUT4));
        }
    };

    // Embedding table (FP32, unit-scale RMS matching RMSNorm output)
    {
        std::normal_distribution<float> emb_dist(0.0f, 0.5f);
        std::vector<float> emb(static_cast<std::size_t>(cfg.vocab_size) * cfg.hidden_size);
        for (float& v : emb) v = emb_dist(rng);
        writer.add_tensor("tok_embeddings.weight", DType::FP32, {cfg.vocab_size, cfg.hidden_size},
                          emb.data(), emb.size() * sizeof(float));
    }

    add_f32_vec("norm.weight", cfg.hidden_size, 1.0f);
    // Keep LM head in FP16 for quantized models (matches production iPhone LLM practice).
    {
        std::normal_distribution<float> lm_dist(0.0f, 1.0f / std::sqrt(static_cast<float>(cfg.hidden_size)));
        std::vector<float> lm(static_cast<std::size_t>(cfg.vocab_size) * cfg.hidden_size);
        for (float& v : lm) v = lm_dist(rng);
        if (linear_dtype == DType::FP32) {
            writer.add_tensor("output.weight", DType::FP32, {cfg.vocab_size, cfg.hidden_size},
                              lm.data(), lm.size() * sizeof(float));
        } else {
            std::vector<uint16_t> lm_h(lm.size());
            for (std::size_t i = 0; i < lm.size(); ++i) lm_h[i] = fp32_to_fp16(lm[i]);
            writer.add_tensor("output.weight", DType::FP16, {cfg.vocab_size, cfg.hidden_size},
                              lm_h.data(), lm_h.size() * sizeof(uint16_t));
        }
    }

    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        add_f32_vec(p + "attention_norm.weight", cfg.hidden_size, 1.0f);
        add_linear(p + "attention.wq.weight", cfg.hidden_size, cfg.hidden_size);
        add_linear(p + "attention.wk.weight", cfg.kv_dim(), cfg.hidden_size);
        add_linear(p + "attention.wv.weight", cfg.kv_dim(), cfg.hidden_size);
        add_linear(p + "attention.wo.weight", cfg.hidden_size, cfg.hidden_size, residual_scale);
        add_f32_vec(p + "ffn_norm.weight", cfg.hidden_size, 1.0f);
        add_linear(p + "feed_forward.w1.weight", cfg.intermediate_size, cfg.hidden_size);
        add_linear(p + "feed_forward.w3.weight", cfg.intermediate_size, cfg.hidden_size);
        add_linear(p + "feed_forward.w2.weight", cfg.hidden_size, cfg.intermediate_size, residual_scale);
    }

    const auto st = writer.write_to_file(path);
    EXPECT_TRUE(st == StatusCode::Ok);
}

void test_mmap_alignment_and_end_to_end_transformer() {
    TransformerConfig cfg{};
    cfg.vocab_size = 64;
    cfg.hidden_size = 128;
    cfg.intermediate_size = 256;
    cfg.num_layers = 2;
    cfg.num_attention_heads = 4;
    cfg.num_kv_heads = 2; // GQA 2:1
    cfg.max_seq_len = 256;
    cfg.rms_norm_eps = 1e-5f;
    cfg.rope_theta = 500000.0f;

    const std::string base_dir = "/tmp/aether_test_models";
    std::filesystem::create_directories(base_dir);
    const std::string f32_path = base_dir + "/mini_fp32.aeth";
    const std::string f16_path = base_dir + "/mini_fp16.aeth";
    const std::string q4_path = base_dir + "/mini_q4_0.aeth";
    const std::string lut4_path = base_dir + "/mini_lut4.aeth";

    cfg.weight_dtype = DType::FP32;
    write_synthetic_model(f32_path, cfg, DType::FP32, 777);
    cfg.weight_dtype = DType::FP16;
    write_synthetic_model(f16_path, cfg, DType::FP16, 777);
    cfg.weight_dtype = DType::Q4_0;
    write_synthetic_model(q4_path, cfg, DType::Q4_0, 777);
    cfg.weight_dtype = DType::LUT4;
    write_synthetic_model(lut4_path, cfg, DType::LUT4, 777);

    // 1. Verify strict 16KB page alignment on mmap pointers (required for Metal bytesNoCopy).
    AethModelFile mf;
    EXPECT_TRUE(mf.open(q4_path) == StatusCode::Ok);
    EXPECT_TRUE((mf.mapped_size() % kApplePageSize) == 0);
    for (const auto& name : mf.tensor_names()) {
        TensorView tv{};
        EXPECT_TRUE(mf.get_tensor(name, tv) == StatusCode::Ok);
        EXPECT_TRUE((tv.desc.data_offset % kApplePageSize) == 0);
        EXPECT_TRUE(tv.data != nullptr);
    }
    mf.close();

    // 2. Run identical 20-token prompt across FP32, FP16, Q4_0, and LUT4 engines.
    AetherEngine eng_f32, eng_f16, eng_q4, eng_lut4;
    EXPECT_TRUE(eng_f32.load_model(f32_path, 16) == StatusCode::Ok);
    EXPECT_TRUE(eng_f16.load_model(f16_path, 16) == StatusCode::Ok);
    EXPECT_TRUE(eng_q4.load_model(q4_path, 16) == StatusCode::Ok);
    EXPECT_TRUE(eng_lut4.load_model(lut4_path, 16) == StatusCode::Ok);

    RuntimeTelemetry tel{};
    tel.available_memory_bytes = 2048ULL * 1024 * 1024;
    tel.thermal_state = ThermalState::Nominal;
    tel.is_foreground = true;

    const std::vector<uint32_t> prompt = {1, 5, 12, 3, 27, 41, 8, 19, 2, 60,
                                          7, 14, 33, 9, 44, 51, 6, 22, 11, 30};
    std::vector<float> logits_f32, logits_f16, logits_q4, logits_lut4;

    for (uint32_t tok : prompt) {
        auto r1 = eng_f32.forward_token(tok, tel, WorkloadPhase::Prefill, 20, logits_f32);
        auto r2 = eng_f16.forward_token(tok, tel, WorkloadPhase::Prefill, 20, logits_f16);
        auto r3 = eng_q4.forward_token(tok, tel, WorkloadPhase::Prefill, 20, logits_q4);
        auto r4 = eng_lut4.forward_token(tok, tel, WorkloadPhase::Prefill, 20, logits_lut4);
        EXPECT_TRUE(r1.status == StatusCode::Ok);
        EXPECT_TRUE(r2.status == StatusCode::Ok);
        EXPECT_TRUE(r3.status == StatusCode::Ok);
        EXPECT_TRUE(r4.status == StatusCode::Ok);
    }

    const float cos_f16_vs_f32 = cosine_similarity(logits_f32, logits_f16);
    const float cos_q4_vs_f32 = cosine_similarity(logits_f32, logits_q4);
    const float cos_lut4_vs_f32 = cosine_similarity(logits_f32, logits_lut4);
    std::printf("  [INFO] E2E 2-layer Transformer logits cosine vs FP32: FP16=%.6f, Q4_0=%.5f, LUT4=%.5f\n",
                cos_f16_vs_f32, cos_q4_vs_f32, cos_lut4_vs_f32);
    EXPECT_TRUE(cos_f16_vs_f32 > 0.9999f);
    EXPECT_TRUE(cos_q4_vs_f32 > 0.985f);
    EXPECT_TRUE(cos_lut4_vs_f32 > 0.985f);

    // 3. Verify live Jetsam Warning triggers KV Q8_0 compression inside the Q4 engine
    // and maintains high logits fidelity.
    RuntimeTelemetry warn_tel = tel;
    warn_tel.available_memory_bytes = 350ULL * 1024 * 1024; // Triggers CompressColdPagesToQ8
    warn_tel.memory_pressure = MemoryPressure::Warning;

    std::vector<float> logits_q4_after_comp;
    auto r_comp = eng_q4.forward_token(4, warn_tel, WorkloadPhase::Decode, 1, logits_q4_after_comp);
    EXPECT_TRUE(r_comp.status == StatusCode::Ok);
    EXPECT_TRUE(r_comp.plan.kv_action == KVAction::CompressColdPagesToQ8);
    // Page 0 (tokens 0..15) is full, page 1 has 4 tokens; with keep_recent_fp16_pages=2
    // let's push 20 more tokens so page 0 gets compressed automatically!
    for (uint32_t i = 0; i < 20; ++i) {
        auto r = eng_q4.forward_token(i % cfg.vocab_size, warn_tel, WorkloadPhase::Decode, 1, logits_q4_after_comp);
        EXPECT_TRUE(r.status == StatusCode::Ok);
    }
    EXPECT_TRUE(eng_q4.kv_cache()->stats().q8_pages >= 1);

    // 4. Verify VLM visual embedding injection (forward_embedding)
    std::vector<float> visual_token(cfg.hidden_size, 0.125f);
    std::vector<float> vlm_logits;
    auto r_vlm = eng_lut4.forward_embedding(visual_token.data(), tel, WorkloadPhase::Prefill, 1, vlm_logits);
    EXPECT_TRUE(r_vlm.status == StatusCode::Ok);
    EXPECT_TRUE(vlm_logits.size() == cfg.vocab_size);

    // 5. Verify C ABI interop layer (used by Swift)
    AetherDeviceCapsC c_caps{true, true, false, true, 128, 8ULL * 1024 * 1024 * 1024};
    AetherEngineHandle* handle = aether_engine_create(&c_caps);
    EXPECT_TRUE(handle != nullptr);
    EXPECT_TRUE(aether_engine_load_model(handle, q4_path.c_str(), 16) == 0);
    EXPECT_TRUE(aether_engine_vocab_size(handle) == cfg.vocab_size);
    EXPECT_TRUE(aether_engine_hidden_size(handle) == cfg.hidden_size);

    AetherTelemetryC c_tel{2048ULL * 1024 * 1024, 0, 0, false, true, 0, 16};
    AetherExecutionPlanC c_plan{};
    std::vector<float> c_logits(cfg.vocab_size, 0.0f);
    for (uint32_t tok : prompt) {
        EXPECT_TRUE(aether_engine_forward_token(
            handle, tok, 1, 20, &c_tel, c_logits.data(), c_logits.size(), &c_plan) == 0);
    }
    EXPECT_TRUE(c_plan.backend == 0); // ANE for Prefill (20 >= 16 tokens)
    EXPECT_NEAR(cosine_similarity(logits_q4, c_logits), 1.0f, 1e-6f);

    AetherSamplingC c_samp{0.0f, 0.9f, 1, 1.0f, 42};
    uint64_t rng_state = 42;
    const uint32_t sampled = aether_engine_sample(
        handle, c_logits.data(), c_logits.size(), prompt.data(), prompt.size(), &c_samp, &rng_state);
    EXPECT_TRUE(sampled < cfg.vocab_size);

    AetherKVStatsC c_kv{};
    aether_engine_kv_stats(handle, &c_kv);
    EXPECT_TRUE(c_kv.cached_tokens == 20);
    EXPECT_TRUE(c_kv.active_pages == 2);

    aether_engine_destroy(handle);

    std::printf("[PASS] test_mmap_and_end_to_end_transformer (Q4_0 cos=%.5f, LUT4 cos=%.5f, q8_pages=%u)\n",
                cos_q4_vs_f32, cos_lut4_vs_f32, eng_q4.kv_cache()->stats().q8_pages);
}

void test_bpe_tokenizer() {
    // Minimal valid HuggingFace tokenizer.json fixture using GPT-2 byte-level BPE ('Ġ' = U+0120 = space)
    const std::string hf_json = R"({
        "added_tokens": [
            {"id": 0, "content": "<|begin_of_text|>", "special": true},
            {"id": 1, "content": "<|end_of_text|>", "special": true}
        ],
        "model": {
            "vocab": {
                "<|begin_of_text|>": 0,
                "<|end_of_text|>": 1,
                "h": 2, "e": 3, "l": 4, "o": 5, "w": 6, "r": 7, "d": 8,
                "\u0120": 9, "!": 10,
                "he": 11, "ll": 12, "hell": 13, "hello": 14,
                "\u0120w": 15, "\u0120wor": 16, "or": 17, "ld": 18, "\u0120world": 19
            },
            "merges": [
                "h e",
                "l l",
                "he ll",
                "hell o",
                "o r",
                "\u0120 w",
                "\u0120w or",
                "l d",
                "\u0120wor ld"
            ]
        }
    })";

    BPETokenizer tok;
    EXPECT_TRUE(tok.load_from_json_string(hf_json) == StatusCode::Ok);
    EXPECT_TRUE(tok.vocab_size() == 20);
    EXPECT_TRUE(tok.bos_token_id() == 0);
    EXPECT_TRUE(tok.eos_token_id() == 1);

    const auto ids = tok.encode("hello world!<|end_of_text|>", true);
    EXPECT_TRUE(ids.size() == 5);
    EXPECT_TRUE(ids[0] == 0);  // <|begin_of_text|>
    EXPECT_TRUE(ids[1] == 14); // "hello"
    EXPECT_TRUE(ids[2] == 19); // " world"
    EXPECT_TRUE(ids[3] == 10); // "!"
    EXPECT_TRUE(ids[4] == 1);  // <|end_of_text|>

    const std::string decoded = tok.decode(ids, true);
    EXPECT_TRUE(decoded == "hello world!");
    std::cout << "[PASS] test_bpe_tokenizer\n";
}

void test_json_grammar_constrained_decoding() {
    // Build a compact JSON-capable vocab covering structural tokens, strings, numbers, bools, null.
    const std::vector<std::string> vocab = {
        "<bos>", "<eos>", "{", "}", "[", "]", ":", ",", "\"",
        "name", "score", "ok", "true", "false", "null", "42", "3.14", " ", "INVALID_RAW", "\x01" "BAD"
    };
    BPETokenizer tok;
    EXPECT_TRUE(tok.load_from_tables(vocab, {}, 0, 1, false) == StatusCode::Ok);

    JsonGrammarMasker grammar;
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> logit_dist(-3.0f, 3.0f);

    std::string generated;
    std::vector<float> logits(vocab.size());

    // Step 0 (root): verify INVALID_RAW, control token, and <eos> are masked out, while '{' is allowed!
    for (float& l : logits) l = 1.0f;
    logits[18] = 100.0f;
    logits[19] = 100.0f;
    const uint32_t allowed0 = grammar.mask_logits(tok, logits.data(), static_cast<uint32_t>(vocab.size()));
    EXPECT_TRUE(allowed0 > 0);
    EXPECT_TRUE(std::isinf(logits[18]) && logits[18] < 0.0f); // INVALID_RAW masked outside string
    EXPECT_TRUE(std::isinf(logits[19]) && logits[19] < 0.0f); // Control char masked everywhere
    EXPECT_TRUE(std::isinf(logits[1]) && logits[1] < 0.0f);   // <eos> masked before completion
    EXPECT_TRUE(std::isfinite(logits[2]));                    // '{' allowed

    // Walk a valid JSON object: {"name":"ok","score":42,"ok":true}
    const uint32_t seq[] = {2, 8, 9, 8, 6, 8, 11, 8, 7, 8, 10, 8, 6, 15, 7, 8, 11, 8, 6, 12, 3};
    bool in_string = false;
    for (uint32_t tid : seq) {
        for (float& l : logits) l = logit_dist(rng);
        logits[18] = 999.0f; // Bare identifier: illegal outside strings, legal inside strings
        logits[19] = 999.0f; // Unescaped control byte: ALWAYS illegal in JSON
        const uint32_t allowed = grammar.mask_logits(tok, logits.data(), static_cast<uint32_t>(vocab.size()));
        EXPECT_TRUE(allowed > 0);
        EXPECT_TRUE(std::isinf(logits[19]));
        if (!in_string) {
            EXPECT_TRUE(std::isinf(logits[18]));
        }
        EXPECT_TRUE(std::isfinite(logits[tid]));
        EXPECT_TRUE(grammar.accept_piece(tok.token_bytes(tid)));
        generated += tok.token_bytes(tid);
        if (tid == 8) in_string = !in_string;
    }

    EXPECT_TRUE(grammar.is_complete());
    // Now <eos> MUST be allowed!
    for (float& l : logits) l = 0.0f;
    (void)grammar.mask_logits(tok, logits.data(), static_cast<uint32_t>(vocab.size()));
    EXPECT_TRUE(std::isfinite(logits[1]));

    std::cout << "[PASS] test_json_grammar_constrained_decoding (" << generated << ")\n";
}

void test_speculative_decoding_and_kv_rollback() {
    // 1. Test PagedKVCache::rollback_tokens across page boundaries
    PagedKVConfig kv_cfg{};
    kv_cfg.num_layers = 1;
    kv_cfg.num_kv_heads = 2;
    kv_cfg.head_dim = 32;
    kv_cfg.page_size = 16;
    kv_cfg.max_pages = 8;

    PagedKVCache kv(kv_cfg);
    std::vector<float> dummy(kv_cfg.num_kv_heads * kv_cfg.head_dim, 0.25f);
    for (int i = 0; i < 20; ++i) {
        EXPECT_TRUE(kv.append_layer_kv(0, dummy.data(), dummy.data()) == StatusCode::Ok);
        EXPECT_TRUE(kv.commit_token() == StatusCode::Ok);
    }
    EXPECT_TRUE(kv.stats().active_pages == 2);
    EXPECT_TRUE(kv.stats().cached_tokens == 20);
    // Roll back 6 tokens (20 -> 14): page 1 should be freed back to free_pages!
    EXPECT_TRUE(kv.rollback_tokens(6) == StatusCode::Ok);
    EXPECT_TRUE(kv.stats().cached_tokens == 14);
    EXPECT_TRUE(kv.stats().active_pages == 1);
    EXPECT_TRUE(kv.stats().free_pages == 7);

    // 2. Test Prompt Lookup N-gram Drafting
    SpeculativeConfig scfg{};
    scfg.max_draft_tokens = 4;
    SpeculativeDecoder spec(scfg);
    const std::vector<uint32_t> hist = {1, 2, 3, 4, 5, 6, 9, 2, 3};
    const auto proposed = spec.propose_prompt_lookup(hist);
    EXPECT_TRUE(proposed.size() == 4);
    EXPECT_TRUE(proposed[0] == 4 && proposed[1] == 5 && proposed[2] == 6 && proposed[3] == 9);

    // 3. Verify lossless equivalence: standard greedy decode vs speculative verify_step on same Q4_0 model!
    const std::string q4_path = "/tmp/aether_test_models/mini_q4_0.aeth";
    AetherEngine eng_baseline, eng_spec;
    EXPECT_TRUE(eng_baseline.load_model(q4_path, 16) == StatusCode::Ok);
    EXPECT_TRUE(eng_spec.load_model(q4_path, 16) == StatusCode::Ok);

    RuntimeTelemetry tel{};
    SamplingConfig greedy{};
    greedy.temperature = 0.0f;
    greedy.top_k = 1;
    greedy.repetition_penalty = 1.0f;

    const std::vector<uint32_t> prompt = {1, 5, 12, 3, 27};
    std::vector<float> base_logits, spec_logits;
    for (uint32_t t : prompt) {
        EXPECT_TRUE(eng_baseline.forward_token(t, tel, WorkloadPhase::Prefill, 5, base_logits).status == StatusCode::Ok);
        EXPECT_TRUE(eng_spec.forward_token(t, tel, WorkloadPhase::Prefill, 5, spec_logits).status == StatusCode::Ok);
    }

    // Generate 8 greedy tokens with baseline engine
    std::vector<uint32_t> base_gen;
    uint64_t rng_base = 42;
    std::vector<uint32_t> base_hist = prompt;
    for (int i = 0; i < 8; ++i) {
        const uint32_t nxt = eng_baseline.sample_token(base_logits, base_hist, greedy, rng_base);
        base_gen.push_back(nxt);
        base_hist.push_back(nxt);
        EXPECT_TRUE(eng_baseline.forward_token(nxt, tel, WorkloadPhase::Decode, 1, base_logits).status == StatusCode::Ok);
    }

    // Now feed a partially-correct draft [base_gen[0], base_gen[1], WRONG, WRONG] to SpeculativeDecoder
    // and verify it accepts [base_gen[0], base_gen[1], base_gen[2]] (2 draft + 1 correction), rolls back
    // the 2 rejected KV tokens, and matches baseline 100% identically through token 7!
    std::vector<uint32_t> spec_gen;
    uint64_t rng_spec = 42;
    std::vector<uint32_t> spec_hist = prompt;
    const uint32_t wrong_tok = (base_gen[2] + 1) % eng_spec.config().vocab_size;
    const std::vector<uint32_t> draft = {base_gen[0], base_gen[1], wrong_tok, wrong_tok};

    auto vout = spec.verify_step(eng_spec, spec_logits, draft, spec_hist, tel, greedy, rng_spec);
    EXPECT_TRUE(vout.status == StatusCode::Ok);
    EXPECT_TRUE(vout.draft_accepted == 2);
    EXPECT_TRUE(vout.accepted_tokens.size() == 3);
    for (std::size_t i = 0; i < 3; ++i) {
        EXPECT_TRUE(vout.accepted_tokens[i] == base_gen[i]);
        spec_gen.push_back(vout.accepted_tokens[i]);
        spec_hist.push_back(vout.accepted_tokens[i]);
    }
    spec_logits = std::move(vout.next_logits);
    // KV cache must hold exact prompt(5) + 3 accepted = 8 tokens (rejected tokens rolled back cleanly!)
    EXPECT_TRUE(eng_spec.kv_cache()->cached_tokens() == 8);

    // Continue decoding remaining 5 tokens and assert 100% token-for-token parity!
    for (int i = 3; i < 8; ++i) {
        const uint32_t nxt = eng_spec.sample_token(spec_logits, spec_hist, greedy, rng_spec);
        EXPECT_TRUE(nxt == base_gen[static_cast<std::size_t>(i)]);
        spec_gen.push_back(nxt);
        spec_hist.push_back(nxt);
        EXPECT_TRUE(eng_spec.forward_token(nxt, tel, WorkloadPhase::Decode, 1, spec_logits).status == StatusCode::Ok);
    }

    // 4. Verify Leviathan lossless rejection sampling boundary (p_target == p_draft -> accepts all K + 1)
    const std::vector<uint32_t> k_draft = {1, 2};
    const std::vector<std::vector<float>> p_d = {{0.1f, 0.8f, 0.1f}, {0.1f, 0.1f, 0.8f}};
    const std::vector<std::vector<float>> p_t = {{0.1f, 0.8f, 0.1f}, {0.1f, 0.1f, 0.8f}, {0.9f, 0.05f, 0.05f}};
    uint64_t rej_rng = 1234;
    const auto rej_out = SpeculativeDecoder::lossless_rejection_sample(k_draft, p_d, p_t, rej_rng);
    EXPECT_TRUE(rej_out.size() == 3);
    EXPECT_TRUE(rej_out[0] == 1 && rej_out[1] == 2);

    std::printf("[PASS] test_speculative_decoding_and_kv_rollback (accepted=%u/%u, lossless parity=100%%)\n",
                vout.draft_accepted, vout.draft_proposed);
}

int verify_external_aeth(const std::string& path) {
    AetherEngine eng;
    const auto st = eng.load_model(path, 16);
    if (st != StatusCode::Ok) {
        std::cerr << "[FAIL] Failed to load external .aeth file: " << path << "\n";
        return 1;
    }
    RuntimeTelemetry tel{};
    std::vector<float> logits;
    for (uint32_t tok : {1u, 2u, 3u, 4u}) {
        const auto res = eng.forward_token(tok, tel, WorkloadPhase::Prefill, 4, logits);
        if (res.status != StatusCode::Ok || logits.size() != eng.config().vocab_size) {
            std::cerr << "[FAIL] Forward pass failed on external .aeth file: " << path << "\n";
            return 1;
        }
        for (float v : logits) {
            if (!std::isfinite(v)) {
                std::cerr << "[FAIL] Non-finite logit produced on external .aeth file: " << path << "\n";
                return 1;
            }
        }
    }
    std::cout << "[PASS] verify_external_aeth (" << path << ", vocab=" << eng.config().vocab_size
              << ", layers=" << eng.config().num_layers << ")\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--verify-aeth") {
        return verify_external_aeth(argv[2]);
    }

    std::cout << "=== AetherRuntime C++20 Core Verification Suite ===\n";
    test_fp16_conversion();
    test_quantization_and_gemv();
    test_paged_kv_cache_compression_and_sink_eviction();
    test_heterogeneous_scheduler();
    test_mmap_alignment_and_end_to_end_transformer();
    test_bpe_tokenizer();
    test_json_grammar_constrained_decoding();
    test_speculative_decoding_and_kv_rollback();

    if (g_failures == 0) {
        std::cout << "=== ALL TESTS PASSED ===\n";
        return 0;
    }
    std::cerr << "=== FAILED: " << g_failures << " assertion(s) ===\n";
    return 1;
}
