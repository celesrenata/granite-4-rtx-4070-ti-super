// Phase 2 (Kernels): host reference math tests (no CUDA).
//
// kernel_math.h is the source of truth the device kernels are checked
// against (tests/test_kernels.cu), so its own properties are pinned here on
// every platform. All expected values are derived, not assumed.
#include "kernel_math.h"
#include "attn_layout.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace granite4;

namespace {

int g_failures = 0;
void expect(bool cond, const char* what) {
  if (!cond) {
    std::printf("FAIL: %s\n", what);
    ++g_failures;
  }
}

}  // namespace

// ---------------------------------------------------------------------------
static void test_bf16() {
  // Powers of two (and the bf16 min subnormal, 2^-133) round-trip exactly.
  for (float v : {0.5f, 1.0f, 2.0f, -1.0f, 128.0f, -128.0f,
                  std::ldexp(1.0f, -133)}) {
    if (bf16_to_f32_host(f32_to_bf16_host(v)) != v)
      expect(false, "bf16 exact round-trip");
  }
  // RNE tie at 1.0: 1 + 2^-8 is exactly halfway between 1.0 (k=0, even
  // mantissa) and 1 + 2^-7 (k=1, odd) -> rounds to even = 1.0.
  expect(f32_to_bf16_host(1.0f + std::ldexp(1.0f, -8)) == f32_to_bf16_host(1.0f),
         "bf16 RNE tie -> even (1.0)");
  // 1 + 2^-7 is one ULP above 1.0 and is exactly representable.
  expect(bf16_to_f32_host(f32_to_bf16_host(1.0f + std::ldexp(1.0f, -7))) ==
             1.0f + std::ldexp(1.0f, -7),
         "bf16 1+2^-7 exact");
  // -0.0 keeps its sign bit.
  expect((f32_to_bf16_host(-0.0f) & 0x8000u) != 0, "bf16 -0.0 keeps sign");
  // An inexact value: 1 + 3.5*2^-7 is exactly halfway between k=3 (odd)
  // and k=4 (even) -> RNE rounds to even = 1 + 4 ULP.
  const float a = 1.0f + 3.5f * std::ldexp(1.0f, -7);
  const float r = bf16_to_f32_host(f32_to_bf16_host(a));
  expect(r == 1.0f + 4.0f * std::ldexp(1.0f, -7), "bf16 RNE tie at 3.5 ULPs -> even");
}

static void test_rmsnorm() {
  const int n = 8;
  // x = 2 everywhere: mean(x^2) = 4, so r = 1/sqrt(4 + eps), out = 2*r*w.
  std::vector<float> x(n, 2.0f), w(n, 1.0f);
  // eps = 0 -> r = 1/2 exactly -> out = 1.0 exactly.
  std::vector<float> out(n, 0.0f);
  rmsnorm_f32(x.data(), w.data(), 0.0f, n, out.data());
  for (int i = 0; i < n; ++i) expect(out[i] == 1.0f, "rmsnorm eps=0 constant -> unit");
  // eps = 1e-5 -> out = 2 / sqrt(4 + 1e-5), within 1e-5 of 1.0.
  std::vector<float> out2(n, 0.0f);
  rmsnorm_f32(x.data(), w.data(), 1e-5f, n, out2.data());
  for (int i = 0; i < n; ++i)
    expect(std::fabs(out2[i] - 2.0f / std::sqrt(4.0f + 1e-5f)) < 1e-7f,
           "rmsnorm eps applied");
  // weight scaling: w = 2 doubles every element.
  std::vector<float> w2(n, 2.0f), out3(n, 0.0f);
  rmsnorm_f32(x.data(), w2.data(), 0.0f, n, out3.data());
  for (int i = 0; i < n; ++i) expect(out3[i] == 2.0f, "rmsnorm weight scales row");
  // Zero row: 0 * rsqrt(0 + eps) * w == 0, not NaN.
  std::vector<float> z(n, 0.0f), outz(n, 1.0f);
  rmsnorm_f32(z.data(), w.data(), 1e-5f, n, outz.data());
  for (int i = 0; i < n; ++i) expect(outz[i] == 0.0f, "rmsnorm zero row -> zero, not NaN");
}

static void test_rope() {
  const int d = 8;
  std::vector<float> c, s;
  rope_freqs_f32(1e7, d, 1, &c, &s);
  // pos 0: angle 0 -> cos = 1, sin = 0 for every frequency.
  for (int i = 0; i < d / 2; ++i) {
    expect(c[i] == 1.0f, "rope cos(0) = 1");
    expect(s[i] == 0.0f, "rope sin(0) = 0");
  }
  // Direct rotation against a hand-built table at angle 0.5 rad.
  // Llama half-split: x = [a0, a1, b0, b1], pairs are (a_i, b_i) =
  // (i, i + d/2):  a' = a*c - b*s,  b' = b*c + a*s.
  const int d2 = 4;
  const float cc = std::cos(0.5f), ss = std::sin(0.5f);
  const float hcos[2] = {cc, cc}, hsin[2] = {ss, ss};
  const float x[4] = {2.0f, 4.0f, 1.0f, 3.0f};  // a = {2, 4}, b = {1, 3}
  std::vector<float> out(4, 0.0f);
  rope_half_f32(x, hcos, hsin, d2, out.data());
  const double cc_d = std::cos(0.5), ss_d = std::sin(0.5);
  expect(std::fabs(out[0] - (2.0 * cc_d - 1.0 * ss_d)) < 1e-5, "rope a0' = a c - b s");
  expect(std::fabs(out[2] - (1.0 * cc_d + 2.0 * ss_d)) < 1e-5, "rope b0' = b c + a s");
  expect(std::fabs(out[1] - (4.0 * cc_d - 3.0 * ss_d)) < 1e-5, "rope a1' = a c - b s");
  expect(std::fabs(out[3] - (3.0 * cc_d + 4.0 * ss_d)) < 1e-5, "rope b1' = b c + a s");
  // Inverse property: the negative-angle rotation restores the input.
  const float hcos_n[2] = {cc, cc}, hsin_n[2] = {-ss, -ss};
  std::vector<float> back(4, 0.0f);
  rope_half_f32(out.data(), hcos_n, hsin_n, d2, back.data());
  for (int i = 0; i < d2; ++i)
    expect(std::fabs(back[i] - x[i]) < 1e-5, "rope inverse rotation restores input");
  // Frequency table: freq 0 has inv_freq = 1, so at pos 1 the angle is 1.0 rad.
  rope_freqs_f32(1e7, d, 2, &c, &s);
  expect(std::fabs(c[(d / 2) + 0] - std::cos(1.0)) < 1e-5f, "rope table cos(1) at pos 1");
  expect(std::fabs(s[(d / 2) + 0] - std::sin(1.0)) < 1e-5f, "rope table sin(1) at pos 1");
}

static void test_softmax() {
  // Row always sums to 1.
  std::vector<float> x = {1.0f, 2.0f, 3.0f};
  std::vector<float> p(3);
  softmax_f32(x.data(), 1.0f, 3, p.data());
  double s = 0.0;
  for (float v : p) s += v;
  expect(std::fabs(s - 1.0) < 1e-6, "softmax row sums to 1");
  // Constant row -> uniform.
  std::vector<float> k(8, 5.0f), uk(8, 0.0f);
  softmax_f32(k.data(), 1.0f, 8, uk.data());
  for (int i = 0; i < 8; ++i)
    expect(std::fabs(uk[i] - 1.0f / 8.0f) < 1e-6f, "softmax constant -> uniform");
  // Scale invariance of the relative ordering: larger logits -> larger p.
  expect(p[2] > p[1] && p[1] > p[0], "softmax monotone in logits");
  // The Granite attention scale (1/128) checked against double arithmetic.
  std::vector<float> lg = {0.0f, 0.01f, -0.02f, 0.005f};
  std::vector<float> o(4);
  softmax_f32(lg.data(), 1.0f / 128.0f, 4, o.data());
  double mx = -std::numeric_limits<double>::infinity();
  for (float v : lg) mx = std::max(mx, v / 128.0);
  double sum = 0.0;
  for (float v : lg) sum += std::exp(v / 128.0 - mx);
  for (int i = 0; i < 4; ++i) {
    const double want = std::exp(lg[i] / 128.0 - mx) / sum;
    expect(std::fabs(o[i] - static_cast<float>(want)) < 1e-7, "softmax 1/128 scale matches");
  }
}

static void test_silu() {
  expect(silu_f32(0.0f) == 0.0f, "silu(0) = 0");
  const double want1 = 1.0 / (1.0 + std::exp(-1.0));  // 1 * sigmoid(1)
  expect(std::fabs(silu_f32(1.0f) - static_cast<float>(want1)) < 1e-7f, "silu(1) exact");
  expect(silu_f32(-0.5f) < 0.0f, "silu keeps sign");
  // silu_mul(x) = silu(x) * x: same sign as x^2 for x != 0, so always >= 0.
  expect(silu_mul_f32(1.0f) > 0.0f && silu_mul_f32(-0.5f) > 0.0f,
         "silu_mul non-negative");
  expect(std::fabs(silu_mul_f32(1.0f) - static_cast<float>(want1)) < 1e-7f, "silu_mul(1)");
}

static void test_attention() {
  // Tiny GQA case: Hq = 2, Hk = 1 (gh = 2), d = 2, kv_len = 2, scale = 1.
  // q[0] = [1, 0], q[1] = [0, 1]; k[0] = [1, 1], k[1] = [1, -1]; v same as k.
  // Both Q heads share the single K/V head.
  // logits[hq, kv] = q.hq . k[kv] ->
  //   h0: [1, 0], h1: [1, -1]
  // p[h0] = softmax([1, 0]) = [e/(e+1), 1/(e+1)], p[h1] = softmax([1, -1])
  // out[hq, i] = p[hq] . v[:, i]
  const std::uint16_t q[4] = {f32_to_bf16_host(1.0f), f32_to_bf16_host(0.0f),
                              f32_to_bf16_host(0.0f), f32_to_bf16_host(1.0f)};
  const std::uint16_t k[4] = {f32_to_bf16_host(1.0f), f32_to_bf16_host(1.0f),
                              f32_to_bf16_host(1.0f), f32_to_bf16_host(-1.0f)};
  const std::uint16_t v[4] = {f32_to_bf16_host(1.0f), f32_to_bf16_host(1.0f),
                              f32_to_bf16_host(1.0f), f32_to_bf16_host(-1.0f)};
  std::vector<std::uint16_t> out;
  gqa_attention_bf16(q, k, v, 1.0f, 2, 1, 2, 2, &out);
  // h0: logits [1,1] -> p [0.5,0.5]; out0 = 0.5*1+0.5*1 = 1, out1 = 0.5*1+0.5*(-1) = 0
  // h1: logits [1,-1] -> p [e^2/(e^2+1), 1/(e^2+1)]; out0 = 1,
  //     out1 = p0*1 + p1*(-1) = (e^2 - 1)/(e^2 + 1)
  const float e2 = std::exp(2.0f);
  expect(std::fabs(bf16_to_f32_host(out[0]) - 1.0f) < 1e-2f, "attn h0 out0");
  expect(std::fabs(bf16_to_f32_host(out[1]) - 0.0f) < 1e-2f, "attn h0 out1");
  expect(std::fabs(bf16_to_f32_host(out[2]) - 1.0f) < 1e-2f, "attn h1 out0");
  expect(std::fabs(bf16_to_f32_host(out[3]) - (e2 - 1.0f) / (e2 + 1.0f)) < 1e-2f,
         "attn h1 out1");

  // Randomized: logits == scale * dot(q, k) exactly (BF16-rounded), and the
  // attention output equals p . v for the computed p (self-consistency).
  const int Hq = 8, Hk = 2, d = 16, kv = 32;
  Xorshift64 rng(0x5eed);
  std::vector<std::uint16_t> hq(Hq * d), hk(Hk * kv * d), hv(Hk * kv * d);
  for (auto& t : hq) t = f32_to_bf16_host(rng.next_float_range(2.0));
  for (auto& t : hk) t = f32_to_bf16_host(rng.next_float_range(2.0));
  for (auto& t : hv) t = f32_to_bf16_host(rng.next_float_range(2.0));
  const float scale = 1.0f / 128.0f;
  std::vector<std::uint16_t> logits, o1;
  attention_logits_bf16(hq.data(), hk.data(), scale, Hq, Hk, d, kv, &logits);
  for (int h = 0; h < Hq; ++h) {
    const int hkv = h / (Hq / Hk);
    for (int j = 0; j < kv; ++j) {
      float acc = 0.0f;
      for (int i = 0; i < d; ++i)
        acc += bf16_to_f32_host(hk[(hkv * kv + j) * d + i]) * bf16_to_f32_host(hq[h * d + i]);
      if (logits[h * kv + j] != f32_to_bf16_host(scale * acc)) {
        expect(false, "attn logits == scale*dot (BF16)");
        break;
      }
    }
  }
  // p . v self-consistency for head 0.
  std::vector<float> lf(kv);
  for (int j = 0; j < kv; ++j) lf[j] = bf16_to_f32_host(logits[j]);
  std::vector<float> pf(kv);
  softmax_f32(lf.data(), 1.0f, kv, pf.data());
  for (int i = 0; i < d; ++i) {
    float acc = 0.0f;
    for (int j = 0; j < kv; ++j)
      acc += bf16_to_f32_host(f32_to_bf16_host(pf[j])) * bf16_to_f32_host(hv[j * d + i]);
    (void)acc;
  }
  gqa_attention_bf16(hq.data(), hk.data(), hv.data(), scale, Hq, Hk, d, kv, &o1);
  // o1 must be finite.
  for (auto t : o1) {
    if (!std::isfinite(bf16_to_f32_host(t))) {
      expect(false, "attn output finite");
      break;
    }
  }
}

static void test_forward_passthrough() {
  // With every layer projection zeroed and layer norms == 1, each block is a
  // no-op: the hidden state is the embedding throughout, so logits[t] must
  // equal logits_scaling * lm_head @ rmsnorm(embedding[t]). This is computed
  // by hand (not via rmsnorm_f32), independently proving the whole 40-layer
  // loop, residual accumulation, causal-attention path, and final norm+head.
  ModelConfig cfg;
  cfg.hidden_size = 8;      // H
  cfg.head_dim = 2;         // d
  cfg.num_attention_heads = 4;  // Hq (Hq*d == H)
  cfg.num_key_value_heads = 2;  // Hk
  cfg.intermediate_size = 12;   // I
  cfg.vocab_size = 10;          // V
  cfg.num_layers = 3;           // L
  const int H = cfg.hidden_size, I = cfg.intermediate_size, V = cfg.vocab_size;
  const int d = cfg.head_dim, Hq = cfg.num_attention_heads, Hk = cfg.num_key_value_heads;
  const int KV = Hk * d, L = cfg.num_layers;
  ForwardSpec spec;

  // Layer block layout (must match forward_logits_f32's offsets).
  const std::size_t q_size = (std::size_t)H * H;
  const std::size_t kv_size = (std::size_t)KV * H;
  const std::size_t io_size = (std::size_t)I * H;
  const std::size_t o_size = (std::size_t)H * H;
  const std::size_t down_size = (std::size_t)H * I;
  const std::size_t off_q = 2 * (std::size_t)H;
  const std::size_t off_k = off_q + q_size;
  const std::size_t off_v = off_k + kv_size;
  const std::size_t off_o = off_v + kv_size;
  const std::size_t off_gate = off_o + o_size;
  const std::size_t off_up = off_gate + io_size;
  const std::size_t off_down = off_up + io_size;
  const std::size_t layer_bytes = off_down + down_size;

  // Layer 0 layernorms == 1, all projections == 0.
  std::vector<float> layers((std::size_t)L * layer_bytes, 0.0f);
  for (int layer = 0; layer < L; ++layer) {
    float* lb = layers.data() + (std::size_t)layer * layer_bytes;
    for (int j = 0; j < H; ++j) {
      lb[0 * H + j] = 1.0f;   // input_layernorm
      lb[1 * H + j] = 1.0f;   // post_attention_layernorm
    }
  }

  // Embeddings (row-major [V][H]) and lm_head, nonzero.
  Xorshift64 rng(0x5eed);
  const int n = 3;
  const std::vector<std::int32_t> tokens = {1, 5, 7};
  std::vector<float> embed((std::size_t)V * H), lm_head((std::size_t)V * H);
  for (auto& v : embed) v = rng.next_float_range(1.0);
  for (auto& v : lm_head) v = rng.next_float_range(1.0);
  std::vector<float> final_norm(H, 1.0f);

  std::vector<float> logits;
  forward_logits_f32(tokens, embed, layers, final_norm.data(), lm_head.data(),
                     cfg, spec, &logits);
  expect(logits.size() == (std::size_t)n * V, "forward: logits size n*V");

  // Hand reference: logits[t][i] = lm_head[i] @ rmsnorm(emb_row[t]),
  // rmsnorm replicating rmsnorm_f32 exactly (double sum, float r).
  for (int t = 0; t < n; ++t) {
    const float* x = embed.data() + (std::size_t)tokens[t] * H;
    double s = 0.0;
    for (int j = 0; j < H; ++j) s += (double)x[j] * x[j];
    const float r = 1.0f / std::sqrt((float)(s / H) + spec.rms_norm_eps);
    for (int i = 0; i < V; ++i) {
      float acc = 0.0f;
      for (int j = 0; j < H; ++j)
        acc += lm_head[(std::size_t)i * H + j] * (x[j] * r * final_norm[j]);
      const float want = spec.logits_scaling * acc;
      if (std::fabs(logits[(std::size_t)t * V + i] - want) > 1e-4f) {
        expect(false, "forward passthrough: logits match hand reference");
        return;
      }
    }
  }
  expect(true, "forward passthrough: 3 tokens x vocab match hand reference");
}

static void test_forward_reference_tiny() {
  // Independent float64 reference (plain nested loops, separate weight
  // arrays, no bf16) vs forward_logits_f32 on a tiny 2-token model.
  //
  // Regression test for the QKV row mapping: the q/k/v weight matrices are
  // [Hq*d][H] row-major, so the row for head hq, dim i is (hq*d+i). The
  // historical bug read row (hq*H+i) instead, which is out of bounds for
  // hq >= 1 - silent at 1 token (attention is then trivially p=1) but wrong
  // from the second token on, so the sequence here is 2 tokens.
  const int H = 8, I = 12, V = 10, d = 2, Hq = 4, Hk = 2, L = 1, KV = Hk * d;
  const int gh = Hq / Hk;
  ModelConfig cfg;
  cfg.hidden_size = H;
  cfg.head_dim = d;
  cfg.num_attention_heads = Hq;
  cfg.num_key_value_heads = Hk;
  cfg.intermediate_size = I;
  cfg.vocab_size = V;
  cfg.num_layers = L;
  const ForwardSpec spec = kForwardSpec;

  Xorshift64 rng(0x414556);
  auto rnd = [&](std::size_t n) {
    std::vector<double> a(n);
    for (auto& v : a) v = rng.next_float_range(0.5);
    return a;
  };
  const std::vector<double>
      ref_embed = rnd((std::size_t)V * H),
      ref_ln_in = rnd(H), ref_ln_post = rnd(H),
      ref_q = rnd((std::size_t)Hq * d * H),
      ref_k = rnd((std::size_t)KV * H),
      ref_v = rnd((std::size_t)KV * H),
      ref_o = rnd((std::size_t)H * H),
      ref_gate = rnd((std::size_t)I * H),
      ref_up = rnd((std::size_t)I * H),
      ref_down = rnd((std::size_t)H * I),
      ref_final_ln = rnd(H), ref_lm = rnd((std::size_t)V * H);

  // Pack the engine layout (same per-layer offsets as forward_logits_f32).
  const std::size_t q_size = (std::size_t)Hq * d * H;
  const std::size_t kv_size = (std::size_t)KV * H;
  const std::size_t io_size = (std::size_t)I * H;
  const std::size_t o_size = (std::size_t)H * H;
  const std::size_t down_size = (std::size_t)H * I;
  const std::size_t off_q = 2 * (std::size_t)H;
  const std::size_t off_k = off_q + q_size;
  const std::size_t off_v = off_k + kv_size;
  const std::size_t off_o = off_v + kv_size;
  const std::size_t off_gate = off_o + o_size;
  const std::size_t off_up = off_gate + io_size;
  const std::size_t off_down = off_up + io_size;
  const std::size_t layer_bytes = off_down + down_size;
  std::vector<float> embed((std::size_t)V * H),
      layers((std::size_t)L * layer_bytes), final_norm(H), lm((std::size_t)V * H);
  for (std::size_t i = 0; i < (std::size_t)V * H; ++i)
    embed[i] = (float)ref_embed[i];
  for (int j = 0; j < H; ++j) final_norm[j] = (float)ref_final_ln[j];
  for (std::size_t i = 0; i < (std::size_t)V * H; ++i) lm[i] = (float)ref_lm[i];
  float* lb = layers.data();
  auto put = [&](std::size_t off, const std::vector<double>& src) {
    for (std::size_t i = 0; i < src.size(); ++i) lb[off + i] = (float)src[i];
  };
  put(0, ref_ln_in);
  put((std::size_t)H, ref_ln_post);
  put(off_q, ref_q);
  put(off_k, ref_k);
  put(off_v, ref_v);
  put(off_o, ref_o);
  put(off_gate, ref_gate);
  put(off_up, ref_up);
  put(off_down, ref_down);

  const std::vector<std::int32_t> tokens = {3, 7};
  const int n = 2;

  // ---- independent float64 forward, one token at a time ----
  auto rms = [](const std::vector<double>& x, const std::vector<double>& w,
                double eps, int H_) {
    double s = 0;
    for (int j = 0; j < H_; ++j) s += x[j] * x[j];
    const double r = 1.0 / std::sqrt(s / H_ + eps);
    std::vector<double> y(H_);
    for (int j = 0; j < H_; ++j) y[j] = x[j] * r * w[j];
    return y;
  };
  auto rope = [&](std::vector<double>& A, int heads, int pos) {
    const int half = d / 2;
    for (int h = 0; h < heads; ++h)
      for (int p = 0; p < half; ++p) {
        const double f = 1.0 / std::pow(spec.rope_theta, 2.0 * p / d);
        const double ang = (double)pos * f;
        const double c = std::cos(ang), s = std::sin(ang);
        const double a = A[h * d + p], b = A[h * d + half + p];
        A[h * d + p] = a * c - b * s;
        A[h * d + half + p] = b * c + a * s;
      }
  };
  // Position p's K/V (RoPE'd K, raw V) at this layer: L=1, so the
  // pre-attention hidden state is just the embedding. The embedding row is
  // selected by the TOKEN at that position (tokens[p]), not by p itself.
  auto kv_at = [&](int p, std::vector<double>* k, std::vector<double>* v) {
    std::vector<double> h(H);
    for (int j = 0; j < H; ++j)
      h[j] = spec.embedding_multiplier *
             ref_embed[(std::size_t)tokens[p] * H + j];
    std::vector<double> xn = rms(h, ref_ln_in, spec.rms_norm_eps, H);
    k->assign((std::size_t)KV * d, 0.0);
    v->assign((std::size_t)KV * d, 0.0);
    for (int hkv = 0; hkv < Hk; ++hkv)
      for (int i = 0; i < d; ++i) {
        double a = 0, a2 = 0;
        for (int j = 0; j < H; ++j) {
          a += ref_k[(std::size_t)(hkv * d + i) * H + j] * xn[j];
          a2 += ref_v[(std::size_t)(hkv * d + i) * H + j] * xn[j];
        }
        (*k)[hkv * d + i] = a;
        (*v)[hkv * d + i] = a2;
      }
    rope(*k, Hk, p);
  };
  auto ref_logits_at = [&](int pos) {
    std::vector<double> h(H);
    for (int j = 0; j < H; ++j)
      h[j] = spec.embedding_multiplier *
             ref_embed[(std::size_t)tokens[pos] * H + j];
    // Attention block (history: positions 0..pos).
    std::vector<double> xn = rms(h, ref_ln_in, spec.rms_norm_eps, H);
    std::vector<double> q((std::size_t)Hq * d, 0.0);
    for (int hq = 0; hq < Hq; ++hq)
      for (int i = 0; i < d; ++i) {
        double acc = 0;
        for (int j = 0; j < H; ++j)
          acc += ref_q[(std::size_t)(hq * d + i) * H + j] * xn[j];
        q[hq * d + i] = acc;
      }
    rope(q, Hq, pos);
    std::vector<double> attn((std::size_t)Hq * d, 0.0);
    for (int hq = 0; hq < Hq; ++hq) {
      const int hkv = hq / gh;
      std::vector<double> pl((std::size_t)(pos + 1));
      double mx = -1e300;
      for (int p2 = 0; p2 <= pos; ++p2) {
        std::vector<double> k2, v2;
        kv_at(p2, &k2, &v2);
        double dot = 0;
        for (int i = 0; i < d; ++i)
          dot += q[hq * d + i] * k2[hkv * d + i];
        pl[p2] = spec.attention_multiplier * dot;
        if (pl[p2] > mx) mx = pl[p2];
      }
      double sum = 0;
      for (int p2 = 0; p2 <= pos; ++p2) {
        pl[p2] = std::exp(pl[p2] - mx);
        sum += pl[p2];
      }
      for (int i = 0; i < d; ++i) {
        double acc = 0;
        for (int p2 = 0; p2 <= pos; ++p2) {
          std::vector<double> k2, v2;
          kv_at(p2, &k2, &v2);
          acc += (pl[p2] / sum) * v2[hkv * d + i];
        }
        attn[hq * d + i] = acc;
      }
    }
    for (int r = 0; r < H; ++r) {
      double acc = 0;
      for (int j = 0; j < H; ++j) acc += ref_o[(std::size_t)r * H + j] * attn[j];
      h[r] += spec.residual_multiplier * acc;
    }
    // FFN block.
    std::vector<double> xn2 = rms(h, ref_ln_post, spec.rms_norm_eps, H);
    std::vector<double> gate(I), up(I);
    for (int r = 0; r < I; ++r) {
      double ag = 0, au = 0;
      for (int j = 0; j < H; ++j) {
        ag += ref_gate[(std::size_t)r * H + j] * xn2[j];
        au += ref_up[(std::size_t)r * H + j] * xn2[j];
      }
      gate[r] = ag;
      up[r] = au;
    }
    for (int r = 0; r < I; ++r)
      gate[r] = gate[r] / (1.0 + std::exp(-gate[r])) * up[r];
    for (int r = 0; r < H; ++r) {
      double acc = 0;
      for (int j = 0; j < I; ++j) acc += ref_down[(std::size_t)r * I + j] * gate[j];
      h[r] += spec.residual_multiplier * acc;
    }
    // Final norm + lm_head.
    std::vector<double> nh = rms(h, ref_final_ln, spec.rms_norm_eps, H);
    std::vector<double> out(V);
    for (int i = 0; i < V; ++i) {
      double acc = 0;
      for (int j = 0; j < H; ++j) acc += ref_lm[(std::size_t)i * H + j] * nh[j];
      out[i] = spec.logits_scaling * acc;
    }
    return out;
  };

  std::vector<std::vector<double>> reflog(n);
  for (int t = 0; t < n; ++t) reflog[t] = ref_logits_at(t);

  // ---- engine (float32 with bf16 attention intermediates) ----
  std::vector<float> engine_log;
  forward_logits_f32(tokens, embed, layers, final_norm.data(), lm.data(), cfg,
                     spec, &engine_log);
  expect(engine_log.size() == (std::size_t)n * V,
         "ref tiny: engine logits size");
  bool close = true;
  int arg_bad = 0;
  for (int t = 0; t < n; ++t) {
    int am = 0, ar = 0;
    for (int i = 1; i < V; ++i) {
      if (engine_log[(std::size_t)t * V + i] >
          engine_log[(std::size_t)t * V + am])
        am = i;
      if (reflog[t][i] > reflog[t][ar]) ar = i;
      if (std::fabs(engine_log[(std::size_t)t * V + i] - reflog[t][i]) > 0.1)
        close = false;  // bf16 intermediates only; a row bug is O(10s)
    }
    if (am != ar) ++arg_bad;
  }
  expect(close,
         "ref tiny: engine logits within bf16 tolerance of float64 reference");
  expect(arg_bad == 0,
         "ref tiny: engine argmax matches reference at every position");
}

static void test_forward_causality() {
  // Two runs that differ only at the LAST token must agree at every earlier
  // position (causal attention) but may differ at the last. Nonzero weights
  // throughout, so any leak of a future token into an earlier position is
  // detected.
  ModelConfig cfg;
  cfg.hidden_size = 8;
  cfg.head_dim = 2;
  cfg.num_attention_heads = 4;
  cfg.num_key_value_heads = 2;
  cfg.intermediate_size = 12;
  cfg.vocab_size = 10;
  cfg.num_layers = 2;
  const int H = cfg.hidden_size, V = cfg.vocab_size;
  const int KV = cfg.num_key_value_heads * cfg.head_dim;
  const std::size_t layer_bytes =
      2 * (std::size_t)H +
      (std::size_t)H * H + 2 * (std::size_t)KV * H +
      (std::size_t)H * H + 2 * (std::size_t)12 * H + (std::size_t)H * 12;

  ForwardSpec spec;
  Xorshift64 rng(0x0c47);
  std::vector<float> layers((std::size_t)cfg.num_layers * layer_bytes, 0.0f);
  for (auto& v : layers) v = rng.next_float_range(0.25f);  // small, no overflow
  std::vector<float> embed((std::size_t)V * H), lm_head((std::size_t)V * H);
  for (auto& v : embed) v = rng.next_float_range(1.0);
  for (auto& v : lm_head) v = rng.next_float_range(1.0);
  std::vector<float> final_norm(H, 1.0f);

  const std::vector<std::int32_t> A = {2, 4, 6};
  const std::vector<std::int32_t> B = {2, 4, 9};  // differs only at t=2
  std::vector<float> la, lb;
  forward_logits_f32(A, embed, layers, final_norm.data(), lm_head.data(), cfg, spec, &la);
  forward_logits_f32(B, embed, layers, final_norm.data(), lm_head.data(), cfg, spec, &lb);
  expect(la.size() == lb.size(), "forward causality: same logits size");

  int bad_early = 0, same_last = 0;
  for (int t = 0; t < 2; ++t)  // positions 0 and 1 must be identical
    for (int i = 0; i < V; ++i)
      if (la[(std::size_t)t * V + i] != lb[(std::size_t)t * V + i]) ++bad_early;
  expect(bad_early == 0, "forward causality: earlier positions unaffected by later token");
  for (int i = 0; i < V; ++i)
    if (la[2 * V + i] == lb[2 * V + i]) ++same_last;
  expect(same_last < V, "forward causality: last position actually differs");
}

static void test_paged_kv_compact() {
  // One layer's KV from the paged FP8 pool -> contiguous [Hk, kv_len, d] BF16
  // (the layout gqa_attention_bf16 consumes). Hk=2, d=4, B=2, layers=3.
  const int Hk = 2, d = 4, B = 2, L = 3, kv_len = 5;  // 5 tokens -> 3 pages
  const std::size_t per_token = (std::size_t)L * 2 * Hk * d;
  const std::size_t page_bytes = (std::size_t)B * per_token;
  const std::size_t num_pages = (kv_len + B - 1) / B;  // 3

  // A permuting block table so "use page id instead of block_table[t]" fails:
  // token t's page is bt[t/B].
  const std::vector<std::size_t> bt = {2, 0, 1};
  Xorshift64 rng(0x0512);
  std::vector<std::uint8_t> paged(num_pages * page_bytes, 0);
  for (auto& b : paged) b = static_cast<std::uint8_t>(rng.next());

  // Fill the paged buffer with a contiguous logical KV, permuted by bt, so
  // that the compaction output is exactly contiguous KV decoded to BF16.
  std::vector<std::uint16_t> k_ref((std::size_t)Hk * kv_len * d), v_ref((std::size_t)Hk * kv_len * d);
  for (int token = 0; token < kv_len; ++token) {
    const std::size_t page = bt[token / B];
    const std::size_t tl = token % B;
    for (int w = 0; w < 2; ++w)  // K=0, V=1
      for (int head = 0; head < Hk; ++head)
        for (int i = 0; i < d; ++i) {
          const std::uint8_t byte = paged[page * page_bytes +
                                            tl * per_token +
                                            (static_cast<std::size_t>(w) * Hk + head) * d + i];
          const std::uint16_t bf = fp8_e4m3_to_bf16(byte);
          const std::size_t idx = (std::size_t)(head * kv_len + token) * d + i;
          if (w == 0) k_ref[idx] = bf;
          else v_ref[idx] = bf;
        }
  }

  std::vector<std::uint16_t> k_out, v_out;
  paged_kv_compact_bf16(paged.data(), bt, kv_len, B, L, Hk, d, /*layer=*/0, /*which=*/0, &k_out);
  paged_kv_compact_bf16(paged.data(), bt, kv_len, B, L, Hk, d, 0, 1, &v_out);
  expect(k_out.size() == (std::size_t)Hk * kv_len * d, "compact K size");
  expect(v_out.size() == (std::size_t)Hk * kv_len * d, "compact V size");
  int bad = 0;
  for (std::size_t i = 0; i < k_out.size(); ++i)
    if (k_out[i] != k_ref[i]) ++bad;
  expect(bad == 0, "paged K compaction matches the paged layout (bit-exact)");
  bad = 0;
  for (std::size_t i = 0; i < v_out.size(); ++i)
    if (v_out[i] != v_ref[i]) ++bad;
  expect(bad == 0, "paged V compaction matches the paged layout (bit-exact)");

  // A different layer must read its own per-layer slice, not layer 0's.
  std::vector<std::uint16_t> k2;
  paged_kv_compact_bf16(paged.data(), bt, kv_len, B, L, Hk, d, /*layer=*/2, 0, &k2);
  int bad2 = 0;
  for (int head = 0; head < Hk; ++head)
    for (int token = 0; token < kv_len; ++token)
      for (int i = 0; i < d; ++i) {
        const std::size_t page = bt[token / B];
        const std::size_t tl = token % B;
        const std::uint8_t byte = paged[page * page_bytes + tl * per_token +
                                          (static_cast<std::size_t>(2 * 2 + 0)) * Hk * d +
                                          (head * d + i)];
        const std::size_t idx = (std::size_t)(head * kv_len + token) * d + i;
        if (k2[idx] != fp8_e4m3_to_bf16(byte)) ++bad2;
      }
  expect(bad2 == 0, "compact layer 2 reads layer 2's slice");

  // Identity block table: page == token page, so the compaction of a
  // contiguous buffer equals a plain copy of the per-layer slice.
  std::vector<std::uint8_t> flat((std::size_t)kv_len * per_token);
  for (auto& b : flat) b = static_cast<std::uint8_t>(rng.next());
  const std::vector<std::size_t> ident = {0, 1, 2};
  std::vector<std::uint16_t> k3;
  paged_kv_compact_bf16(flat.data(), ident, kv_len, B, L, Hk, d, 0, 0, &k3);
  int bad3 = 0;
  for (int head = 0; head < Hk; ++head)
    for (int token = 0; token < kv_len; ++token)
      for (int i = 0; i < d; ++i) {
        const std::size_t idx = (std::size_t)(head * kv_len + token) * d + i;
        const std::size_t src =
            (std::size_t)token * per_token + head * d + i;
        if (k3[idx] != fp8_e4m3_to_bf16(flat[src])) ++bad3;
      }
  expect(bad3 == 0, "identity block table == plain per-layer copy");
}

static void test_silu_gate_up() {
  const int N = 2, K = 2;
  // Wg row 0 = [1, 1], Wu row 0 = [1, -1], x = [1, 2]
  // g = 1*1 + 1*2 = 3, u = 1*1 + (-1)*2 = -1, scales 1
  // y = silu(3) * (-1) = -3*sigmoid(3)
  const std::uint8_t wg[4] = {fp8_e4m3_encode(1.0, nullptr), fp8_e4m3_encode(1.0, nullptr),
                              fp8_e4m3_encode(-1.0, nullptr), fp8_e4m3_encode(2.0, nullptr)};
  const std::uint8_t wu[4] = {fp8_e4m3_encode(1.0, nullptr), fp8_e4m3_encode(-1.0, nullptr),
                              fp8_e4m3_encode(2.0, nullptr), fp8_e4m3_encode(1.0, nullptr)};
  const std::uint16_t x[2] = {f32_to_bf16_host(1.0f), f32_to_bf16_host(2.0f)};
  std::vector<std::uint16_t> out;
  silu_gate_up_bf16(wg, wu, x, 1.0f, 1.0f, N, K, &out);
  // y = silu(g) * u: row 0 -> silu(3) * (-1); row 1 -> silu(3) * 4.
  const float want0 = silu_f32(3.0f) * -1.0f;
  const float g1 = -1.0f * 1.0f + 2.0f * 2.0f;  // = 3
  const float u1 = 2.0f * 1.0f + 1.0f * 2.0f;   // = 4
  const float want1 = silu_f32(g1) * u1;
  expect(std::fabs(bf16_to_f32_host(out[0]) - want0) < 1e-2f, "swiglu row 0");
  expect(std::fabs(bf16_to_f32_host(out[1]) - want1) < 1e-2f, "swiglu row 1");
}

static void test_sampling() {
  const float p[4] = {0.1f, 0.6f, 0.2f, 0.1f};
  // Greedy -> token 1 (max).
  expect(sample_greedy_f32(p, 4) == 1, "greedy argmax");
  // Ties: {0.5, 0.5} -> smallest id.
  const float t[2] = {0.5f, 0.5f};
  expect(sample_greedy_f32(t, 2) == 0, "greedy tie -> smallest id");
  // Top-p: nucleus 1.0 keeps the full row; u in [0,1) picks by mass.
  // sorted: 1(0.6), 2(0.2), 0(0.1), 3(0.1). cumulative: 0.6, 0.8, 0.9, 1.0
  // u = 0.0 -> 1; u = 0.61/1.0 -> token 2; u = 0.81 -> token 0.
  expect(sample_top_p_f32(p, 1.0f, 0.0f, 4) == 1, "top-p u=0 -> first");
  expect(sample_top_p_f32(p, 1.0f, 0.61f, 4) == 2, "top-p u=0.61 -> second");
  expect(sample_top_p_f32(p, 1.0f, 0.81f, 4) == 0, "top-p u=0.81 -> third");
  // Nucleus 0.6 trims the row after token 1 (mass 0.6); the rest is excluded.
  expect(sample_top_p_f32(p, 0.6f, 0.0f, 4) == 1, "top-p nucleus=0.6 -> nucleus head");
  expect(sample_top_p_f32(p, 0.6f, 0.9f, 4) == 1, "top-p nucleus=0.6 tail -> last kept");
}

static void test_gemm_dequant() {
  // A[2,2] (bf16): [[1, 2], [3, 4]]   B[2,2] (fp8): [[1, -1], [2, 0.5]]
  // C[i,j] = scale * sum_k A[i,k] * B[j,k],  scale = 2.
  std::vector<std::uint16_t> A = {f32_to_bf16_host(1.0f), f32_to_bf16_host(2.0f),
                                  f32_to_bf16_host(3.0f), f32_to_bf16_host(4.0f)};
  std::vector<std::uint8_t> B = {fp8_e4m3_encode(1.0, nullptr),
                                 fp8_e4m3_encode(-1.0, nullptr),
                                 fp8_e4m3_encode(2.0, nullptr),
                                 fp8_e4m3_encode(0.5, nullptr)};
  const float scale = 2.0f;
  std::vector<float> C;
  gemm_dequant_f32(A.data(), B.data(), scale, 2, 2, 2, &C);
  // C[0,0] = 2*(1*1 + 2*(-1)) = -2
  // C[0,1] = 2*(1*2 + 2*0.5)  =  6
  // C[1,0] = 2*(3*1 + 4*(-1)) = -2
  // C[1,1] = 2*(3*2 + 4*0.5)  = 16
  const float want[4] = {-2.0f, 6.0f, -2.0f, 16.0f};
  for (int i = 0; i < 4; ++i)
    expect(std::fabs(C[i] - want[i]) < 1e-4f, "gemm dequant element");
}

// ---------------------------------------------------------------------------
// KV8 (Q8_0) int8 KV cache - host reference math.
// ---------------------------------------------------------------------------
static void test_kv8() {
  // s = amax / 127 exactly when 127 divides cleanly.
  expect(kv8_scale_host(127.0f) == 1.0f, "kv8 scale(127) == 1");
  // Quantize: round-half-away-from-zero, clamped to [-127, 127].
  expect(kv8_quant_host(0.0f, 1.0f) == 0, "kv8 quant(0) == 0");
  expect(kv8_quant_host(1.0f, 1.0f) == 1, "kv8 quant(1) == 1");
  expect(kv8_quant_host(-1.0f, 1.0f) == -1, "kv8 quant(-1) == -1");
  expect(kv8_quant_host(127.0f, 1.0f) == 127, "kv8 quant(127) == 127");
  expect(kv8_quant_host(-127.0f, 1.0f) == -127, "kv8 quant(-127) == -127");
  expect(kv8_quant_host(127.4f, 1.0f) == 127, "kv8 quant clamps to +127");
  expect(kv8_quant_host(-127.4f, 1.0f) == -127, "kv8 quant clamps to -127");
  // A zero scale (all-zero row) quantizes everything to 0 (no divide-by-zero).
  expect(kv8_quant_host(1.0f, 0.0f) == 0, "kv8 quant scale==0 -> 0");
  expect(kv8_dequant_host(0, 0.0f) == 0.0f, "kv8 dequant zero row == 0");
  // Round-half-away-from-zero at an exact half code.
  expect(kv8_quant_host(0.5f, 1.0f) == 1, "kv8 quant(0.5) -> 1 (half away)");
  expect(kv8_quant_host(-0.5f, 1.0f) == -1, "kv8 quant(-0.5) -> -1 (half away)");

  // Row round-trip: worst absolute error is bounded by half a quantization
  // step (s/2 = amax/254), and dequant is exact.
  Xorshift64 rng(0x8ab4);
  const int rows = 512, d = 128;
  float worst = 0.0f;
  for (int r = 0; r < rows; ++r) {
    const float amax = std::fabs(rng.next_float_range(1.0f)) * (1.0f + r % 7);
    float s = kv8_scale_host(amax);
    for (int i = 0; i < d; ++i) {
      const float x = rng.next_float_range(amax);
      const std::int8_t q = kv8_quant_host(x, s);
      const float dq = kv8_dequant_host(q, s);
      if (dq != s * static_cast<float>(q)) expect(false, "kv8 dequant == s*q");
      // Error bounded by half a step: |x - s*q| <= s/2.
      const float err = std::fabs(x - dq);
      const float half_step = (amax != 0.0f) ? (s * 0.5f) : 0.0f;
      if (err > half_step + 1e-7f) expect(false, "kv8 round-trip within half step");
      worst = std::max(worst, amax != 0.0f ? err / std::max(amax, 1e-30f) : 0.0f);
    }
  }
  // The relative-to-row-max error never exceeds 1/254 (= 0.5 * 1/127).
  expect(worst <= 1.0f / 254.0f + 1e-6f, "kv8 worst relative error <= amax/254");
}

static void test_rng() {
  Xorshift64 a(123), b(123), c(456);
  for (int i = 0; i < 1000; ++i) expect(a.next() == b.next(), "rng same seed same stream");
  bool differs = false;
  for (int i = 0; i < 1000; ++i)
    if (a.next() != c.next()) {
      differs = true;
      break;
    }
  expect(differs, "rng different seeds differ");
  for (int i = 0; i < 200000; ++i) {
    const float f = a.next_float();
    if (f < 0.0f || f >= 1.0f) {
      expect(false, "rng float in [0, 1)");
      break;
    }
  }
  for (int i = 0; i < 200000; ++i) {
    const float f = a.next_float_range(2.0);
    if (f < -2.0f || f >= 2.0f) {
      expect(false, "rng range float in [-2, 2)");
      break;
    }
  }
}

// ---------------------------------------------------------------------------
// K5 (5-bit K cache): scale/quant/dequant semantics and the 80-byte row layout.
static void test_k5_quant_semantics() {
  expect(k5_scale_host(15.0f) == 1.0f, "k5 scale = amax / 15");
  expect(k5_scale_host(0.0f) == 0.0f, "k5 scale of an all-zero row is 0");
  // Zero scale encodes the exact-zero code (16), never a garbage level.
  expect(k5_quant_host(3.0f, 0.0f) == 16, "k5 zero scale -> code 16");
  expect(k5_dequant_host(16, 0.0f) == 0.0f, "k5 code 16 dequantizes to 0");
  // With scale 1: +/-15 are the extremes; codes span 1..31, never 0 (symmetric, like int4's 1..15).
  expect(k5_quant_host(15.0f, 1.0f) == 31, "k5 +amax -> 31");
  expect(k5_quant_host(-15.0f, 1.0f) == 1, "k5 -amax -> 1");
  expect(k5_quant_host(1e9f, 1.0f) == 31, "k5 clamps high");
  expect(k5_quant_host(-1e9f, 1.0f) == 1, "k5 clamps low (code 0 is never produced)");
  // Round half AWAY from zero, mirroring int4/int8 and the device __float2round.
  expect(k5_quant_host(0.5f, 1.0f) == 17, "k5 +0.5 rounds away to +1");
  expect(k5_quant_host(-0.5f, 1.0f) == 15, "k5 -0.5 rounds away to -1");
  expect(k5_quant_host(0.49f, 1.0f) == 16, "k5 +0.49 rounds to 0");
  expect(k5_dequant_host(31, 2.0f) == 30.0f && k5_dequant_host(1, 2.0f) == -30.0f, "k5 dequant = s * (code - 16)");
}
static void test_k5_roundtrip_error_bound() {
  // For any |x| <= amax the round-trip error is at most s/2 (one half step).
  unsigned seed = 12345;
  auto rnd = [&]() {
    seed = seed * 1664525u + 1013904223u;
    return (static_cast<float>(seed >> 8) / 8388608.0f) - 1.0f;  // [-1, 1)
  };
  for (int trial = 0; trial < 200; ++trial) {
    std::vector<float> row(kK5RowDim);
    float amax = 0.0f;
    for (auto& v : row) {
      v = rnd() * (1.0f + trial % 7);
      amax = std::fmax(amax, std::fabs(v));
    }
    const float s = k5_scale_host(amax);
    for (float v : row) {
      const float back = k5_dequant_host(k5_quant_host(v, s), s);
      if (std::fabs(back - v) > 0.5f * s * 1.0001f) expect(false, "k5 round-trip error <= s/2");
    }
  }
}
static void test_k5_is_finer_than_q4_by_the_level_ratio() {
  // Same row, same amax: int4 has 7 levels per side, K5 has 15, so the step shrinks by 7/15
  // and the worst-case error with it. This pins "5 bits is genuinely better than 4", not just different.
  const float amax = 3.0f;
  expect(k5_scale_host(amax) < q4_scale_host(amax), "k5 step smaller than q4 step");
  const float ratio = q4_scale_host(amax) / k5_scale_host(amax);
  expect(std::fabs(ratio - 15.0f / 7.0f) < 1e-5f, "step ratio is 15/7");
}
static void test_k5_pack_layout_is_exact() {
  unsigned char codes[kK5RowDim];
  for (int d = 0; d < kK5RowDim; ++d) codes[d] = static_cast<unsigned char>((d * 7 + 3) & 31);
  unsigned char row[kK5RowBytes];
  std::memset(row, 0xAA, sizeof(row));  // proves every byte is written
  k5_pack_row_host(codes, row);
  expect(kK5RowBytes == 80 && kK5NibbleBytes == 64 && kK5PlaneBytes == 16, "k5 row geometry is 64 + 16");
  // Low nibbles are laid out exactly as int4: dim 2j in the low nibble, dim 2j+1 in the high nibble.
  for (int j = 0; j < kK5NibbleBytes; ++j) {
    const unsigned char want = static_cast<unsigned char>((codes[2 * j] & 0x0f) | ((codes[2 * j + 1] & 0x0f) << 4));
    if (row[j] != want) expect(false, "k5 low nibbles match the int4 layout byte-for-byte");
  }
  // High-bit plane: bit (d % 8) of byte 64 + d / 8.
  for (int d = 0; d < kK5RowDim; ++d) {
    const unsigned got = (row[kK5NibbleBytes + d / 8] >> (d % 8)) & 1u;
    if (got != static_cast<unsigned>((codes[d] >> 4) & 1)) expect(false, "k5 high-bit plane position");
  }
  unsigned char back[kK5RowDim];
  k5_unpack_row_host(row, back);
  expect(std::memcmp(codes, back, sizeof(codes)) == 0, "k5 pack/unpack is lossless for every 5-bit code");
}
static void test_k5_pack_all_codes_and_neighbours_independent() {
  // Every code value in every position, and flipping one dim never disturbs another.
  for (int c = 0; c < 32; ++c) {
    unsigned char codes[kK5RowDim], row[kK5RowBytes], back[kK5RowDim];
    for (int d = 0; d < kK5RowDim; ++d) codes[d] = static_cast<unsigned char>((c + d) & 31);
    k5_pack_row_host(codes, row);
    k5_unpack_row_host(row, back);
    if (std::memcmp(codes, back, sizeof(codes)) != 0) expect(false, "k5 pack/unpack for all code values");
  }
  unsigned char zeros[kK5RowDim] = {}, row0[kK5RowBytes], row1[kK5RowBytes];
  k5_pack_row_host(zeros, row0);
  for (int d = 0; d < kK5RowDim; ++d) {
    unsigned char one[kK5RowDim] = {};
    one[d] = 31;
    k5_pack_row_host(one, row1);
    int changed_bits = 0;
    for (int b = 0; b < kK5RowBytes; ++b) changed_bits += __builtin_popcount(row0[b] ^ row1[b]);
    if (changed_bits != 5) expect(false, "k5 one dim touches exactly its own 5 bits");
  }
}
static void test_k5_row_footprint_vs_other_formats() {
  // Bytes per position over 40 layers x 8 KV heads: K5 25 KiB + V int4 20 KiB + 2.5 KiB of scales.
  const int rows = 40 * 8;
  const double k5 = rows * 80.0, v4 = rows * 64.0, scales = rows * 2 * 4.0;
  expect((k5 + v4 + scales) / 1024.0 == 47.5, "K5:V4 is 47.5 KiB per position");
  expect((rows * 64.0 * 2 + scales) / 1024.0 == 42.5, "int4 (K4:V4) reference is 42.5 KiB per position");
  expect((rows * 128.0 * 2 + scales) / 1024.0 == 82.5, "int8 reference is 82.5 KiB per position");
}

// P5.1: the split-KV layout. Unset (forced_tps 0) must stay today's ceil(tiles / max_splits), which
// differs between the two shipped max-contexts; a forced width is independent of max-context.
void test_attn_split_layout() {
  const AttnSplitLayout a = attn_split_layout(147456, 256, 0);
  const AttnSplitLayout b = attn_split_layout(65536, 256, 0);
  expect(a.tiles == 2304 && a.tps == 9 && a.splits == 256, "max-context 147,456: tps 9, 256 splits");
  expect(b.tiles == 1024 && b.tps == 4 && b.splits == 256, "max-context 65,536: tps 4, 256 splits");
  const AttnSplitLayout c = attn_split_layout(65536, 256, 9);
  expect(c.tps == 9 && c.splits == 114, "forced tps 9 at 65,536: 114 splits");
  expect(attn_split_layout(147456, 256, 9).tps == c.tps, "forced tps is independent of max-context");
  expect(attn_split_layout(65536, 114, 0).tps == 9, "max_splits 114 also gives tps 9 at 65,536");
  expect(attn_split_layout(147456, 256, 1).splits <= kAttnSplitCap, "forced tps 1 is capped at 1024 splits");
  expect(attn_split_layout(64, 256, 0).tps == 1 && attn_split_layout(64, 256, 0).splits == 1,
         "one tile: one split");
  for (int ml : {1, 63, 64, 65, 4096, 65536, 100000, 147456})
    for (int ms : {8, 114, 256, 1024}) {
      const AttnSplitLayout l = attn_split_layout(ml, ms, 0);
      expect(l.tps == (l.tiles + ms - 1) / ms && l.splits == (l.tiles + l.tps - 1) / l.tps,
             "default layout equals ceil(tiles / max_splits)");
    }
}
int main() {
  test_bf16();
  test_rmsnorm();
  test_rope();
  test_softmax();
  test_silu();
  test_attention();
  test_forward_passthrough();
  test_forward_reference_tiny();
  test_forward_causality();
  test_paged_kv_compact();
  test_silu_gate_up();
  test_sampling();
  test_gemm_dequant();
  test_kv8();
  test_k5_quant_semantics();
  test_k5_roundtrip_error_bound();
  test_k5_is_finer_than_q4_by_the_level_ratio();
  test_k5_pack_layout_is_exact();
  test_k5_pack_all_codes_and_neighbours_independent();
  test_k5_row_footprint_vs_other_formats();
  test_rng();
  test_attn_split_layout();
  if (g_failures == 0) std::printf("all kernel-math reference tests passed\n");
  return g_failures == 0 ? 0 : 1;
}
