/**
 * Pulser V6.1mom (523.5M) — Pure Zero-Dependency WebGPU WGSL Streaming Inference Engine
 *
 * Architecture (Zero Self-Attention, Zero KV Cache, Constant 188.74 MB O(1) MoM v2 State):
 *   - 18L Hard 0/1 ALIF Cortical Columns (40 cols x 32 neurons = 1,280 spiking neurons/layer)
 *   - 9 Key-Addressed Decoupled Frozen MoM v2 Banks (1 Shared + 31 Routed Top-1, 30 slots frozen!)
 *   - 18L SwiGLU Slow-Weight Knowledge Store (1280 -> 4096 -> 1280)
 *   - Global Salience Topic Anchor (M_topic) + Anti-Ghost Lexical Copy Gate (z_copy)
 *   - Hybrid Q4_0 backbone + Q8_0 tied 65,536 Embedding/LM-Head + Exact FP32 bio/norms/routers
 *   - 100% Core WebGPU 1.0 WGSL (zero shader-f16 extension required!)
 *
 * Apache-2.0 License · Author: Huang Liang (Pulser Project)
 */

const WGSL_MODULES = {
emb_lookup_q8: /* wgsl */ `
struct EmbLookupParams { tok_id: u32, d_model: u32, n_blocks: u32, _pad: u32 };
@group(0) @binding(0) var<uniform> u_emb: EmbLookupParams;
@group(0) @binding(1) var<storage, read> b_emb_qs: array<u32>;
@group(0) @binding(2) var<storage, read> b_emb_sc: array<u32>;
@group(0) @binding(3) var<storage, read_write> b_emb_out: array<f32>;
@group(0) @binding(4) var<storage, read_write> b_h_out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u_emb.d_model) { return; }
  let blk = i >> 5u;
  let sc_idx = u_emb.tok_id * u_emb.n_blocks + blk;
  let sc_pair = unpack2x16float(b_emb_sc[sc_idx >> 1u]);
  let sc = select(sc_pair.x, sc_pair.y, (sc_idx & 1u) != 0u);
  let q_u32 = b_emb_qs[u_emb.tok_id * (u_emb.d_model >> 2u) + (i >> 2u)];
  let q_v4 = unpack4x8snorm(q_u32);
  let lane = i & 3u;
  var qv: f32 = q_v4.x;
  if (lane == 1u) { qv = q_v4.y; }
  else if (lane == 2u) { qv = q_v4.z; }
  else if (lane == 3u) { qv = q_v4.w; }
  let val = qv * sc;
  b_emb_out[i] = val;
  b_h_out[i] = val;
}
`,

topic_step: /* wgsl */ `
struct TopicParams { d_model: u32, _p1: u32, _p2: u32, _p3: u32 };
@group(0) @binding(0) var<uniform> u_top: TopicParams;
@group(0) @binding(1) var<storage, read> b_top_emb: array<f32>;
@group(0) @binding(2) var<storage, read> b_top_w: array<f32>;
@group(0) @binding(3) var<storage, read> b_top_b: array<f32>;
@group(0) @binding(4) var<storage, read_write> b_t_num: array<f32>;
@group(0) @binding(5) var<storage, read_write> b_t_den: array<f32>;
@group(0) @binding(6) var<storage, read_write> b_topic_prev: array<f32>;

var<workgroup> sh_red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  var acc: f32 = 0.0;
  for (var i = tid; i < u_top.d_model; i += 256u) {
    acc += b_top_emb[i] * b_top_w[i];
  }
  sh_red[tid] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) { sh_red[tid] += sh_red[tid + s]; }
    workgroupBarrier();
  }
  let sal = 1.0 / (1.0 + exp(clamp(-(sh_red[0] + b_top_b[0]), -80.0, 80.0)));
  let den_prev = max(b_t_den[0], 1e-4);
  for (var i = tid; i < u_top.d_model; i += 256u) {
    let tn = b_t_num[i];
    b_topic_prev[i] = tn / den_prev;
    b_t_num[i] = tn + sal * b_top_emb[i];
  }
  workgroupBarrier();
  if (tid == 0u) {
    b_t_den[0] = b_t_den[0] + sal;
  }
}
`,

layernorm_1d: /* wgsl */ `
struct LNParams { d_model: u32, has_affine: u32, _p2: u32, _p3: u32 };
@group(0) @binding(0) var<uniform> u_ln: LNParams;
@group(0) @binding(1) var<storage, read> b_ln_x: array<f32>;
@group(0) @binding(2) var<storage, read> b_ln_w: array<f32>;
@group(0) @binding(3) var<storage, read> b_ln_b: array<f32>;
@group(0) @binding(4) var<storage, read_write> b_ln_y: array<f32>;

var<workgroup> sh_ln1: array<f32, 256>;
var<workgroup> sh_ln2: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let d = u_ln.d_model;
  var s1: f32 = 0.0;
  var s2: f32 = 0.0;
  for (var i = tid; i < d; i += 256u) {
    let v = b_ln_x[i];
    s1 += v;
    s2 += v * v;
  }
  sh_ln1[tid] = s1;
  sh_ln2[tid] = s2;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) {
      sh_ln1[tid] += sh_ln1[tid + s];
      sh_ln2[tid] += sh_ln2[tid + s];
    }
    workgroupBarrier();
  }
  let mean = sh_ln1[0] / f32(d);
  let var_val = max(sh_ln2[0] / f32(d) - mean * mean, 0.0);
  let inv_std = inverseSqrt(var_val + 1e-5);
  for (var i = tid; i < d; i += 256u) {
    let n = (b_ln_x[i] - mean) * inv_std;
    if (u_ln.has_affine != 0u) {
      b_ln_y[i] = n * b_ln_w[i] + b_ln_b[i];
    } else {
      b_ln_y[i] = n;
    }
  }
}
`,

shortconv4_silu: /* wgsl */ `
struct ConvParams { channels: u32, _p1: u32, _p2: u32, _p3: u32 };
@group(0) @binding(0) var<uniform> u_conv: ConvParams;
@group(0) @binding(1) var<storage, read> b_conv_x: array<f32>;
@group(0) @binding(2) var<storage, read_write> b_conv_buf: array<f32>;
@group(0) @binding(3) var<storage, read> b_conv_w: array<f32>;
@group(0) @binding(4) var<storage, read> b_conv_b: array<f32>;
@group(0) @binding(5) var<storage, read_write> b_conv_y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  if (c >= u_conv.channels) { return; }
  let b0 = b_conv_buf[c * 3u + 0u];
  let b1 = b_conv_buf[c * 3u + 1u];
  let b2 = b_conv_buf[c * 3u + 2u];
  let x = b_conv_x[c];
  let y = b0 * b_conv_w[c * 4u + 0u]
        + b1 * b_conv_w[c * 4u + 1u]
        + b2 * b_conv_w[c * 4u + 2u]
        + x  * b_conv_w[c * 4u + 3u]
        + b_conv_b[c];
  b_conv_y[c] = y / (1.0 + exp(clamp(-y, -80.0, 80.0)));
  b_conv_buf[c * 3u + 0u] = b1;
  b_conv_buf[c * 3u + 1u] = b2;
  b_conv_buf[c * 3u + 2u] = x;
}
`,

matvec_q4: /* wgsl */ `
struct MVQ4Params { out_dim: u32, in_dim: u32, mode: u32, _pad: u32 };
@group(0) @binding(0) var<uniform> u_mv: MVQ4Params;
@group(0) @binding(1) var<storage, read> b_mv_x: array<f32>;
@group(0) @binding(2) var<storage, read> b_mv_qs: array<u32>;
@group(0) @binding(3) var<storage, read> b_mv_sc: array<u32>;
@group(0) @binding(4) var<storage, read> b_mv_bias: array<f32>;
@group(0) @binding(5) var<storage, read> b_mv_extra: array<f32>;
@group(0) @binding(6) var<storage, read_write> b_mv_y: array<f32>;

var<workgroup> sh_mv: array<f32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let sub = lid.x >> 5u;
  let lane = lid.x & 31u;
  let row = wgid.x * 4u + sub;
  let valid = row < u_mv.out_dim;
  let n_blocks = u_mv.in_dim >> 5u;
  let row_q_base = row * (u_mv.in_dim >> 3u);
  let row_s_base = row * n_blocks;

  var acc: f32 = 0.0;
  if (valid) {
    for (var b = lane; b < n_blocks; b += 32u) {
      let s_idx = row_s_base + b;
      let sc_pair = unpack2x16float(b_mv_sc[s_idx >> 1u]);
      let sc = select(sc_pair.x, sc_pair.y, (s_idx & 1u) != 0u);
      let qb = row_q_base + (b << 2u);
      let xb = b << 5u;
      var blk_dot: f32 = 0.0;
      for (var w = 0u; w < 4u; w++) {
        let p = b_mv_qs[qb + w];
        let xi = xb + (w << 3u);
        blk_dot += (f32(p & 15u) - 8.0) * b_mv_x[xi + 0u];
        blk_dot += (f32((p >> 4u) & 15u) - 8.0) * b_mv_x[xi + 1u];
        blk_dot += (f32((p >> 8u) & 15u) - 8.0) * b_mv_x[xi + 2u];
        blk_dot += (f32((p >> 12u) & 15u) - 8.0) * b_mv_x[xi + 3u];
        blk_dot += (f32((p >> 16u) & 15u) - 8.0) * b_mv_x[xi + 4u];
        blk_dot += (f32((p >> 20u) & 15u) - 8.0) * b_mv_x[xi + 5u];
        blk_dot += (f32((p >> 24u) & 15u) - 8.0) * b_mv_x[xi + 6u];
        blk_dot += (f32((p >> 28u) & 15u) - 8.0) * b_mv_x[xi + 7u];
      }
      acc += blk_dot * sc;
    }
  }
  sh_mv[lid.x] = acc;
  workgroupBarrier();
  if (lane < 16u) { sh_mv[lid.x] += sh_mv[lid.x + 16u]; }
  workgroupBarrier();
  if (lane < 8u) { sh_mv[lid.x] += sh_mv[lid.x + 8u]; }
  workgroupBarrier();
  if (lane < 4u) { sh_mv[lid.x] += sh_mv[lid.x + 4u]; }
  workgroupBarrier();
  if (lane < 2u) { sh_mv[lid.x] += sh_mv[lid.x + 2u]; }
  workgroupBarrier();
  if (lane == 0u && valid) {
    let val = sh_mv[lid.x] + sh_mv[lid.x + 1u];
    if (u_mv.mode == 0u) {
      b_mv_y[row] = val;
    } else if (u_mv.mode == 1u) {
      b_mv_y[row] = b_mv_y[row] + val;
    } else if (u_mv.mode == 2u) {
      b_mv_y[row] = val + b_mv_bias[row];
    } else {
      b_mv_y[row] = val + b_mv_bias[row] + b_mv_extra[row];
    }
  }
}
`,

alif_col_step: /* wgsl */ `
struct ALIFParams { layer_idx: u32, _p1: u32, _p2: u32, _p3: u32 };
@group(0) @binding(0) var<uniform> u_alif: ALIFParams;
@group(0) @binding(1) var<storage, read> b_alif_inp: array<f32>;
@group(0) @binding(2) var<storage, read> b_alif_bio: array<f32>;
@group(0) @binding(3) var<storage, read> b_alif_wloc: array<f32>;
@group(0) @binding(4) var<storage, read_write> b_alif_st: array<f32>;
@group(0) @binding(5) var<storage, read_write> b_alif_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> b_sr_log: array<f32>;

var<workgroup> sh_sp: array<f32, 32>;
var<workgroup> sh_sr: array<f32, 32>;

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let g = wgid.x;
  let i = lid.x;
  let idx = g * 32u + i;
  let w_base = g * 1024u;

  let lv = b_alif_bio[0u * 1280u + idx];
  let sv = b_alif_bio[1u * 1280u + idx];
  let la = b_alif_bio[2u * 1280u + idx];
  let ba = b_alif_bio[3u * 1280u + idx];
  let t0 = b_alif_bio[4u * 1280u + idx];

  let vn = b_alif_st[0u * 1280u + idx];
  let sn = b_alif_st[1u * 1280u + idx];
  let an = b_alif_st[2u * 1280u + idx];

  sh_sp[i] = sn;
  workgroupBarrier();
  var lat0: f32 = 0.0;
  for (var j = 0u; j < 32u; j++) {
    lat0 += sh_sp[j] * b_alif_wloc[w_base + j * 32u + i];
  }
  let vp0 = lv * vn + sv * b_alif_inp[idx] + lat0;
  let th0 = t0 + ba * an;
  let sn0 = select(0.0, 1.0, (vp0 - th0) >= 0.0);
  let vn0 = vp0 - th0 * sn0;
  let an0 = la * an + (1.0 - la) * sn0;

  workgroupBarrier();
  sh_sp[i] = sn0;
  workgroupBarrier();
  var lat1: f32 = 0.0;
  for (var j = 0u; j < 32u; j++) {
    lat1 += sh_sp[j] * b_alif_wloc[w_base + j * 32u + i];
  }
  let vp1 = lv * vn0 + lat1;
  let th1 = t0 + ba * an0;
  let sn1 = select(0.0, 1.0, (vp1 - th1) >= 0.0);
  let vn1 = vp1 - th1 * sn1;
  let an1 = la * an0 + (1.0 - la) * sn1;

  b_alif_st[0u * 1280u + idx] = vn1;
  b_alif_st[1u * 1280u + idx] = sn1;
  b_alif_st[2u * 1280u + idx] = an1;

  let sr = 0.5 * (sn0 + sn1);
  b_alif_out[idx] = tanh(clamp(vn1, -20.0, 20.0)) + sr;

  sh_sr[i] = sr;
  workgroupBarrier();
  if (i < 16u) { sh_sr[i] += sh_sr[i + 16u]; }
  workgroupBarrier();
  if (i < 8u) { sh_sr[i] += sh_sr[i + 8u]; }
  workgroupBarrier();
  if (i < 4u) { sh_sr[i] += sh_sr[i + 4u]; }
  workgroupBarrier();
  if (i < 2u) { sh_sr[i] += sh_sr[i + 2u]; }
  workgroupBarrier();
  if (i == 0u) {
    b_sr_log[u_alif.layer_idx * 40u + g] = (sh_sr[0] + sh_sr[1]) / 32.0;
  }
}
`,

mom_gates_and_router: /* wgsl */ `
struct MoMPrepParams { bank_idx: u32, is_lexical: u32, n_routed: u32, _pad: u32 };
@group(0) @binding(0) var<uniform> u_mp: MoMPrepParams;
@group(0) @binding(1) var<storage, read> b_mp_hn: array<f32>;
@group(0) @binding(2) var<storage, read> b_mp_prev_hn: array<f32>;
@group(0) @binding(3) var<storage, read> b_mp_wg_w: array<f32>;
@group(0) @binding(4) var<storage, read> b_mp_wg_b: array<f32>;
@group(0) @binding(5) var<storage, read> b_mp_rt_w: array<f32>;
@group(0) @binding(6) var<storage, read_write> b_mp_meta: array<f32>;
@group(0) @binding(7) var<storage, read_write> b_mp_slots: array<u32>;

var<workgroup> sh_sw: array<f32, 32>;
var<workgroup> sh_sr_rt: array<f32, 32>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  if (tid < 20u) {
    var d_acc: f32 = b_mp_wg_b[tid];
    var b_acc: f32 = b_mp_wg_b[20u + tid];
    let d_base = tid * 1280u;
    let b_base = (20u + tid) * 1280u;
    for (var i = 0u; i < 1280u; i++) {
      let x = b_mp_hn[i];
      d_acc += b_mp_wg_w[d_base + i] * x;
      b_acc += b_mp_wg_w[b_base + i] * x;
    }
    let dec = 0.80 + 0.19995 / (1.0 + exp(clamp(-d_acc, -80.0, 80.0)));
    let beta = 1.95 / (1.0 + exp(clamp(-b_acc, -80.0, 80.0)));
    b_mp_meta[tid] = dec;
    b_mp_meta[20u + tid] = dec * beta;
  }
  if (tid >= 32u && tid < 32u + u_mp.n_routed) {
    let e = tid - 32u;
    let r_base = e * 1280u;
    var acc_w: f32 = 0.0;
    var acc_r: f32 = 0.0;
    for (var i = 0u; i < 1280u; i++) {
      let w = b_mp_rt_w[r_base + i];
      acc_w += w * b_mp_prev_hn[i];
      acc_r += w * b_mp_hn[i];
    }
    sh_sw[e] = 1.0 / (1.0 + exp(clamp(-acc_w, -80.0, 80.0)));
    sh_sr_rt[e] = 1.0 / (1.0 + exp(clamp(-acc_r, -80.0, 80.0)));
  }
  workgroupBarrier();
  if (tid == 0u) {
    var best_gw: f32 = -1.0;
    var best_sw: u32 = 0u;
    var best_gr: f32 = -1.0;
    var best_sr: u32 = 0u;
    for (var e = 0u; e < u_mp.n_routed; e++) {
      if (sh_sw[e] > best_gw) { best_gw = sh_sw[e]; best_sw = e; }
      if (sh_sr_rt[e] > best_gr) { best_gr = sh_sr_rt[e]; best_sr = e; }
    }
    b_mp_meta[40u] = best_gw;
    b_mp_meta[41u] = f32(best_sw);
    b_mp_meta[42u] = best_gr;
    b_mp_meta[43u] = f32(best_sr);
    b_mp_slots[u_mp.bank_idx * 2u + 0u] = best_sw;
    b_mp_slots[u_mp.bank_idx * 2u + 1u] = best_sr;
  }
}
`,

norm_kq_and_lexv: /* wgsl */ `
struct NormKQParams { is_lexical: u32, _p1: u32, _p2: u32, _p3: u32 };
@group(0) @binding(0) var<uniform> u_nkq: NormKQParams;
@group(0) @binding(1) var<storage, read_write> b_k: array<f32>;
@group(0) @binding(2) var<storage, read_write> b_q: array<f32>;
@group(0) @binding(3) var<storage, read> b_emb_lex: array<f32>;
@group(0) @binding(4) var<storage, read_write> b_v_lex: array<f32>;

var<workgroup> sh_nk: array<f32, 128>;
var<workgroup> sh_nq: array<f32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let wg = wgid.x;
  let tid = lid.x;
  if (wg < 20u) {
    let idx = wg * 128u + tid;
    let kv = b_k[idx];
    let qv = b_q[idx];
    sh_nk[tid] = kv * kv;
    sh_nq[tid] = qv * qv;
    workgroupBarrier();
    for (var s = 64u; s > 0u; s >>= 1u) {
      if (tid < s) {
        sh_nk[tid] += sh_nk[tid + s];
        sh_nq[tid] += sh_nq[tid + s];
      }
      workgroupBarrier();
    }
    b_k[idx] = kv * inverseSqrt(sh_nk[0] + 1e-6);
    b_q[idx] = qv * inverseSqrt(sh_nq[0] + 1e-6);
  } else if (wg == 20u && u_nkq.is_lexical != 0u) {
    var ss: f32 = 0.0;
    for (var i = tid; i < 1280u; i += 128u) {
      let e = b_emb_lex[i];
      ss += e * e;
    }
    sh_nk[tid] = ss;
    workgroupBarrier();
    for (var s = 64u; s > 0u; s >>= 1u) {
      if (tid < s) { sh_nk[tid] += sh_nk[tid + s]; }
      workgroupBarrier();
    }
    let inv = inverseSqrt(sh_nk[0] + 1e-6);
    for (var i = tid; i < 1280u; i += 128u) {
      b_v_lex[i] = b_emb_lex[i] * inv + b_v_lex[i];
    }
  }
}
`,

mom_delta_step: /* wgsl */ `
@group(0) @binding(0) var<storage, read> b_mom_k: array<f32>;
@group(0) @binding(1) var<storage, read> b_mom_q: array<f32>;
@group(0) @binding(2) var<storage, read> b_mom_v: array<f32>;
@group(0) @binding(3) var<storage, read> b_mom_meta: array<f32>;
@group(0) @binding(4) var<storage, read_write> b_M_sh: array<f32>;
@group(0) @binding(5) var<storage, read_write> b_M_rt: array<f32>;
@group(0) @binding(6) var<storage, read_write> b_mom_r: array<f32>;

var<workgroup> sh_k_vec: array<f32, 128>;
var<workgroup> sh_q_vec: array<f32, 128>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let hh = wgid.x;
  let vi = lid.x;

  let kq_base = hh * 128u;
  sh_k_vec[vi] = b_mom_k[kq_base + vi];
  sh_k_vec[vi + 64u] = b_mom_k[kq_base + vi + 64u];
  sh_q_vec[vi] = b_mom_q[kq_base + vi];
  sh_q_vec[vi + 64u] = b_mom_q[kq_base + vi + 64u];
  workgroupBarrier();

  let dec = b_mom_meta[hh];
  let eta = b_mom_meta[20u + hh];
  let gw = b_mom_meta[40u];
  let sw = u32(b_mom_meta[41u] + 0.5);
  let gr = b_mom_meta[42u];
  let sr = u32(b_mom_meta[43u] + 0.5);
  let v_val = b_mom_v[hh * 64u + vi];

  let sh_base = hh * 8192u;
  var v_old_sh: f32 = 0.0;
  for (var ki = 0u; ki < 128u; ki++) {
    v_old_sh += sh_k_vec[ki] * b_M_sh[sh_base + ki * 64u + vi];
  }
  let dv_sh = v_val - v_old_sh;
  var r_sh: f32 = 0.0;
  for (var ki = 0u; ki < 128u; ki++) {
    let idx = sh_base + ki * 64u + vi;
    let m_new = dec * b_M_sh[idx] + eta * sh_k_vec[ki] * dv_sh;
    b_M_sh[idx] = m_new;
    r_sh += sh_q_vec[ki] * m_new;
  }

  let slot_stride = 20u * 8192u;
  let w_base = sw * slot_stride + hh * 8192u;
  var v_old_w: f32 = 0.0;
  for (var ki = 0u; ki < 128u; ki++) {
    v_old_w += sh_k_vec[ki] * b_M_rt[w_base + ki * 64u + vi];
  }
  let dv_w = v_val - v_old_w;
  let eta_w = eta * gw;
  var r_rt: f32 = 0.0;
  if (sr == sw) {
    for (var ki = 0u; ki < 128u; ki++) {
      let idx = w_base + ki * 64u + vi;
      let m_new = dec * b_M_rt[idx] + eta_w * sh_k_vec[ki] * dv_w;
      b_M_rt[idx] = m_new;
      r_rt += sh_q_vec[ki] * m_new;
    }
  } else {
    for (var ki = 0u; ki < 128u; ki++) {
      let idx = w_base + ki * 64u + vi;
      b_M_rt[idx] = dec * b_M_rt[idx] + eta_w * sh_k_vec[ki] * dv_w;
    }
    let r_base = sr * slot_stride + hh * 8192u;
    for (var ki = 0u; ki < 128u; ki++) {
      r_rt += sh_q_vec[ki] * b_M_rt[r_base + ki * 64u + vi];
    }
  }

  b_mom_r[hh * 64u + vi] = r_sh + r_rt * gr;
}
`,

swiglu_mul: /* wgsl */ `
struct SwiGLUParams { d_ffn: u32, _p1: u32, _p2: u32, _p3: u32 };
@group(0) @binding(0) var<uniform> u_sg: SwiGLUParams;
@group(0) @binding(1) var<storage, read> b_sg_ab: array<f32>;
@group(0) @binding(2) var<storage, read_write> b_sg_mid: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u_sg.d_ffn) { return; }
  let a = b_sg_ab[i];
  let b = b_sg_ab[u_sg.d_ffn + i];
  b_sg_mid[i] = (a / (1.0 + exp(clamp(-a, -80.0, 80.0)))) * b;
}
`,

copy_gate_and_rnorm: /* wgsl */ `
@group(0) @binding(0) var<storage, read> b_cg_hfin: array<f32>;
@group(0) @binding(1) var<storage, read> b_cg_rlex: array<f32>;
@group(0) @binding(2) var<storage, read> b_cg_w0: array<f32>;
@group(0) @binding(3) var<storage, read> b_cg_aux: array<f32>; // [0..127]=b0, [128..255]=w2, [256]=b2, [257]=scale
@group(0) @binding(4) var<storage, read_write> b_cg_runit: array<f32>;
@group(0) @binding(5) var<storage, read_write> b_cg_gcopy: array<f32>;

var<workgroup> sh_cg: array<f32, 128>;
var<workgroup> sh_hid: array<f32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  var ss: f32 = 0.0;
  for (var i = tid; i < 1280u; i += 128u) {
    let v = b_cg_rlex[i];
    ss += v * v;
  }
  sh_cg[tid] = ss;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) {
    if (tid < s) { sh_cg[tid] += sh_cg[tid + s]; }
    workgroupBarrier();
  }
  let r_sum2 = sh_cg[0];
  let r_rms = sqrt(r_sum2 / 1280.0 + 1e-6);
  let r_inv = inverseSqrt(r_sum2 + 1e-6);
  for (var i = tid; i < 1280u; i += 128u) {
    b_cg_runit[i] = b_cg_rlex[i] * r_inv;
  }

  let row_base = tid * 1281u;
  var acc: f32 = b_cg_aux[tid];
  for (var i = 0u; i < 1280u; i++) {
    acc += b_cg_w0[row_base + i] * b_cg_hfin[i];
  }
  acc += b_cg_w0[row_base + 1280u] * r_rms;
  let act = acc / (1.0 + exp(clamp(-acc, -80.0, 80.0)));
  sh_hid[tid] = act * b_cg_aux[128u + tid];
  workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) {
    if (tid < s) { sh_hid[tid] += sh_hid[tid + s]; }
    workgroupBarrier();
  }
  if (tid == 0u) {
    let logit = sh_hid[0] + b_cg_aux[256u];
    let cs = b_cg_aux[257u];
    let sp = select(log(1.0 + exp(clamp(cs, -80.0, 20.0))), cs, cs > 20.0);
    b_cg_gcopy[0] = sp / (1.0 + exp(clamp(-logit, -80.0, 80.0)));
  }
}
`,

lm_head_q8_fused: /* wgsl */ `
struct LMHeadParams { vocab: u32, d_model: u32, _p2: u32, _p3: u32 };
@group(0) @binding(0) var<uniform> u_lm: LMHeadParams;
@group(0) @binding(1) var<storage, read> b_lm_hfin: array<f32>;
@group(0) @binding(2) var<storage, read> b_lm_runit: array<f32>;
@group(0) @binding(3) var<storage, read> b_lm_gcopy: array<f32>;
@group(0) @binding(4) var<storage, read> b_lm_qs: array<u32>;
@group(0) @binding(5) var<storage, read> b_lm_sc: array<u32>;
@group(0) @binding(6) var<storage, read> b_lm_bias: array<f32>;
@group(0) @binding(7) var<storage, read> b_lm_invn: array<f32>;
@group(0) @binding(8) var<storage, read_write> b_lm_logits: array<f32>;

var<workgroup> sh_lm_h: array<f32, 128>;
var<workgroup> sh_lm_r: array<f32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let sub = lid.x >> 5u;
  let lane = lid.x & 31u;
  let row = wgid.x * 4u + sub;
  let valid = row < u_lm.vocab;
  let n_blocks = u_lm.d_model >> 5u;
  let row_q_base = row * (u_lm.d_model >> 2u);
  let row_s_base = row * n_blocks;

  var acc_h: f32 = 0.0;
  var acc_r: f32 = 0.0;
  if (valid) {
    for (var b = lane; b < n_blocks; b += 32u) {
      let s_idx = row_s_base + b;
      let sc_pair = unpack2x16float(b_lm_sc[s_idx >> 1u]);
      let sc = select(sc_pair.x, sc_pair.y, (s_idx & 1u) != 0u);
      let qb = row_q_base + (b << 3u);
      let xb = b << 5u;
      var bh: f32 = 0.0;
      var br: f32 = 0.0;
      for (var w = 0u; w < 8u; w++) {
        let qv = unpack4x8snorm(b_lm_qs[qb + w]);
        let xi = xb + (w << 2u);
        let hv = vec4<f32>(b_lm_hfin[xi], b_lm_hfin[xi + 1u], b_lm_hfin[xi + 2u], b_lm_hfin[xi + 3u]);
        let rv = vec4<f32>(b_lm_runit[xi], b_lm_runit[xi + 1u], b_lm_runit[xi + 2u], b_lm_runit[xi + 3u]);
        bh += dot(qv, hv);
        br += dot(qv, rv);
      }
      acc_h += bh * sc;
      acc_r += br * sc;
    }
  }
  sh_lm_h[lid.x] = acc_h;
  sh_lm_r[lid.x] = acc_r;
  workgroupBarrier();
  if (lane < 16u) { sh_lm_h[lid.x] += sh_lm_h[lid.x + 16u]; sh_lm_r[lid.x] += sh_lm_r[lid.x + 16u]; }
  workgroupBarrier();
  if (lane < 8u)  { sh_lm_h[lid.x] += sh_lm_h[lid.x + 8u];  sh_lm_r[lid.x] += sh_lm_r[lid.x + 8u]; }
  workgroupBarrier();
  if (lane < 4u)  { sh_lm_h[lid.x] += sh_lm_h[lid.x + 4u];  sh_lm_r[lid.x] += sh_lm_r[lid.x + 4u]; }
  workgroupBarrier();
  if (lane < 2u)  { sh_lm_h[lid.x] += sh_lm_h[lid.x + 2u];  sh_lm_r[lid.x] += sh_lm_r[lid.x + 2u]; }
  workgroupBarrier();
  if (lane == 0u && valid) {
    let dh = sh_lm_h[lid.x] + sh_lm_h[lid.x + 1u];
    let dr = sh_lm_r[lid.x] + sh_lm_r[lid.x + 1u];
    b_lm_logits[row] = dh + b_lm_bias[row] + b_lm_gcopy[0] * b_lm_invn[row] * dr;
  }
}
`,

argmax_stage1: /* wgsl */ `
@group(0) @binding(0) var<storage, read> b_am_logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> b_am_vals: array<f32>;
@group(0) @binding(2) var<storage, read_write> b_am_idxs: array<u32>;

var<workgroup> sh_am_v: array<f32, 256>;
var<workgroup> sh_am_i: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let idx = wgid.x * 256u + lid.x;
  sh_am_v[lid.x] = b_am_logits[idx];
  sh_am_i[lid.x] = idx;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid.x < s) {
      if (sh_am_v[lid.x + s] > sh_am_v[lid.x]) {
        sh_am_v[lid.x] = sh_am_v[lid.x + s];
        sh_am_i[lid.x] = sh_am_i[lid.x + s];
      }
    }
    workgroupBarrier();
  }
  if (lid.x == 0u) {
    b_am_vals[wgid.x] = sh_am_v[0];
    b_am_idxs[wgid.x] = sh_am_i[0];
  }
}
`,
};

export class PulserV61WebGPUEngine {
  constructor() {
    this.device = null;
    this.adapterInfo = '';
    this.manifest = null;
    this.weights = new Map(); // tensorName -> GPUBuffer
    this.pipelines = {};
    this.scratch = {};
    this.state = {};
    this.stepOps = []; // Pre-built BindGroups for zero-GC streaming steps!
    this.tokensProcessed = 0;
  }

  async initGPU() {
    if (!navigator.gpu) {
      throw new Error('当前浏览器不支持 WebGPU（请使用 Chrome 113+ / Edge 113+ / Safari 26+）。');
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      throw new Error('未检测到可用的 WebGPU 显卡适配器。');
    }
    const info = adapter.info || {};
    this.adapterInfo = [info.vendor, info.architecture, info.description].filter(Boolean).join(' · ') || 'WebGPU GPU';

    const maxBuf = Math.min(adapter.limits.maxBufferSize || 268435456, 1024 * 1024 * 1024);
    const maxBind = Math.min(adapter.limits.maxStorageBufferBindingSize || 134217728, 256 * 1024 * 1024);
    this.device = await adapter.requestDevice({
      requiredLimits: {
        maxBufferSize: maxBuf,
        maxStorageBufferBindingSize: maxBind,
      },
    });
    this._buildPipelines();
    return this.adapterInfo;
  }

  _buildPipelines() {
    for (const [name, code] of Object.entries(WGSL_MODULES)) {
      const mod = this.device.createShaderModule({ label: name, code });
      this.pipelines[name] = this.device.createComputePipeline({
        label: name,
        layout: 'auto',
        compute: { module: mod, entryPoint: 'main' },
      });
    }
  }

  _buf(size, usage, label = '') {
    return this.device.createBuffer({
      label,
      size: Math.max(4, Math.ceil(size / 4) * 4),
      usage,
    });
  }

  _uniformU32(vals) {
    const arr = new Uint32Array(vals);
    const b = this._buf(arr.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    this.device.queue.writeBuffer(b, 0, arr);
    return b;
  }

  /**
   * Load sharded WebGPU weights via either:
   *  - remote baseUrl (with Cache API persistence!)
   *  - or local FileMap (Map<filename, File>) from directory picker!
   */
  async loadWeights({ baseUrl = null, localFiles = null, onProgress = () => {} }) {
    const readText = async (name) => {
      if (localFiles) {
        const f = localFiles.get(name);
        if (!f) throw new Error(`本地目录缺少文件: ${name}`);
        return await f.text();
      }
      const r = await fetch(`${baseUrl.replace(/\/$/, '')}/${name}`);
      if (!r.ok) throw new Error(`拉取 ${name} 失败 (HTTP ${r.status})`);
      return await r.text();
    };

    const readShardBytes = async (shard, onChunk) => {
      if (localFiles) {
        const f = localFiles.get(shard.file);
        if (!f) throw new Error(`本地目录缺少分片: ${shard.file}`);
        const ab = await f.arrayBuffer();
        onChunk(ab.byteLength);
        return new Uint8Array(ab);
      }
      const url = `${baseUrl.replace(/\/$/, '')}/${shard.file}`;
      const cacheName = 'pulser-v61-webgpu-v3';
      let cache = null;
      if ('caches' in window) {
        try { cache = await caches.open(cacheName); } catch (_) {}
      }
      if (cache) {
        const hit = await cache.match(url);
        if (hit) {
          const ab = await hit.arrayBuffer();
          if (ab.byteLength === shard.bytes) {
            onChunk(ab.byteLength);
            return new Uint8Array(ab);
          }
        }
      }
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`拉取 ${shard.file} 失败 (HTTP ${resp.status})`);
      const reader = resp.body.getReader();
      const out = new Uint8Array(shard.bytes);
      let pos = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        out.set(value, pos);
        pos += value.byteLength;
        onChunk(value.byteLength);
      }
      if (cache) {
        try {
          await cache.put(url, new Response(out.buffer, { headers: { 'Content-Type': 'application/octet-stream' } }));
        } catch (_) {}
      }
      return out;
    };

    onProgress({ stage: 'manifest', loaded: 0, total: 1, text: '读取 manifest.json …' });
    this.manifest = JSON.parse(await readText('manifest.json'));
    const totalBytes = this.manifest.total_bytes;

    // Group tensors by shard so each 50 MB shard is uploaded to GPU and immediately GC-freed!
    const byShard = this.manifest.shards.map(() => []);
    for (const [name, meta] of Object.entries(this.manifest.tensors)) {
      byShard[meta.shard].push([name, meta]);
    }

    let loadedBytes = 0;
    for (let si = 0; si < this.manifest.shards.length; si++) {
      const shard = this.manifest.shards[si];
      onProgress({
        stage: 'weights',
        loaded: loadedBytes,
        total: totalBytes,
        text: `加载分片 ${si + 1}/${this.manifest.shards.length} (${shard.file}) …`,
      });
      const bytes = await readShardBytes(shard, (inc) => {
        loadedBytes += inc;
        onProgress({
          stage: 'weights',
          loaded: loadedBytes,
          total: totalBytes,
          text: `下载并装入显存 ${(loadedBytes / 1048576).toFixed(1)} / ${(totalBytes / 1048576).toFixed(1)} MiB (${shard.file})`,
        });
      });

      for (const [name, meta] of byShard[si]) {
        const slice = bytes.subarray(meta.offset, meta.offset + meta.bytes);
        const gpuBuf = this._buf(meta.bytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, name);
        this.device.queue.writeBuffer(gpuBuf, 0, slice);
        this.weights.set(name, gpuBuf);
      }
    }

    onProgress({ stage: 'init', loaded: totalBytes, total: totalBytes, text: '分配 188.74 MB 恒定 O(1) MoM v2 记忆状态 & 绑定计算图…' });
    this._allocRuntimeBuffers();
    this._buildStepGraph();
    await this.device.queue.onSubmittedWorkDone();
    onProgress({ stage: 'ready', loaded: totalBytes, total: totalBytes, text: '就绪！' });
    return this.manifest;
  }

  _allocRuntimeBuffers() {
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const cfg = this.manifest.cfg;
    const D = cfg.d_model; // 1280
    const F = cfg.d_ffn;   // 4096
    const V = cfg.vocab;   // 65536
    const L = cfg.n_layers; // 18
    const B = cfg.n_banks;  // 9

    // Scratch activation buffers (tiny ~2 MB total!)
    this.scratch = {
      emb_t: this._buf(D * 4, S, 'emb_t'),
      h: this._buf(D * 4, S, 'h'),
      topic_prev: this._buf(D * 4, S, 'topic_prev'),
      extra: this._buf(D * 4, S, 'extra'),
      h_conv: this._buf(D * 4, S, 'h_conv'),
      tmp1: this._buf(D * 4, S, 'tmp1'),
      tmp2: this._buf(D * 4, S, 'tmp2'),
      tmp3: this._buf(D * 4, S, 'tmp3'),
      k_pre: this._buf(2560 * 4, S, 'k_pre'),
      q_pre: this._buf(2560 * 4, S, 'q_pre'),
      k_vec: this._buf(2560 * 4, S, 'k_vec'),
      q_vec: this._buf(2560 * 4, S, 'q_vec'),
      v_pre: this._buf(D * 4, S, 'v_pre'),
      v_vec: this._buf(D * 4, S, 'v_vec'),
      mom_meta: this._buf(44 * 4, S, 'mom_meta'),
      mom_r: this._buf(D * 4, S, 'mom_r'),
      r_lex: this._buf(D * 4, S, 'r_lex'),
      r_unit: this._buf(D * 4, S, 'r_unit'),
      g_copy: this._buf(4, S, 'g_copy'),
      ffn_ab: this._buf(2 * F * 4, S, 'ffn_ab'),
      ffn_mid: this._buf(F * 4, S, 'ffn_mid'),
      logits: this._buf(V * 4, S, 'logits'),
      am_vals: this._buf(256 * 4, S, 'am_vals'),
      am_idxs: this._buf(256 * 4, S, 'am_idxs'),
      sr_log: this._buf(L * 40 * 4, S, 'sr_log'),
      slot_log: this._buf(B * 2 * 4, S, 'slot_log'),
      dummy: this._buf(16, S, 'dummy'),
      // Dynamic uniform for token ID
      u_emb: this._buf(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 'u_emb'),
      // Staging readback buffers
      rb_am_vals: this._buf(256 * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST),
      rb_am_idxs: this._buf(256 * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST),
      rb_logits: this._buf(V * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST),
      rb_sr: this._buf(L * 40 * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST),
      rb_slots: this._buf(B * 2 * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST),
    };

    // Constant O(1) Recurrent States (188.74 MB MoM v2 + tiny conv/ALIF/topic buffers)
    this.state = {
      t_num: this._buf(D * 4, S, 't_num'),
      t_den: this._buf(4, S, 't_den'),
      alif_convs: Array.from({ length: L }, (_, l) => this._buf(D * 3 * 4, S, `conv_alif_${l}`)),
      alifs: Array.from({ length: L }, (_, l) => this._buf(3 * D * 4, S, `alif_st_${l}`)),
      m_sh: Array.from({ length: B }, (_, b) => this._buf(20 * 128 * 64 * 4, S, `M_sh_${b}`)),
      m_rt: Array.from({ length: B }, (_, b) => this._buf(31 * 20 * 128 * 64 * 4, S, `M_rt_${b}`)),
      prev_hn: Array.from({ length: B }, (_, b) => this._buf(D * 4, S, `prev_hn_${b}`)),
      ck: Array.from({ length: B }, (_, b) => this._buf(2560 * 3 * 4, S, `ck_${b}`)),
      cq: Array.from({ length: B }, (_, b) => this._buf(2560 * 3 * 4, S, `cq_${b}`)),
      cv: Array.from({ length: B }, (_, b) => this._buf(D * 3 * 4, S, `cv_${b}`)),
    };
  }

  resetState() {
    const enc = this.device.createCommandEncoder();
    const zero = (buf) => enc.clearBuffer(buf);
    zero(this.state.t_num);
    zero(this.state.t_den);
    for (const b of this.state.alif_convs) zero(b);
    for (const b of this.state.alifs) zero(b);
    for (const b of this.state.m_sh) zero(b);
    for (const b of this.state.m_rt) zero(b);
    for (const b of this.state.prev_hn) zero(b);
    for (const b of this.state.ck) zero(b);
    for (const b of this.state.cq) zero(b);
    for (const b of this.state.cv) zero(b);
    this.device.queue.submit([enc.finish()]);
    this.tokensProcessed = 0;
  }

  _bg(pipeName, buffers) {
    return this.device.createBindGroup({
      layout: this.pipelines[pipeName].getBindGroupLayout(0),
      entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
  }

  _buildStepGraph() {
    const ops = [];
    const sc = this.scratch;
    const st = this.state;
    const W = (k) => {
      const b = this.weights.get(k);
      if (!b) throw new Error(`Missing weight tensor: ${k}`);
      return b;
    };
    const push = (pipe, bg, x, y = 1, z = 1) => ops.push({ type: 'dispatch', pipe: this.pipelines[pipe], bg, x, y, z });
    const copy = (src, dst, size) => ops.push({ type: 'copy', src, dst, size });

    const D = this.manifest.cfg.d_model; // 1280
    const F = this.manifest.cfg.d_ffn;   // 4096
    const V = this.manifest.cfg.vocab;   // 65536
    const L = this.manifest.cfg.n_layers;
    const memMap = new Map(this.manifest.mem_layers.map((li, bi) => [li, bi]));
    const topicSet = new Set(this.manifest.topic_layers);

    // Pre-create reusable uniform buffers
    const u_top = this._uniformU32([D, 0, 0, 0]);
    const u_ln_aff = this._uniformU32([D, 1, 0, 0]);
    const u_ln_no = this._uniformU32([D, 0, 0, 0]);
    const u_conv_1280 = this._uniformU32([D, 0, 0, 0]);
    const u_conv_2560 = this._uniformU32([2560, 0, 0, 0]);
    const u_sg = this._uniformU32([F, 0, 0, 0]);
    const u_lm = this._uniformU32([V, D, 0, 0]);
    const u_nkq_0 = this._uniformU32([0, 0, 0, 0]);
    const u_nkq_1 = this._uniformU32([1, 0, 0, 0]);

    const mvUniformCache = new Map();
    const uMV = (outD, inD, mode) => {
      const key = `${outD}_${inD}_${mode}`;
      if (!mvUniformCache.has(key)) mvUniformCache.set(key, this._uniformU32([outD, inD, mode, 0]));
      return mvUniformCache.get(key);
    };

    const addLN = (x, w, b, y, affine = true) => {
      push(
        'layernorm_1d',
        this._bg('layernorm_1d', [affine ? u_ln_aff : u_ln_no, x, w || sc.dummy, b || sc.dummy, y]),
        1
      );
    };

    const addMVQ4 = (x, wName, outD, inD, y, mode = 0, bias = null, extra = null) => {
      push(
        'matvec_q4',
        this._bg('matvec_q4', [
          uMV(outD, inD, mode),
          x,
          W(wName + '.qs'),
          W(wName + '.sc'),
          bias || sc.dummy,
          extra || sc.dummy,
          y,
        ]),
        Math.ceil(outD / 4)
      );
    };

    // 1. Embedding lookup
    push('emb_lookup_q8', this._bg('emb_lookup_q8', [sc.u_emb, W('emb.weight.qs'), W('emb.weight.sc'), sc.emb_t, sc.h]), Math.ceil(D / 256));

    // 2. Global Salience Topic Anchor
    push('topic_step', this._bg('topic_step', [u_top, sc.emb_t, W('topic_sal.weight'), W('topic_sal.bias'), st.t_num, st.t_den, sc.topic_prev]), 1);

    // 3. 18 Layers
    for (let l = 0; l < L; l++) {
      const hasTopic = topicSet.has(l);
      if (hasTopic) {
        addMVQ4(sc.topic_prev, `topic_inject.${l}.weight`, D, D, sc.extra, 0);
      }

      // ALIF ShortConv
      push(
        'shortconv4_silu',
        this._bg('shortconv4_silu', [
          u_conv_1280,
          sc.h,
          st.alif_convs[l],
          W(`alif_convs.${l}.conv.weight`),
          W(`alif_convs.${l}.conv.bias`),
          sc.h_conv,
        ]),
        Math.ceil(D / 256)
      );

      // ALIF ln_in -> w_in (+ bias [+ extra]) -> non-affine LN -> hard 0/1 ALIF 2-microstep -> ln_out -> out_proj (+= h)
      addLN(sc.h_conv, W(`alifs.${l}.ln_in.weight`), W(`alifs.${l}.ln_in.bias`), sc.tmp1, true);
      addMVQ4(sc.tmp1, `alifs.${l}.w_in.weight`, D, D, sc.tmp2, hasTopic ? 3 : 2, W(`alifs.${l}.w_in.bias`), hasTopic ? sc.extra : null);
      addLN(sc.tmp2, null, null, sc.tmp1, false);
      const u_al = this._uniformU32([l, 0, 0, 0]);
      push(
        'alif_col_step',
        this._bg('alif_col_step', [u_al, sc.tmp1, W(`alifs.${l}.bio`), W(`alifs.${l}.w_loc`), st.alifs[l], sc.tmp2, sc.sr_log]),
        40
      );
      addLN(sc.tmp2, W(`alifs.${l}.ln_out.weight`), W(`alifs.${l}.ln_out.bias`), sc.tmp1, true);
      addMVQ4(sc.tmp1, `alifs.${l}.out_proj.weight`, D, D, sc.h, 1);

      // Optional Sparse Key-Addressed MoM v2 Bank
      if (memMap.has(l)) {
        const bi = memMap.get(l);
        const isLex = bi === this.manifest.cfg.n_banks - 1;
        addLN(sc.h, W(`mems.${bi}.ln_h.weight`), W(`mems.${bi}.ln_h.bias`), sc.tmp1, true); // tmp1 = h_n

        // k from prev_h_n, q from h_n
        addMVQ4(st.prev_hn[bi], `mems.${bi}.w_k.weight`, 2560, D, sc.k_pre, 0);
        push(
          'shortconv4_silu',
          this._bg('shortconv4_silu', [u_conv_2560, sc.k_pre, st.ck[bi], W(`mems.${bi}.conv_k.conv.weight`), W(`mems.${bi}.conv_k.conv.bias`), sc.k_vec]),
          Math.ceil(2560 / 256)
        );
        addMVQ4(sc.tmp1, `mems.${bi}.w_q.weight`, 2560, D, sc.q_pre, 0);
        push(
          'shortconv4_silu',
          this._bg('shortconv4_silu', [u_conv_2560, sc.q_pre, st.cq[bi], W(`mems.${bi}.conv_q.conv.weight`), W(`mems.${bi}.conv_q.conv.bias`), sc.q_vec]),
          Math.ceil(2560 / 256)
        );

        if (isLex) {
          addMVQ4(sc.tmp1, `mems.${bi}.w_v_res.weight`, D, D, sc.v_vec, 0);
        } else {
          addMVQ4(sc.tmp1, `mems.${bi}.w_v.weight`, D, D, sc.v_pre, 0);
          push(
            'shortconv4_silu',
            this._bg('shortconv4_silu', [u_conv_1280, sc.v_pre, st.cv[bi], W(`mems.${bi}.conv_v.conv.weight`), W(`mems.${bi}.conv_v.conv.bias`), sc.v_vec]),
            Math.ceil(D / 256)
          );
        }

        // Normalize k & q per head (and add norm(emb_t) to v_vec if lexical bank)
        push(
          'norm_kq_and_lexv',
          this._bg('norm_kq_and_lexv', [isLex ? u_nkq_1 : u_nkq_0, sc.k_vec, sc.q_vec, sc.emb_t, sc.v_vec]),
          isLex ? 21 : 20
        );

        // Gates + Key-Addressed Router
        const u_mp = this._uniformU32([bi, isLex ? 1 : 0, this.manifest.cfg.n_routed, 0]);
        push(
          'mom_gates_and_router',
          this._bg('mom_gates_and_router', [
            u_mp,
            sc.tmp1,
            st.prev_hn[bi],
            W(`mems.${bi}.w_gates.weight`),
            W(`mems.${bi}.w_gates.bias`),
            W(`mems.${bi}.router.weight`),
            sc.mom_meta,
            sc.slot_log,
          ]),
          1
        );

        // Delta-Rule update + read (touches ONLY 2 of 32 slots!)
        push(
          'mom_delta_step',
          this._bg('mom_delta_step', [sc.k_vec, sc.q_vec, sc.v_vec, sc.mom_meta, st.m_sh[bi], st.m_rt[bi], sc.mom_r]),
          20
        );

        // Save h_n -> prev_hn[bi]
        copy(sc.tmp1, st.prev_hn[bi], D * 4);
        if (isLex) copy(sc.mom_r, sc.r_lex, D * 4);

        // ln_out -> out_proj (+= h)
        addLN(sc.mom_r, W(`mems.${bi}.ln_out.weight`), W(`mems.${bi}.ln_out.bias`), sc.tmp2, true);
        addMVQ4(sc.tmp2, `mems.${bi}.out_proj.weight`, D, D, sc.h, 1);
      }

      // SwiGLU Slow-Weight Knowledge Store P
      addLN(sc.h, W(`ffns.${l}.ln.weight`), W(`ffns.${l}.ln.bias`), sc.tmp1, true);
      addMVQ4(sc.tmp1, `ffns.${l}.w12.weight`, 2 * F, D, sc.ffn_ab, 0);
      push('swiglu_mul', this._bg('swiglu_mul', [u_sg, sc.ffn_ab, sc.ffn_mid]), Math.ceil(F / 256));
      addMVQ4(sc.ffn_mid, `ffns.${l}.w3.weight`, D, F, sc.h, 1);
    }

    // 4. Final LN + Anti-Ghost Copy Gate + Fused Q8_0 LM-Head
    // Pack tiny copy_gate_aux [b0(128), w2(128), b2(1), scale(1)] into 1 buffer so total bindings <= 6 (WebGPU 1.0 limit=8)!
    const cgAux = this._buf(258 * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, 'copy_gate_aux');
    {
      const initEnc = this.device.createCommandEncoder();
      initEnc.copyBufferToBuffer(W('copy_gate_net.0.bias'), 0, cgAux, 0, 128 * 4);
      initEnc.copyBufferToBuffer(W('copy_gate_net.2.weight'), 0, cgAux, 128 * 4, 128 * 4);
      initEnc.copyBufferToBuffer(W('copy_gate_net.2.bias'), 0, cgAux, 256 * 4, 4);
      initEnc.copyBufferToBuffer(W('copy_scale'), 0, cgAux, 257 * 4, 4);
      this.device.queue.submit([initEnc.finish()]);
    }
    addLN(sc.h, W('final_ln.weight'), W('final_ln.bias'), sc.tmp1, true); // tmp1 = h_fin
    push(
      'copy_gate_and_rnorm',
      this._bg('copy_gate_and_rnorm', [
        sc.tmp1,
        sc.r_lex,
        W('copy_gate_net.0.weight'),
        cgAux,
        sc.r_unit,
        sc.g_copy,
      ]),
      1
    );
    push(
      'lm_head_q8_fused',
      this._bg('lm_head_q8_fused', [
        u_lm,
        sc.tmp1,
        sc.r_unit,
        sc.g_copy,
        W('emb.weight.qs'),
        W('emb.weight.sc'),
        W('out_bias'),
        W('emb_inv_norm'),
        sc.logits,
      ]),
      Math.ceil(V / 4)
    );
    push('argmax_stage1', this._bg('argmax_stage1', [sc.logits, sc.am_vals, sc.am_idxs]), 256);

    this.stepOps = ops;
  }

  /** Run 1 exact O(1) recurrent step. Set needLogits=false for ultra-fast prompt prefill! */
  _submitStep(tokenId, { needLogits = false, needArgmax = false, needTelemetry = false } = {}) {
    const D = this.manifest.cfg.d_model;
    const V = this.manifest.cfg.vocab;
    this.device.queue.writeBuffer(this.scratch.u_emb, 0, new Uint32Array([tokenId, D, D >> 5, 0]));

    const enc = this.device.createCommandEncoder();
    // Skip LM-head & argmax when prefilling intermediate prompt tokens (massive speedup!)
    const limit = needLogits || needArgmax ? this.stepOps.length : this.stepOps.length - 4;
    let pass = null;
    for (let i = 0; i < limit; i++) {
      const op = this.stepOps[i];
      if (op.type === 'dispatch') {
        if (!pass) pass = enc.beginComputePass();
        pass.setPipeline(op.pipe);
        pass.setBindGroup(0, op.bg);
        pass.dispatchWorkgroups(op.x, op.y, op.z);
      } else {
        if (pass) { pass.end(); pass = null; }
        enc.copyBufferToBuffer(op.src, 0, op.dst, 0, op.size);
      }
    }
    if (pass) pass.end();

    if (needArgmax) {
      enc.copyBufferToBuffer(this.scratch.am_vals, 0, this.scratch.rb_am_vals, 0, 256 * 4);
      enc.copyBufferToBuffer(this.scratch.am_idxs, 0, this.scratch.rb_am_idxs, 0, 256 * 4);
    }
    if (needLogits) {
      enc.copyBufferToBuffer(this.scratch.logits, 0, this.scratch.rb_logits, 0, V * 4);
    }
    if (needTelemetry) {
      enc.copyBufferToBuffer(this.scratch.sr_log, 0, this.scratch.rb_sr, 0, 18 * 40 * 4);
      enc.copyBufferToBuffer(this.scratch.slot_log, 0, this.scratch.rb_slots, 0, 9 * 2 * 4);
    }
    this.device.queue.submit([enc.finish()]);
    this.tokensProcessed += 1;
  }

  /** Fast prefill: submits all intermediate tokens skipping LM head, evaluates logits ONLY on final token! */
  async prefill(tokenIds, { needFullLogits = false, temperature = 0.0, topP = 0.9, repeatPenalty = 1.0, recentIds = [], excludePenaltyIds = [] } = {}) {
    for (let i = 0; i < tokenIds.length; i++) {
      const isLast = i === tokenIds.length - 1;
      this._submitStep(tokenIds[i], {
        needLogits: isLast && needFullLogits,
        needArgmax: isLast && !needFullLogits,
        needTelemetry: isLast,
      });
      // Yield every 8 tokens so browser UI stays buttery-smooth
      if (!isLast && (i & 7) === 7) {
        await this.device.queue.onSubmittedWorkDone();
      }
    }
    return await this._readOutputs({ needFullLogits, needTelemetry: true, temperature, topP, repeatPenalty, recentIds, excludePenaltyIds });
  }

  async stepDecode(tokenId, { temperature = 0.0, topP = 0.9, repeatPenalty = 1.0, recentIds = [], excludePenaltyIds = [] } = {}) {
    const needFullLogits = temperature > 0.0 || repeatPenalty > 1.0;
    this._submitStep(tokenId, { needLogits: needFullLogits, needArgmax: !needFullLogits, needTelemetry: true });
    return await this._readOutputs({ needFullLogits, needTelemetry: true, temperature, topP, repeatPenalty, recentIds, excludePenaltyIds });
  }

  async _readOutputs({ needFullLogits = false, needTelemetry = false, temperature = 0.0, topP = 0.9, repeatPenalty = 1.0, recentIds = [], excludePenaltyIds = [] } = {}) {
    let nextToken = 0;
    let logitsCopy = null;

    if (needFullLogits) {
      await this.scratch.rb_logits.mapAsync(GPUMapMode.READ);
      const logits = new Float32Array(this.scratch.rb_logits.getMappedRange().slice(0));
      this.scratch.rb_logits.unmap();
      logitsCopy = logits;

      if (repeatPenalty > 1.0 && recentIds.length > 0) {
        const seen = new Set(recentIds);
        for (const ex of excludePenaltyIds) seen.delete(ex);
        for (const id of seen) {
          if (logits[id] > 0) logits[id] /= repeatPenalty;
          else logits[id] *= repeatPenalty;
        }
      }
      if (temperature <= 0.0) {
        let bestV = -Infinity;
        let bestI = 0;
        for (let i = 0; i < logits.length; i++) {
          if (logits[i] > bestV) { bestV = logits[i]; bestI = i; }
        }
        nextToken = bestI;
      } else {
        // Top-p nucleus sampling over top-64 candidates for speed
        const K = 64;
        const topV = new Float32Array(K).fill(-Infinity);
        const topI = new Int32Array(K);
        for (let i = 0; i < logits.length; i++) {
          const v = logits[i];
          if (v > topV[K - 1]) {
            let j = K - 1;
            while (j > 0 && v > topV[j - 1]) {
              topV[j] = topV[j - 1];
              topI[j] = topI[j - 1];
              j--;
            }
            topV[j] = v;
            topI[j] = i;
          }
        }
        const invT = 1.0 / temperature;
        const maxV = topV[0];
        const probs = new Float32Array(K);
        let sumP = 0;
        for (let i = 0; i < K; i++) {
          probs[i] = Math.exp((topV[i] - maxV) * invT);
          sumP += probs[i];
        }
        let cum = 0;
        let cut = K;
        for (let i = 0; i < K; i++) {
          probs[i] /= sumP;
          cum += probs[i];
          if (cum >= topP) { cut = i + 1; break; }
        }
        let renorm = 0;
        for (let i = 0; i < cut; i++) renorm += probs[i];
        let r = Math.random() * renorm;
        nextToken = topI[0];
        for (let i = 0; i < cut; i++) {
          r -= probs[i];
          if (r <= 0) { nextToken = topI[i]; break; }
        }
      }
    } else {
      await Promise.all([
        this.scratch.rb_am_vals.mapAsync(GPUMapMode.READ),
        this.scratch.rb_am_idxs.mapAsync(GPUMapMode.READ),
      ]);
      const vals = new Float32Array(this.scratch.rb_am_vals.getMappedRange());
      const idxs = new Uint32Array(this.scratch.rb_am_idxs.getMappedRange());
      let bestV = -Infinity;
      let bestI = 0;
      for (let i = 0; i < 256; i++) {
        if (vals[i] > bestV) { bestV = vals[i]; bestI = idxs[i]; }
      }
      this.scratch.rb_am_vals.unmap();
      this.scratch.rb_am_idxs.unmap();
      nextToken = bestI;
    }

    let telemetry = null;
    if (needTelemetry) {
      await Promise.all([
        this.scratch.rb_sr.mapAsync(GPUMapMode.READ),
        this.scratch.rb_slots.mapAsync(GPUMapMode.READ),
      ]);
      const srArr = new Float32Array(this.scratch.rb_sr.getMappedRange());
      const slotArr = new Uint32Array(this.scratch.rb_slots.getMappedRange());
      let srSum = 0;
      const layerSr = new Array(18);
      for (let l = 0; l < 18; l++) {
        let ls = 0;
        for (let g = 0; g < 40; g++) ls += srArr[l * 40 + g];
        layerSr[l] = ls / 40;
        srSum += layerSr[l];
      }
      const bankSlots = [];
      for (let b = 0; b < 9; b++) {
        bankSlots.push({ write: slotArr[b * 2], read: slotArr[b * 2 + 1] });
      }
      this.scratch.rb_sr.unmap();
      this.scratch.rb_slots.unmap();
      telemetry = {
        meanSrPct: (srSum / 18) * 100,
        layerSr,
        bankSlots,
        tokensProcessed: this.tokensProcessed,
      };
    }

    return { nextToken, logits: logitsCopy, telemetry };
  }
}
