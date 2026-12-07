//! Static streaming graphs for the SHA-256-pinned VoxLock exports.
//!
//! The graph batches enrollment projections and frequency-band attention, fixes
//! the recurrent state shapes, and combines complex masking and inverse STFT.
//! CPU int8 keeps the exported subband normalization and quantizes the second
//! mask projection. Diagnostic switches can independently select attention or
//! mask batching.

use super::{ProtoIter, WireSpan, encode_initializer_f32, first_bytes_field, push_varint};
use crate::Backend;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};

const INT8_HASH: &str = "f0d2b0aaf95affe8894ea008d0105be4f5f5354f7244835534c31b1a7dd4699a";
const FP32_HASH: &str = "3c31444926cdf3d548935344e2f5f1c71538ded6c2c7d1bd22e2c2141ea0bc2a";
const PREFIX: &str = "/beeswax/attention/";
const OPT_PREFIX: &str = "/beeswax/opt/";
const ATTENTION: &str = "/attenFuse/multihead_attn";
const OUTPUT: &str = "/attenFuse/Concat_output_0";

/// Frequency-band groupings for VoxLock's 32 bands summing to 257 STFT bins:
/// 15*3 + 10*6 + 5*16 + 1*64 + 1*8 = 257.
const BAND_GROUPS: [(usize, usize, usize); 5] = [
    (0, 15, 3),
    (15, 10, 6),
    (25, 5, 16),
    (30, 1, 64),
    (31, 1, 8),
];

#[derive(Clone, Copy)]
pub(super) struct Batching {
    pub attention: bool,
    pub masks: Option<Backend>,
}

struct Node<'a> {
    encoded: &'a [u8],
    name: &'a [u8],
    op: &'a [u8],
    domain: &'a [u8],
    inputs: Vec<&'a [u8]>,
    outputs: Vec<&'a [u8]>,
}

impl<'a> Node<'a> {
    fn parse(encoded: &'a [u8], payload: &'a [u8]) -> Option<Self> {
        Some(Self {
            encoded,
            name: first_bytes_field(payload, 0, payload.len(), 3)??,
            op: first_bytes_field(payload, 0, payload.len(), 4)?.unwrap_or(b""),
            domain: first_bytes_field(payload, 0, payload.len(), 7)?.unwrap_or(b""),
            inputs: bytes_fields(payload, 1)?,
            outputs: bytes_fields(payload, 2)?,
        })
    }
}

fn bytes_fields(payload: &[u8], number: u64) -> Option<Vec<&[u8]>> {
    let mut result = Vec::new();
    let mut iter = ProtoIter::new(payload, 0, payload.len());
    while let Some(field) = iter.next_field()? {
        if field.number == number
            && let WireSpan::Bytes(start, end) = field.span
        {
            result.push(&payload[start..end]);
        }
    }
    Some(result)
}

fn identify_pinned(model: &[u8]) -> Option<bool> {
    // Skip hashing unrelated/custom models, including the small parser tests.
    if !matches!(model.len(), 66_608_213 | 87_391_085) {
        return None;
    }
    let hash = format!("{:x}", Sha256::digest(model));
    match hash.as_str() {
        INT8_HASH => Some(true),
        FP32_HASH => Some(false),
        _ => None,
    }
}

/// Full specialization for the pinned VoxLock exports: collapses all unbatched
/// subgraphs, pre-batches enrollment K/V constant folding, and embeds the
/// enrollment tensors in one pass. Returns `None` for custom models or when
/// diagnostic flags disable batching.
pub(super) fn specialize_pinned(
    model: &[u8],
    backend: Backend,
    batching: Batching,
    mag_shape: &[i64],
    mag_values: &[f32],
    ctx_shape: &[i64],
    ctx_values: &[f32],
) -> Option<Vec<u8>> {
    if !batching.attention || batching.masks.is_none() {
        return None;
    }
    let int8 = identify_pinned(model)?;
    if mag_shape.len() != 3
        || mag_shape[0] != 1
        || mag_shape[1] != 257
        || ctx_shape.len() != 3
        || ctx_shape[0] != 1
        || ctx_shape[1] != 512
    {
        return None;
    }
    let mut top = ProtoIter::new(model, 0, model.len());
    while let Some(field) = top.next_field()? {
        if field.number != 7 {
            continue;
        }
        let WireSpan::Bytes(start, end) = field.span else {
            return None;
        };
        let graph = rewrite_full_graph(
            &model[start..end],
            int8,
            backend,
            mag_shape,
            mag_values,
            ctx_shape,
            ctx_values,
        )?;
        let mut out = Vec::with_capacity(model.len());
        out.extend_from_slice(&model[..field.start]);
        bytes(&mut out, 7, &graph);
        out.extend_from_slice(&model[field.end..]);
        return Some(out);
    }
    None
}

/// Apply the individually selected attention and mask rewrites.
pub(super) fn batch_chunk(model: &[u8], batching: Batching) -> Option<Vec<u8>> {
    if !batching.attention && batching.masks.is_none() {
        return None;
    }
    let int8 = identify_pinned(model)?;
    rewrite(model, int8, batching)
}

#[allow(clippy::too_many_arguments)]
fn rewrite_full_graph(
    graph: &[u8],
    int8: bool,
    backend: Backend,
    mag_shape: &[i64],
    mag_values: &[f32],
    ctx_shape: &[i64],
    ctx_values: &[f32],
) -> Option<Vec<u8>> {
    let mut nodes = Vec::new();
    let mut initializers = Vec::new();
    let mut init_payloads: HashMap<&[u8], &[u8]> = HashMap::new();
    let mut metadata = Vec::new();
    let mut needed = HashSet::<Vec<u8>>::new();
    let mut found_mag = false;
    let mut found_ctx = false;

    let mut iter = ProtoIter::new(graph, 0, graph.len());
    while let Some(field) = iter.next_field()? {
        let encoded = &graph[field.start..field.end];
        match (field.number, field.span) {
            (1, WireSpan::Bytes(start, end)) => {
                nodes.push(Node::parse(encoded, &graph[start..end])?);
            }
            (5, WireSpan::Bytes(start, end)) => {
                let payload = &graph[start..end];
                let name = first_bytes_field(graph, start, end, 8)??;
                init_payloads.insert(name, payload);
                initializers.push((name, encoded));
            }
            (11, WireSpan::Bytes(start, end)) => {
                if let Some(name) = first_bytes_field(graph, start, end, 1)? {
                    if name == b"enroll_mag" {
                        found_mag = true;
                        continue;
                    } else if name == b"context" {
                        found_ctx = true;
                        continue;
                    }
                }
                metadata.push(encoded);
            }
            (12, WireSpan::Bytes(start, end)) => {
                needed.insert(first_bytes_field(graph, start, end, 1)??.to_vec());
                metadata.push(encoded);
            }
            // ValueInfo for removed intermediates is unnecessary.
            (13, _) => {}
            _ => metadata.push(encoded),
        }
    }
    if !(found_mag && found_ctx) {
        return None;
    }

    let source = SourceGraph {
        nodes: nodes.iter().map(|n| (n.name, n)).collect(),
        initializers: init_payloads,
    };
    let mut b = GraphBuilder::new(OPT_PREFIX);
    // Preserve subband rounding before the dynamically quantized CPU LSTMs.
    let collapse_front = !int8 || backend == Backend::Cuda;
    let (real, imag, bands) = subbands(&mut b, &source, mag_shape, mag_values, collapse_front)?;
    let fused = speaker_attention(&mut b, &source, &bands, ctx_shape, ctx_values, int8)?;
    let separated = separator(&mut b, &source, fused, int8)?;
    let quantize_masks = int8
        && backend == Backend::Cpu
        && std::env::var("BEESWAX_QUANTIZE_MASKS").as_deref() != Ok("0");
    mask_frames(&mut b, &source, &separated, &real, &imag, quantize_masks)?;

    let prefix_end = if collapse_front {
        nodes.iter().position(|n| n.name == b"/stft/Conv")? + 1
    } else {
        nodes.iter().position(|n| n.name == b"/attenFuse/Concat")?
    };
    let parsed_new = parse_nodes(&b.nodes)?;
    let mut all_nodes: Vec<Node<'_>> = Vec::with_capacity(prefix_end + parsed_new.len());
    all_nodes.extend(nodes.into_iter().take(prefix_end));
    all_nodes.extend(parsed_new);

    initializers.extend(
        b.inits
            .iter()
            .map(|(name, encoded)| (name.as_bytes(), encoded.as_slice())),
    );
    Some(serialize_live_graph(
        &all_nodes,
        needed,
        initializers,
        metadata,
        graph.len(),
    ))
}

const FRAMES: i64 = super::BLOCK_FRAMES as i64;

struct SourceGraph<'a> {
    nodes: HashMap<&'a [u8], &'a Node<'a>>,
    initializers: HashMap<&'a [u8], &'a [u8]>,
}

impl SourceGraph<'_> {
    fn weight(&self, name: &str) -> Option<Vec<f32>> {
        parse_tensor_f32(self.initializers.get(name.as_bytes())?)
    }
}

fn speaker_attention(
    b: &mut GraphBuilder,
    source: &SourceGraph<'_>,
    sb: &str,
    ctx_shape: &[i64],
    ctx_values: &[f32],
    int8: bool,
) -> Option<String> {
    let fc = usize::try_from(ctx_shape[2]).ok()?;
    if ctx_values.len() != 512 * fc {
        return None;
    }
    let mut ctx_t = vec![0f32; fc * 512];
    for c in 0..512 {
        for t in 0..fc {
            ctx_t[t * 512 + c] = ctx_values[c * fc + t];
        }
    }
    let in_proj_w = source.weight("t.spk_ft.context.attenFuse.multihead_attn.in_proj_weight")?;
    let in_proj_b = source.weight("t.spk_ft.context.attenFuse.multihead_attn.in_proj_bias")?;
    if in_proj_w.len() != 384 * 128 || in_proj_b.len() != 384 {
        return None;
    }
    let mut w_q = vec![0f32; 128 * 128];
    for r in 0..128 {
        for c in 0..128 {
            w_q[c * 128 + r] = in_proj_w[r * 128 + c];
        }
    }
    let w_q_name = b.const_f32("att_wq", &[128, 128], &w_q);
    let b_q_name = b.const_f32("att_bq", &[128], &in_proj_b[0..128]);
    let q_scale_name = b.const_f32("att_qscale", &[], &[0.125]);

    let mut w_kv = vec![0f32; 128 * 256];
    for r in 0..256 {
        for c in 0..128 {
            w_kv[c * 256 + r] = in_proj_w[(128 + r) * 128 + c];
        }
    }
    let w_kv_name = b.const_f32("att_wkv", &[128, 256], &w_kv);
    let b_kv_name = b.const_f32("att_bkv", &[256], &in_proj_b[128..384]);

    let mut w_lin_all = Vec::with_capacity(32 * 512 * 128);
    let mut b_lin_all = Vec::with_capacity(32 * 128);
    for i in 0..32 {
        let node_name = format!("/attenFuse/Linear.{i}/MatMul");
        let lin_node = source.nodes.get(node_name.as_bytes())?;
        let w_name = std::str::from_utf8(lin_node.inputs.get(1)?).ok()?;
        let wl = source.weight(w_name)?;
        let bl = source.weight(&format!("t.spk_ft.context.attenFuse.Linear.{i}.bias"))?;
        if wl.len() != 512 * 128 || bl.len() != 128 {
            return None;
        }
        w_lin_all.extend_from_slice(&wl);
        b_lin_all.extend_from_slice(&bl);
    }
    let ctx_3d_name = b.const_f32("ctx_t", &[1, fc as i64, 512], &ctx_t);
    let w_lin_name = b.const_f32("att_wlin", &[32, 512, 128], &w_lin_all);
    let b_lin_name = b.const_f32("att_blin", &[32, 1, 128], &b_lin_all);

    let c_mm = b.node("MatMul", &[&ctx_3d_name, &w_lin_name], "kv_lin_mm", &[]);
    let c_all = b.node("Add", &[&b_lin_name, &c_mm], "kv_lin", &[]);
    let kv_mm = b.node("MatMul", &[&c_all, &w_kv_name], "kv_proj_mm", &[]);
    let kv_all = b.node("Add", &[&b_kv_name, &kv_mm], "kv_proj", &[]);
    let kv_5d = b.reshape(&kv_all, "kv_5d", &[32, fc as i64, 2, 2, 64]);
    let kv_parts = b.multi_node(
        "Split",
        &[&kv_5d],
        &["kv_k_raw", "kv_v_raw"],
        "kv_split",
        &[int("axis", 2)],
        "",
    );
    let k_4d = b.reshape(&kv_parts[0], "kv_k4d", &[32, fc as i64, 2, 64]);
    let k_tr = b.node(
        "Transpose",
        &[&k_4d],
        "kv_ktr",
        &[ints("perm", &[0, 2, 3, 1])],
    );
    let keys_name = b.reshape(&k_tr, "att_keys", &[64, 64, fc as i64]);
    let v_4d = b.reshape(&kv_parts[1], "kv_v4d", &[32, fc as i64, 2, 64]);
    let v_tr = b.node(
        "Transpose",
        &[&v_4d],
        "kv_vtr",
        &[ints("perm", &[0, 2, 1, 3])],
    );
    let vals_name = b.reshape(&v_tr, "att_vals", &[64, fc as i64, 64]);
    let sb_4d = b.reshape(sb, "sb_4d", &[1, 32, FRAMES, 128]);
    let q_mm = b.node("MatMul", &[&sb_4d, &w_q_name], "att_q_mm", &[]);
    let q = b.node("Add", &[&q_mm, &b_q_name], "att_q", &[]);
    let q = b.reshape(&q, "att_q_heads", &[32, FRAMES, 2, 64]);
    let q = b.node(
        "Transpose",
        &[&q],
        "att_q_tr",
        &[ints("perm", &[0, 2, 1, 3])],
    );
    let q = b.reshape(&q, "att_q_flat", &[64, FRAMES, 64]);
    let q = b.node("Mul", &[&q, &q_scale_name], "att_q_scaled", &[]);

    let scores = b.node("MatMul", &[&q, &keys_name], "att_scores", &[]);
    let probs = b.node("Softmax", &[&scores], "att_probs", &[int("axis", -1)]);
    let weighted = b.node("MatMul", &[&probs, &vals_name], "att_weighted", &[]);
    let heads = b.reshape(&weighted, "att_heads", &[32, 2, FRAMES, 64]);
    let heads_tr = b.node(
        "Transpose",
        &[&heads],
        "att_heads_tr",
        &[ints("perm", &[0, 2, 1, 3])],
    );
    let merged = b.reshape(&heads_tr, "att_merged", &[32 * FRAMES, 128]);

    let out_proj_2d = if int8 {
        b.node(
            "Gemm",
            &[
                &merged,
                "t.spk_ft.context.attenFuse.multihead_attn.out_proj.weight_mm_t1_a1.0",
                "t.spk_ft.context.attenFuse.multihead_attn.out_proj.bias_mm_b1.0",
            ],
            "att_out_gemm",
            &[],
        )
    } else {
        b.node(
            "Gemm",
            &[
                &merged,
                "t.spk_ft.context.attenFuse.multihead_attn.out_proj.weight",
                "t.spk_ft.context.attenFuse.multihead_attn.out_proj.bias",
            ],
            "att_out_gemm",
            &[int("transB", 1)],
        )
    };
    let fc_mm = source
        .nodes
        .get(b"/fusionLayer/fc/linear/MatMul".as_slice())?;
    let w_fuse_name = std::str::from_utf8(fc_mm.inputs.get(1)?).ok()?;
    let proj_4d = b.reshape(&out_proj_2d, "att_proj_4d", &[1, 32, FRAMES, 128]);
    let fused_mm = b.node("MatMul", &[&proj_4d, w_fuse_name], "att_fused_mm", &[]);
    let fused_4d = b.node(
        "Add",
        &["t.spk_ft.context.fusionLayer.fc.linear.bias", &fused_mm],
        "att_fused_add",
        &[],
    );
    let fused_3d = b.reshape(&fused_4d, "att_fused_3d", &[32, FRAMES, 128]);
    let mul_32_5 = b.node("Mul", &[sb, &fused_3d], "fusion_mul", &[]);
    let fused = b.node(
        "Transpose",
        &[&mul_32_5],
        "backbone_in",
        &[ints("perm", &[1, 0, 2])],
    ); // [5, 32, 128]
    Some(fused)
}

fn subbands(
    b: &mut GraphBuilder,
    source: &SourceGraph<'_>,
    mag_shape: &[i64],
    mag_values: &[f32],
    collapse_front: bool,
) -> Option<(String, String, String)> {
    let f32_eps = float_attr("epsilon", f32::EPSILON);
    let ax1 = b.const_i64("ax1", &[1]);
    let (sr_3d, si_3d, sb) = if collapse_front {
        // Precompute normalized enrollment magnitude [1, 257, Fe] and transpose [1, Fe, 257].
        let fe = usize::try_from(mag_shape[2]).ok()?;
        if mag_values.len() != 257 * fe {
            return None;
        }
        let mut em_div = vec![0f32; 257 * fe];
        let mut em_div_t = vec![0f32; fe * 257];
        for t in 0..fe {
            let mut sq = 0f64;
            for f in 0..257 {
                let v = mag_values[f * fe + t] as f64;
                sq += v * v;
            }
            let inv = 1.0 / sq.sqrt().max(1e-12);
            for f in 0..257 {
                let v = (mag_values[f * fe + t] as f64 * inv) as f32;
                em_div[f * fe + t] = v;
                em_div_t[t * 257 + f] = v;
            }
        }
        let em_div_name = b.const_f32("em_div", &[1, 257, fe as i64], &em_div);
        let em_div_t_name = b.const_f32("em_div_t", &[1, fe as i64, 257], &em_div_t);

        let stft_ri = b.multi_node(
            "Split",
            &["/stft/Conv_output_0"],
            &["stft_r", "stft_i"],
            "stft_split",
            &[int("axis", 1)],
            "",
        );
        let sr_3d = stft_ri[0].clone();
        let si_3d = stft_ri[1].clone();
        let sr_sq = b.node("Mul", &[&sr_3d, &sr_3d], "sr_sq", &[]);
        let si_sq = b.node("Mul", &[&si_3d, &si_3d], "si_sq", &[]);
        let mag_sq = b.node("Add", &[&sr_sq, &si_sq], "mag_sq", &[]);
        let mag = b.node("Sqrt", &[&mag_sq], "mag", &[]);
        let mag_l2 = b.node(
            "ReduceL2",
            &[&mag],
            "mag_l2",
            &[ints("axes", &[1]), int("keepdims", 1)],
        );
        let eps12 = b.const_f32("eps12", &[], &[1e-12]);
        let mag_clip = b.node("Max", &[&mag_l2, &eps12], "mag_clip", &[]);
        let mag_norm = b.node("Div", &[&mag, &mag_clip], "mag_norm", &[]);
        let mag_norm_t = b.node(
            "Transpose",
            &[&mag_norm],
            "mag_norm_t",
            &[ints("perm", &[0, 2, 1])],
        );
        let em_sim = b.node("MatMul", &[&mag_norm_t, &em_div_name], "em_sim", &[]);
        let em_sm = b.node("Softmax", &[&em_sim], "em_sm", &[int("axis", -1)]);
        let em_att = b.node("MatMul", &[&em_sm, &em_div_t_name], "em_att", &[]);
        let em_att_t = b.node(
            "Transpose",
            &[&em_att],
            "em_att_t",
            &[ints("perm", &[0, 2, 1])],
        );
        let em_l2 = b.node(
            "ReduceL2",
            &[&em_att_t],
            "em_l2",
            &[ints("axes", &[1]), int("keepdims", 1)],
        );
        let em_unit = b.node("Div", &[&em_att_t, &em_l2], "em_unit", &[]);
        let em_mul1 = b.node("Mul", &[&mag, &em_unit], "em_mul1", &[]);
        let em_sum = b.node(
            "ReduceSum",
            &[&em_mul1, &ax1],
            "em_sum",
            &[int("keepdims", 1)],
        );
        let em_feat = b.node("Mul", &[&em_sum, &em_unit], "em_feat", &[]);
        let sb_in = b.node(
            "Concat",
            &[&sr_3d, &si_3d, &em_feat],
            "sb_in3d",
            &[int("axis", 0)],
        );

        let mut sb_parts = Vec::with_capacity(BAND_GROUPS.len());
        let mut f_cursor = 0i64;
        for &(start, count, fg) in &BAND_GROUPS {
            let f_end = f_cursor + (count * fg) as i64;
            let cs = b.const_i64(&format!("sb_fs_{start}"), &[f_cursor]);
            let ce = b.const_i64(&format!("sb_fe_{start}"), &[f_end]);
            f_cursor = f_end;
            let sl = b.node(
                "Slice",
                &[&sb_in, &cs, &ce, &ax1],
                &format!("sb_slice_{start}"),
                &[],
            );
            let c_in = 3 * fg;
            if count == 1 {
                let r = b.reshape(&sl, &format!("sb_r_{start}"), &[c_in as i64, FRAMES]);
                let tr = b.node(
                    "Transpose",
                    &[&r],
                    &format!("sb_tr_{start}"),
                    &[ints("perm", &[1, 0])],
                );
                let ln_w = format!("t.sep_model.subband_norm.BN.{start}.0.weight");
                let ln_b = format!("t.sep_model.subband_norm.BN.{start}.0.bias");
                let ln = b.node(
                    "LayerNormalization",
                    &[&tr, &ln_w, &ln_b],
                    &format!("sb_ln_{start}"),
                    &[int("axis", -1), f32_eps.clone()],
                );
                let w_raw =
                    source.weight(&format!("t.sep_model.subband_norm.BN.{start}.1.weight"))?;
                let b_raw =
                    source.weight(&format!("t.sep_model.subband_norm.BN.{start}.1.bias"))?;
                let w_t = transpose_2d(&w_raw, 128, c_in)?;
                let wn = b.const_f32(&format!("sb_w_{start}"), &[c_in as i64, 128], &w_t);
                let bn = b.const_f32(&format!("sb_b_{start}"), &[128], &b_raw);
                let proj = b.node("Gemm", &[&ln, &wn, &bn], &format!("sb_gemm_{start}"), &[]);
                sb_parts.push(b.reshape(&proj, &format!("sb_out_{start}"), &[1, FRAMES, 128]));
            } else {
                let r = b.reshape(
                    &sl,
                    &format!("sb_r_{start}"),
                    &[3, count as i64, fg as i64, FRAMES],
                );
                let tr = b.node(
                    "Transpose",
                    &[&r],
                    &format!("sb_tr_{start}"),
                    &[ints("perm", &[1, 3, 0, 2])],
                );
                let flat = b.reshape(
                    &tr,
                    &format!("sb_flat_{start}"),
                    &[count as i64, FRAMES, c_in as i64],
                );
                let ones = b.const_f32(
                    &format!("sb_ones_{start}"),
                    &[c_in as i64],
                    &vec![1f32; c_in],
                );
                let zeros = b.const_f32(
                    &format!("sb_zeros_{start}"),
                    &[c_in as i64],
                    &vec![0f32; c_in],
                );
                let ln = b.node(
                    "LayerNormalization",
                    &[&flat, &ones, &zeros],
                    &format!("sb_ln_{start}"),
                    &[int("axis", -1), f32_eps.clone()],
                );
                let mut ws = Vec::with_capacity(count * c_in * 128);
                let mut bs = Vec::with_capacity(count * 128);
                for i in start..start + count {
                    let gi = source.weight(&format!("t.sep_model.subband_norm.BN.{i}.0.weight"))?;
                    let bti = source.weight(&format!("t.sep_model.subband_norm.BN.{i}.0.bias"))?;
                    let wi = source.weight(&format!("t.sep_model.subband_norm.BN.{i}.1.weight"))?;
                    let bi = source.weight(&format!("t.sep_model.subband_norm.BN.{i}.1.bias"))?;
                    let (w_eff, b_eff) = fold_ln_into_conv1x1(&gi, &bti, &wi, &bi, c_in, 128)?;
                    ws.extend_from_slice(&w_eff);
                    bs.extend_from_slice(&b_eff);
                }
                let wn = b.const_f32(
                    &format!("sb_w_{start}"),
                    &[count as i64, c_in as i64, 128],
                    &ws,
                );
                let bn = b.const_f32(&format!("sb_b_{start}"), &[count as i64, 1, 128], &bs);
                let mm = b.node("MatMul", &[&ln, &wn], &format!("sb_mm_{start}"), &[]);
                sb_parts.push(b.node("Add", &[&mm, &bn], &format!("sb_badd_{start}"), &[]));
            }
        }
        let sb_refs: Vec<&str> = sb_parts.iter().map(String::as_str).collect();
        let sb = b.node("Concat", &sb_refs, "sb_concat", &[int("axis", 0)]);
        (sr_3d, si_3d, sb)
    } else {
        // The exported subband path also consumes the enrollment magnitude.
        let mut em_enc = Vec::new();
        encode_initializer_f32(&mut em_enc, "enroll_mag", mag_shape, mag_values);
        b.inits.push(("enroll_mag".to_owned(), em_enc));
        let sb_tr = b.node(
            "Transpose",
            &["/subband_norm/Concat_32_output_0"],
            "sb_tr_orig",
            &[ints("perm", &[0, 1, 3, 2])],
        );
        let sb = b.reshape(&sb_tr, "sb_concat", &[32, FRAMES, 128]);
        (
            "/stft/Slice_output_0".to_owned(),
            "/stft/Slice_1_output_0".to_owned(),
            sb,
        )
    };
    Some((sr_3d, si_3d, sb))
}

fn separator(
    b: &mut GraphBuilder,
    source: &SourceGraph<'_>,
    mut x: String,
    int8: bool,
) -> Option<String> {
    let ln2_eps = float_attr("epsilon", 1e-5);
    let hs = b.multi_node(
        "Split",
        &["h"],
        &["h_0", "h_1", "h_2", "h_3", "h_4", "h_5"],
        "split_h",
        &[int("axis", 0)],
        "",
    );
    let cs = b.multi_node(
        "Split",
        &["c"],
        &["c_0", "c_1", "c_2", "c_3", "c_4", "c_5"],
        "split_c",
        &[int("axis", 0)],
        "",
    );
    let zero_bi = b.const_f32(
        "bilstm_zero",
        &[2, FRAMES, 256],
        &vec![0f32; 2 * super::BLOCK_FRAMES * 256],
    );
    let mut h_outs = Vec::with_capacity(6);
    let mut c_outs = Vec::with_capacity(6);

    for k in 0..6 {
        let suf = if k == 0 {
            String::new()
        } else {
            format!("_{k}")
        };

        // Intra-band unidirectional LSTM (0 transposes)
        let ln_w = format!("t.sep_model.separator.separation.{k}.band_rnn.norm.weight");
        let ln_b = format!("t.sep_model.separator.separation.{k}.band_rnn.norm.bias");
        let norm1 = b.node(
            "LayerNormalization",
            &[&x, &ln_w, &ln_b],
            &format!("b{k}_ln1"),
            &[int("axis", -1), ln2_eps.clone()],
        );
        let orig_rnn_name = if int8 {
            format!("/rnn{suf}/LSTM_quant")
        } else {
            format!("/rnn{suf}/LSTM")
        };
        let orig_rnn = source.nodes.get(orig_rnn_name.as_bytes())?;
        let mut rnn_inputs: Vec<String> = orig_rnn
            .inputs
            .iter()
            .map(|s| std::str::from_utf8(s).ok().map(str::to_owned))
            .collect::<Option<Vec<_>>>()?;
        if rnn_inputs.len() < 7 {
            return None;
        }
        rnn_inputs[0] = norm1;
        rnn_inputs[5] = hs[k].clone();
        rnn_inputs[6] = cs[k].clone();
        let rnn_in_refs: Vec<&str> = rnn_inputs.iter().map(String::as_str).collect();
        let rnn_op = std::str::from_utf8(orig_rnn.op).ok()?;
        let rnn_domain = std::str::from_utf8(orig_rnn.domain).ok()?;
        let rnn_outs = b.multi_node(
            rnn_op,
            &rnn_in_refs,
            &[
                &format!("b{k}_rnn_y"),
                &format!("b{k}_yh"),
                &format!("b{k}_yc"),
            ],
            &format!("b{k}_rnn"),
            &[int("hidden_size", 256)],
            rnn_domain,
        );
        h_outs.push(rnn_outs[1].clone());
        c_outs.push(rnn_outs[2].clone());

        let y1_3d = b.reshape(&rnn_outs[0], &format!("b{k}_y1_3d"), &[FRAMES, 32, 256]);
        let y1_tr = b.node(
            "Transpose",
            &[&y1_3d],
            &format!("b{k}_y1_tr"),
            &[ints("perm", &[1, 0, 2])],
        );
        let proj1_node = source.nodes.get(format!("/proj{suf}/MatMul").as_bytes())?;
        let proj1_w = std::str::from_utf8(proj1_node.inputs.get(1)?).ok()?;
        let proj1_b = format!("t.sep_model.separator.separation.{k}.band_rnn.proj.bias");
        let p1_mm = b.node("MatMul", &[&y1_tr, proj1_w], &format!("b{k}_proj1_mm"), &[]);
        let p1_ad = b.node("Add", &[&proj1_b, &p1_mm], &format!("b{k}_proj1"), &[]);
        let p1_3d = b.node(
            "Transpose",
            &[&p1_ad],
            &format!("b{k}_p1_3d"),
            &[ints("perm", &[1, 0, 2])],
        );
        x = b.node("Add", &[&x, &p1_3d], &format!("b{k}_res1"), &[]);

        // Inter-band bidirectional LSTM: preserve exact `[5, 128, 32]` InstanceNormalization
        // reduction order so dynamic-quantized LSTM inputs match the reference bit-for-bit.
        let mul_node = source
            .nodes
            .get(format!("/band_comm/norm{suf}/Mul").as_bytes())?;
        let add_node = source
            .nodes
            .get(format!("/band_comm/norm{suf}/Add").as_bytes())?;
        let gamma_name = std::str::from_utf8(mul_node.inputs.get(1)?).ok()?;
        let beta_name = std::str::from_utf8(add_node.inputs.get(1)?).ok()?;
        let x_c_n = b.node(
            "Transpose",
            &[&x],
            &format!("b{k}_xcn"),
            &[ints("perm", &[0, 2, 1])],
        ); // [5, 128, 32]
        let x_in_flat = b.reshape(&x_c_n, &format!("b{k}_in_flat"), &[FRAMES, 1, 128 * 32]);
        let in_scale = b.const_f32(&format!("b{k}_in_sc"), &[1], &[1.0]);
        let in_bias = b.const_f32(&format!("b{k}_in_bi"), &[1], &[0.0]);
        let in_norm = b.node(
            "InstanceNormalization",
            &[&x_in_flat, &in_scale, &in_bias],
            &format!("b{k}_instnorm"),
            std::slice::from_ref(&ln2_eps),
        );
        let in_3d = b.reshape(&in_norm, &format!("b{k}_in_3d"), &[FRAMES, 128, 32]);
        let in_mul = b.node("Mul", &[&in_3d, gamma_name], &format!("b{k}_in_mul"), &[]);
        let in_add = b.node("Add", &[&in_mul, beta_name], &format!("b{k}_in_add"), &[]);
        let bi_in = b.node(
            "Transpose",
            &[&in_add],
            &format!("b{k}_bi_in"),
            &[ints("perm", &[2, 0, 1])],
        ); // [32, 5, 128]

        let orig_bi_name = if int8 {
            format!("/band_comm/rnn{suf}/LSTM_quant")
        } else {
            format!("/band_comm/rnn{suf}/LSTM")
        };
        let orig_bi = source.nodes.get(orig_bi_name.as_bytes())?;
        let mut bi_inputs: Vec<String> = orig_bi
            .inputs
            .iter()
            .map(|s| std::str::from_utf8(s).ok().map(str::to_owned))
            .collect::<Option<Vec<_>>>()?;
        if bi_inputs.len() < 7 {
            return None;
        }
        bi_inputs[0] = bi_in;
        bi_inputs[5] = zero_bi.clone();
        bi_inputs[6] = zero_bi.clone();
        let bi_in_refs: Vec<&str> = bi_inputs.iter().map(String::as_str).collect();
        let bi_op = std::str::from_utf8(orig_bi.op).ok()?;
        let bi_domain = std::str::from_utf8(orig_bi.domain).ok()?;
        let bi_outs = b.multi_node(
            bi_op,
            &bi_in_refs,
            &[
                &format!("b{k}_bi_y"),
                &format!("b{k}_bi_yh"),
                &format!("b{k}_bi_yc"),
            ],
            &format!("b{k}_bilstm"),
            &[
                string_attr("direction", "bidirectional"),
                int("hidden_size", 256),
            ],
            bi_domain,
        );
        let y2_tr = b.node(
            "Transpose",
            &[&bi_outs[0]],
            &format!("b{k}_bi_tr"),
            &[ints("perm", &[2, 0, 1, 3])],
        );
        let y2_2d = b.reshape(&y2_tr, &format!("b{k}_y2_2d"), &[FRAMES * 32, 512]);
        let p2 = if int8 {
            let w2 =
                format!("t.sep_model.separator.separation.{k}.band_comm.proj.weight_mm_t1_a1.0");
            let b2 = format!("t.sep_model.separator.separation.{k}.band_comm.proj.bias_mm_b1.0");
            b.node("Gemm", &[&y2_2d, &w2, &b2], &format!("b{k}_proj2"), &[])
        } else {
            let w2 = format!("t.sep_model.separator.separation.{k}.band_comm.proj.weight");
            let b2 = format!("t.sep_model.separator.separation.{k}.band_comm.proj.bias");
            b.node(
                "Gemm",
                &[&y2_2d, &w2, &b2],
                &format!("b{k}_proj2"),
                &[int("transB", 1)],
            )
        };
        let p2_3d = b.reshape(&p2, &format!("b{k}_p2_3d"), &[FRAMES, 32, 128]);
        x = b.node("Add", &[&x, &p2_3d], &format!("b{k}_res2"), &[]);
    }

    let h_refs: Vec<&str> = h_outs.iter().map(String::as_str).collect();
    let c_refs: Vec<&str> = c_outs.iter().map(String::as_str).collect();
    b.output_node(
        "Concat",
        &h_refs,
        "h_out",
        "h_out_concat",
        &[int("axis", 0)],
    );
    b.output_node(
        "Concat",
        &c_refs,
        "c_out",
        "c_out_concat",
        &[int("axis", 0)],
    );
    Some(x)
}

fn mask_frames(
    b: &mut GraphBuilder,
    source: &SourceGraph<'_>,
    x: &str,
    sr_3d: &str,
    si_3d: &str,
    use_dqmm: bool,
) -> Option<()> {
    let f32_eps = float_attr("epsilon", f32::EPSILON);
    let m_in = b.node("Transpose", &[x], "mask_in", &[ints("perm", &[1, 0, 2])]); // [32, 5, 128]
    let m_ones = b.const_f32("m_ones", &[128], &vec![1f32; 128]);
    let m_zeros = b.const_f32("m_zeros", &[128], &vec![0f32; 128]);
    let mut m = b.node(
        "LayerNormalization",
        &[&m_in, &m_ones, &m_zeros],
        "m_ln0",
        &[int("axis", -1), f32_eps],
    );

    // Fold mask.{i}.0 LayerNorm (gamma, beta) into mask.{i}.1 linear weights & bias.
    let mut w1_all = Vec::with_capacity(32 * 128 * 512);
    let mut b1_all = Vec::with_capacity(32 * 512);
    let mut w3_all = Vec::with_capacity(32 * 512 * 512);
    let mut b3_all = Vec::with_capacity(32 * 512);
    for i in 0..32 {
        let gi = source.weight(&format!("t.sep_model.band_masker.mask.{i}.0.weight"))?;
        let bti = source.weight(&format!("t.sep_model.band_masker.mask.{i}.0.bias"))?;
        let w1 = source.weight(&format!("t.sep_model.band_masker.mask.{i}.1.weight"))?; // [512, 128, 1]
        let b1 = source.weight(&format!("t.sep_model.band_masker.mask.{i}.1.bias"))?;
        let (w1_eff, b1_eff) = fold_ln_into_conv1x1(&gi, &bti, &w1, &b1, 128, 512)?;
        w1_all.extend_from_slice(&w1_eff);
        b1_all.extend_from_slice(&b1_eff);

        let w3 = source.weight(&format!("t.sep_model.band_masker.mask.{i}.3.weight"))?; // [512, 512, 1]
        let b3 = source.weight(&format!("t.sep_model.band_masker.mask.{i}.3.bias"))?;
        w3_all.extend_from_slice(&transpose_2d(&w3, 512, 512)?);
        b3_all.extend_from_slice(&b3);
    }

    for (stage, k_dim, w_arr, b_arr) in [
        (1usize, 128usize, &w1_all, &b1_all),
        (3usize, 512usize, &w3_all, &b3_all),
    ] {
        // The second projection sees Tanh-bounded inputs across all bands.
        m = if use_dqmm && stage == 3 {
            b.dqmm_3d(&m, w_arr, b_arr, 32, k_dim, 512, &format!("m_dq{stage}"))?
        } else {
            let wn = b.const_f32(&format!("m_w{stage}"), &[32, k_dim as i64, 512], w_arr);
            let bn = b.const_f32(&format!("m_b{stage}"), &[32, 1, 512], b_arr);
            let mm = b.node("MatMul", &[&m, &wn], &format!("m_mm{stage}"), &[]);
            b.node("Add", &[&mm, &bn], &format!("m_add{stage}"), &[])
        };
        m = b.node("Tanh", &[&m], &format!("m_tanh{stage}"), &[]);
    }

    let ax0 = b.const_i64("axis_0", &[0]);
    let mut m5_parts = Vec::with_capacity(BAND_GROUPS.len());
    for &(start, count, fg) in &BAND_GROUPS {
        let cs = b.const_i64(&format!("m5_s_{start}"), &[start as i64]);
        let ce = b.const_i64(&format!("m5_e_{start}"), &[(start + count) as i64]);
        let part = b.node(
            "Slice",
            &[&m, &cs, &ce, &ax0],
            &format!("m5_sl_{start}"),
            &[],
        );
        let mut ws = Vec::with_capacity(count * 512 * fg * 4);
        let mut bs = Vec::with_capacity(count * fg * 4);
        for i in start..start + count {
            // Original weight is [4*fg, 512, 1] laid out as [2_glu, 2_ri, fg, 512].
            // Permute to [512, fg, 2_glu, 2_ri] -> [512, fg*4].
            let wi = source.weight(&format!("t.sep_model.band_masker.mask.{i}.5.weight"))?;
            let bi = source.weight(&format!("t.sep_model.band_masker.mask.{i}.5.bias"))?;
            if wi.len() != 4 * fg * 512 || bi.len() != 4 * fg {
                return None;
            }
            for k_in in 0..512 {
                for f in 0..fg {
                    for g in 0..2 {
                        for ri in 0..2 {
                            let row = (g * 2 + ri) * fg + f;
                            ws.push(wi[row * 512 + k_in]);
                        }
                    }
                }
            }
            for f in 0..fg {
                for g in 0..2 {
                    for ri in 0..2 {
                        let row = (g * 2 + ri) * fg + f;
                        bs.push(bi[row]);
                    }
                }
            }
        }
        let wn = b.const_f32(
            &format!("m5_w_{start}"),
            &[count as i64, 512, (fg * 4) as i64],
            &ws,
        );
        let bn = b.const_f32(
            &format!("m5_b_{start}"),
            &[count as i64, 1, (fg * 4) as i64],
            &bs,
        );
        let mm = b.node("MatMul", &[&part, &wn], &format!("m5_mm_{start}"), &[]);
        let ad = b.node("Add", &[&mm, &bn], &format!("m5_add_{start}"), &[]);
        let out_g = if count == 1 {
            b.reshape(&ad, &format!("m5_out_{start}"), &[FRAMES, fg as i64, 4])
        } else {
            let r = b.reshape(
                &ad,
                &format!("m5_r_{start}"),
                &[count as i64, FRAMES, fg as i64, 4],
            );
            let tr = b.node(
                "Transpose",
                &[&r],
                &format!("m5_tr_{start}"),
                &[ints("perm", &[1, 0, 2, 3])],
            );
            b.reshape(
                &tr,
                &format!("m5_out_{start}"),
                &[FRAMES, (count * fg) as i64, 4],
            )
        };
        m5_parts.push(out_g);
    }

    let m5_refs: Vec<&str> = m5_parts.iter().map(String::as_str).collect();
    let raw_mask = b.node("Concat", &m5_refs, "m5_concat", &[int("axis", 1)]); // [5, 257, 4]
    let glu_ab = b.multi_node(
        "Split",
        &[&raw_mask],
        &["glu_a", "glu_b"],
        "glu_split",
        &[int("axis", 2)],
        "",
    );
    let sig_b = b.node("Sigmoid", &[&glu_ab[1]], "glu_sig", &[]);
    let cmask = b.node("Mul", &[&glu_ab[0], &sig_b], "glu_mul", &[]); // [5, 257, 2]
    let m_ri = b.multi_node(
        "Split",
        &[&cmask],
        &["mr", "mi"],
        "ri_split",
        &[int("axis", 2)],
        "",
    );
    let mr = b.reshape(&m_ri[0], "mr_2d", &[FRAMES, 257]);
    let mi = b.reshape(&m_ri[1], "mi_2d", &[FRAMES, 257]);

    let sr_in = b.reshape(sr_3d, "sr_in", &[257, FRAMES]);
    let si_in = b.reshape(si_3d, "si_in", &[257, FRAMES]);
    let sr_2d = b.node("Transpose", &[&sr_in], "sr_tr", &[ints("perm", &[1, 0])]);
    let si_2d = b.node("Transpose", &[&si_in], "si_tr", &[ints("perm", &[1, 0])]);

    let rr = b.node("Mul", &[&sr_2d, &mr], "cm_rr", &[]);
    let ii = b.node("Mul", &[&si_2d, &mi], "cm_ii", &[]);
    let out_r = b.node("Sub", &[&rr, &ii], "cm_real", &[]);
    let ri = b.node("Mul", &[&sr_2d, &mi], "cm_ri", &[]);
    let ir = b.node("Mul", &[&si_2d, &mr], "cm_ir", &[]);
    let out_i = b.node("Add", &[&ri, &ir], "cm_imag", &[]);
    let out_ri = b.node("Concat", &[&out_r, &out_i], "istft_in", &[int("axis", 1)]); // [5, 514]

    let mut istft_w = source.weight("istft.br")?;
    istft_w.extend_from_slice(&source.weight("istft.bi")?);
    if istft_w.len() != 514 * 512 {
        return None;
    }
    let istft_w_name = b.const_f32("istft_w", &[514, 512], &istft_w);
    let frames_2d = b.node("MatMul", &[&out_ri, &istft_w_name], "istft_mm", &[]);
    let frames_sh = b.const_i64("frames_sh", &[1, FRAMES, 512]);
    b.output_node(
        "Reshape",
        &[&frames_2d, &frames_sh],
        "frames",
        "frames_out",
        &[],
    );
    Some(())
}

fn parse_tensor_f32(payload: &[u8]) -> Option<Vec<f32>> {
    let mut raw: Option<&[u8]> = None;
    let mut floats = Vec::new();
    let mut iter = ProtoIter::new(payload, 0, payload.len());
    while let Some(field) = iter.next_field()? {
        match (field.number, field.span) {
            (9, WireSpan::Bytes(s, e)) => raw = Some(&payload[s..e]),
            (4, WireSpan::Bytes(s, e)) => {
                let slice = &payload[s..e];
                if !slice.len().is_multiple_of(4) {
                    return None;
                }
                floats.extend(
                    slice
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes(*c)),
                );
            }
            (4, WireSpan::Other) if field.end - field.start >= 4 => {
                let s = field.end - 4;
                floats.push(f32::from_le_bytes(payload[s..field.end].try_into().ok()?));
            }
            _ => {}
        }
    }
    if let Some(slice) = raw {
        if !slice.len().is_multiple_of(4) {
            return None;
        }
        return Some(
            slice
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
        );
    }
    Some(floats)
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Option<Vec<f32>> {
    if src.len() != rows * cols {
        return None;
    }
    let mut out = vec![0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = src[r * cols + c];
        }
    }
    Some(out)
}

/// Fold `LayerNorm` affine `(gamma[c_in], beta[c_in])` into a 1x1 Conv weight
/// `[c_out, c_in, 1]` and bias `[c_out]`, returning transposed `[c_in, c_out]`
/// and folded `[c_out]`.
fn fold_ln_into_conv1x1(
    gamma: &[f32],
    beta: &[f32],
    w_out_in: &[f32],
    bias: &[f32],
    c_in: usize,
    c_out: usize,
) -> Option<(Vec<f32>, Vec<f32>)> {
    if gamma.len() != c_in
        || beta.len() != c_in
        || w_out_in.len() != c_out * c_in
        || bias.len() != c_out
    {
        return None;
    }
    let mut w_eff = vec![0f32; c_in * c_out];
    let mut b_eff = vec![0f32; c_out];
    for o in 0..c_out {
        let mut acc = bias[o] as f64;
        for i in 0..c_in {
            let w = w_out_in[o * c_in + i] as f64;
            w_eff[i * c_out + o] = (gamma[i] as f64 * w) as f32;
            acc += beta[i] as f64 * w;
        }
        b_eff[o] = acc as f32;
    }
    Some((w_eff, b_eff))
}

/// Symmetric per-output-column `int8` quantization along `K` (`[-127, 127]`, zero_point = 0).
fn quantize_sym_s8(w: &[f32], groups: usize, k: usize, n: usize) -> Option<(Vec<u8>, Vec<f32>)> {
    if w.len() != groups * k * n {
        return None;
    }
    let mut scales = vec![0f32; groups * n];
    let mut q = vec![0u8; groups * k * n];
    for ((weights, quantized), scales) in w
        .chunks_exact(k * n)
        .zip(q.chunks_exact_mut(k * n))
        .zip(scales.chunks_exact_mut(n))
    {
        for row in weights.chunks_exact(n) {
            for (peak, value) in scales.iter_mut().zip(row) {
                *peak = peak.max(value.abs());
            }
        }
        for scale in scales.iter_mut() {
            *scale = if *scale < 1e-12 { 1. } else { *scale / 127. };
        }
        let inverse: Vec<_> = scales.iter().map(|scale| 1. / scale).collect();
        for (row, dest) in weights.chunks_exact(n).zip(quantized.chunks_exact_mut(n)) {
            for ((value, inv), q) in row.iter().zip(&inverse).zip(dest) {
                *q = (value * inv).round().clamp(-127., 127.) as i8 as u8;
            }
        }
    }
    Some((q, scales))
}

struct GraphBuilder {
    prefix: &'static str,
    nodes: Vec<Vec<u8>>,
    inits: Vec<(String, Vec<u8>)>,
}

impl GraphBuilder {
    fn new(prefix: &'static str) -> Self {
        Self {
            prefix,
            nodes: Vec::new(),
            inits: Vec::new(),
        }
    }

    fn const_i64(&mut self, name: &str, values: &[i64]) -> String {
        let full = format!("{}{name}", self.prefix);
        let mut tensor = Vec::with_capacity(values.len() * 8 + full.len() + 24);
        varint(&mut tensor, 1, values.len() as u64);
        varint(&mut tensor, 2, 7); // INT64
        bytes(&mut tensor, 8, full.as_bytes());
        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        bytes(&mut tensor, 9, &raw);
        let mut encoded = Vec::with_capacity(tensor.len() + 8);
        bytes(&mut encoded, 5, &tensor);
        self.inits.push((full.clone(), encoded));
        full
    }

    fn const_f32(&mut self, name: &str, shape: &[i64], values: &[f32]) -> String {
        let full = format!("{}{name}", self.prefix);
        let mut encoded = Vec::with_capacity(std::mem::size_of_val(values) + full.len() + 40);
        encode_initializer_f32(&mut encoded, &full, shape, values);
        self.inits.push((full.clone(), encoded));
        full
    }

    fn const_s8(&mut self, name: &str, shape: &[i64], values: &[u8]) -> String {
        let full = format!("{}{name}", self.prefix);
        let mut tensor = Vec::with_capacity(values.len() + full.len() + 32);
        for &dim in shape {
            varint(&mut tensor, 1, dim as u64);
        }
        varint(&mut tensor, 2, 3); // INT8
        bytes(&mut tensor, 8, full.as_bytes());
        bytes(&mut tensor, 9, values);
        let mut encoded = Vec::with_capacity(tensor.len() + 8);
        bytes(&mut encoded, 5, &tensor);
        self.inits.push((full.clone(), encoded));
        full
    }

    fn node(&mut self, op: &str, inputs: &[&str], name: &str, attrs: &[Vec<u8>]) -> String {
        let out = format!("{}{name}", self.prefix);
        self.nodes
            .push(encode_node_full(op, inputs, &[&out], &out, attrs, ""));
        out
    }

    fn output_node(
        &mut self,
        op: &str,
        inputs: &[&str],
        output: &str,
        name: &str,
        attrs: &[Vec<u8>],
    ) {
        let full_name = format!("{}{name}", self.prefix);
        self.nodes.push(encode_node_full(
            op,
            inputs,
            &[output],
            &full_name,
            attrs,
            "",
        ));
    }

    fn multi_node(
        &mut self,
        op: &str,
        inputs: &[&str],
        output_suffixes: &[&str],
        name: &str,
        attrs: &[Vec<u8>],
        domain: &str,
    ) -> Vec<String> {
        let outputs: Vec<String> = output_suffixes
            .iter()
            .map(|s| format!("{}{s}", self.prefix))
            .collect();
        let out_refs: Vec<&str> = outputs.iter().map(String::as_str).collect();
        let full_name = format!("{}{name}", self.prefix);
        self.nodes.push(encode_node_full(
            op, inputs, &out_refs, &full_name, attrs, domain,
        ));
        outputs
    }

    fn reshape(&mut self, input: &str, name: &str, shape: &[i64]) -> String {
        let sh = self.const_i64(&format!("{name}_sh"), shape);
        self.node("Reshape", &[input, &sh], name, &[])
    }

    #[allow(clippy::too_many_arguments)]
    fn dqmm_3d(
        &mut self,
        input: &str,
        w: &[f32],
        bias: &[f32],
        groups: usize,
        k: usize,
        n: usize,
        name: &str,
    ) -> Option<String> {
        let (qw, sw) = quantize_sym_s8(w, groups, k, n)?;
        let qw_name = self.const_s8(
            &format!("{name}_qw"),
            &[groups as i64, k as i64, n as i64],
            &qw,
        );
        let sw_name = self.const_f32(&format!("{name}_sw"), &[groups as i64, 1, n as i64], &sw);
        let b_name = self.const_f32(&format!("{name}_bias"), &[groups as i64, 1, n as i64], bias);
        let mm = self
            .multi_node(
                "DynamicQuantizeMatMul",
                &[input, &qw_name, &sw_name],
                &[&format!("{name}_mm")],
                &format!("{name}_mm"),
                &[],
                "com.microsoft",
            )
            .into_iter()
            .next()
            .unwrap();
        Some(self.node("Add", &[&mm, &b_name], &format!("{name}_add"), &[]))
    }
}

fn rewrite(model: &[u8], int8: bool, batching: Batching) -> Option<Vec<u8>> {
    let mut top = ProtoIter::new(model, 0, model.len());
    while let Some(field) = top.next_field()? {
        if field.number != 7 {
            continue;
        }
        let WireSpan::Bytes(start, end) = field.span else {
            return None;
        };
        let graph = rewrite_graph(&model[start..end], int8, batching)?;
        let mut out = Vec::with_capacity(model.len());
        out.extend_from_slice(&model[..field.start]);
        bytes(&mut out, 7, &graph);
        out.extend_from_slice(&model[field.end..]);
        return Some(out);
    }
    None
}

fn rewrite_graph(graph: &[u8], int8: bool, batching: Batching) -> Option<Vec<u8>> {
    let mut nodes = Vec::new();
    let mut initializers = Vec::new();
    let mut metadata = Vec::new();
    let mut needed = HashSet::<Vec<u8>>::new();
    let mut iter = ProtoIter::new(graph, 0, graph.len());
    while let Some(field) = iter.next_field()? {
        let encoded = &graph[field.start..field.end];
        match (field.number, field.span) {
            (1, WireSpan::Bytes(start, end)) => {
                nodes.push(Node::parse(encoded, &graph[start..end])?);
            }
            (5, WireSpan::Bytes(start, end)) => {
                let name = first_bytes_field(graph, start, end, 8)??;
                initializers.push((name, encoded));
            }
            (12, WireSpan::Bytes(start, end)) => {
                needed.insert(first_bytes_field(graph, start, end, 1)??.to_vec());
                metadata.push(encoded);
            }
            (13, _) => {}
            _ => metadata.push(encoded),
        }
    }
    let attention = batching.attention.then(|| attention_nodes(int8));
    let masks = batching.masks.map(mask_nodes);
    if let Some(attention) = &attention {
        let position = nodes.iter().position(|n| n.name == b"/attenFuse/Concat")?;
        if nodes[position].outputs != [OUTPUT.as_bytes()] {
            return None;
        }
        nodes.splice(position..=position, parse_nodes(&attention.nodes)?);
    }
    if let Some(masks) = &masks {
        let position = nodes
            .iter()
            .position(|n| n.name == b"/mask.31/mask.31.4/Tanh")?;
        nodes.splice(position..=position, parse_nodes(&masks.nodes)?);
        nodes.retain(|n| !n.name.starts_with(b"/mask.") || !n.name.ends_with(b".4/Tanh"));
    }

    for added in [attention.as_ref(), masks.as_ref()].into_iter().flatten() {
        initializers.extend(
            added
                .inits
                .iter()
                .map(|(name, encoded)| (name.as_bytes(), encoded.as_slice())),
        );
    }
    Some(serialize_live_graph(
        &nodes,
        needed,
        initializers,
        metadata,
        graph.len(),
    ))
}

fn serialize_live_graph(
    nodes: &[Node<'_>],
    mut needed: HashSet<Vec<u8>>,
    initializers: Vec<(&[u8], &[u8])>,
    metadata: Vec<&[u8]>,
    capacity: usize,
) -> Vec<u8> {
    let mut kept = Vec::new();
    for node in nodes.iter().rev() {
        if node.outputs.iter().any(|o| needed.contains(*o)) {
            needed.extend(
                node.inputs
                    .iter()
                    .filter(|i| !i.is_empty())
                    .map(|i| i.to_vec()),
            );
            kept.push(node.encoded);
        }
    }
    let mut out = Vec::with_capacity(capacity);
    for encoded in kept.into_iter().rev() {
        out.extend_from_slice(encoded);
    }
    for (name, encoded) in initializers {
        if needed.contains(name) {
            out.extend_from_slice(encoded);
        }
    }
    for encoded in metadata {
        out.extend_from_slice(encoded);
    }
    out
}

fn parse_nodes(encoded: &[Vec<u8>]) -> Option<Vec<Node<'_>>> {
    encoded
        .iter()
        .map(|node| {
            let payload = first_bytes_field(node, 0, node.len(), 1)??;
            Node::parse(node, payload)
        })
        .collect()
}

fn attention_nodes(int8: bool) -> GraphBuilder {
    let mut graph = GraphBuilder::new(PREFIX);
    let frames = super::BLOCK_FRAMES as i64;
    let mut q = graph.node(
        "Transpose",
        &["/subband_norm/Concat_32_output_0"],
        "input",
        &[ints("perm", &[0, 1, 3, 2])],
    );
    q = graph.node(
        "MatMul",
        &[&q, &format!("{ATTENTION}/Transpose_2_output_0")],
        "query_mm",
        &[],
    );
    q = graph.node(
        "Add",
        &[&q, &format!("{ATTENTION}/Slice_3_output_0")],
        "query",
        &[],
    );
    q = graph.reshape(&q, "query_heads", &[32, frames, 2, 64]);
    q = graph.node(
        "Transpose",
        &[&q],
        "query_transpose",
        &[ints("perm", &[0, 2, 1, 3])],
    );
    q = graph.reshape(&q, "query_flat", &[64, frames, 64]);
    q = graph.node(
        "Mul",
        &[&q, &format!("{ATTENTION}/Constant_32_output_0")],
        "query_scaled",
        &[],
    );

    let names: Vec<String> = (0..32)
        .map(|i| {
            if i == 0 {
                ATTENTION.to_owned()
            } else {
                format!("{ATTENTION}_{i}")
            }
        })
        .collect();
    let keys: Vec<String> = names
        .iter()
        .map(|n| format!("{n}/Transpose_7_output_0"))
        .collect();
    let values: Vec<String> = names
        .iter()
        .map(|n| format!("{n}/Transpose_6_output_0"))
        .collect();
    let keys = graph.node(
        "Concat",
        &keys.iter().map(String::as_str).collect::<Vec<_>>(),
        "keys",
        &[int("axis", 0)],
    );
    let values = graph.node(
        "Concat",
        &values.iter().map(String::as_str).collect::<Vec<_>>(),
        "values",
        &[int("axis", 0)],
    );
    let mut a = graph.node("MatMul", &[&q, &keys], "scores", &[]);
    a = graph.node("Softmax", &[&a], "probabilities", &[int("axis", -1)]);
    a = graph.node("MatMul", &[&a, &values], "weighted", &[]);
    a = graph.reshape(&a, "heads", &[32, 2, frames, 64]);
    a = graph.node(
        "Transpose",
        &[&a],
        "heads_transpose",
        &[ints("perm", &[0, 2, 1, 3])],
    );
    a = graph.reshape(&a, "merged", &[32 * frames, 128]);
    let weight = "t.spk_ft.context.attenFuse.multihead_attn.out_proj.weight";
    let bias = "t.spk_ft.context.attenFuse.multihead_attn.out_proj.bias";
    a = if int8 {
        graph.node(
            "Gemm",
            &[
                &a,
                &format!("{weight}_mm_t1_a1.0"),
                &format!("{bias}_mm_b1.0"),
            ],
            "projected",
            &[],
        )
    } else {
        graph.node(
            "Gemm",
            &[&a, weight, bias],
            "projected",
            &[int("transB", 1)],
        )
    };
    a = graph.reshape(&a, "shaped", &[1, 32, frames, 128]);
    graph.nodes.push(encode_node(
        "Transpose",
        &[&a],
        OUTPUT,
        &[ints("perm", &[0, 1, 3, 2])],
    ));
    graph
}

fn mask_nodes(backend: Backend) -> GraphBuilder {
    let mut graph = GraphBuilder::new("/beeswax/mask/");
    let matmul = backend == Backend::Cuda;
    let inputs: Vec<_> = (0..32)
        .map(|i| format!("/mask.{i}/mask.{i}.0/Transpose_1_output_0"))
        .collect();
    let mut x = graph.node(
        "Concat",
        &inputs.iter().map(String::as_str).collect::<Vec<_>>(),
        "mask_input",
        &[int("axis", if matmul { 0 } else { 1 })],
    );
    for stage in [1, 3] {
        let weights: Vec<_> = (0..32)
            .map(|i| format!("t.sep_model.band_masker.mask.{i}.{stage}.weight"))
            .collect();
        let biases: Vec<_> = (0..32)
            .map(|i| format!("t.sep_model.band_masker.mask.{i}.{stage}.bias"))
            .collect();
        let w = graph.node(
            "Concat",
            &weights.iter().map(String::as_str).collect::<Vec<_>>(),
            &format!("mask_w{stage}"),
            &[int("axis", 0)],
        );
        let b = graph.node(
            "Concat",
            &biases.iter().map(String::as_str).collect::<Vec<_>>(),
            &format!("mask_b{stage}"),
            &[int("axis", 0)],
        );
        x = if matmul {
            let w = graph.reshape(
                &w,
                &format!("mask_w_shape{stage}"),
                &[32, 512, if stage == 1 { 128 } else { 512 }],
            );
            let b = graph.reshape(&b, &format!("mask_b_shape{stage}"), &[32, 512, 1]);
            let mm = graph.node("MatMul", &[&w, &x], &format!("mask_mm{stage}"), &[]);
            graph.node("Add", &[&mm, &b], &format!("mask_add{stage}"), &[])
        } else {
            graph.node(
                "Conv",
                &[&x, &w, &b],
                &format!("mask_conv{stage}"),
                &[int("group", 32), ints("kernel_shape", &[1])],
            )
        };
        x = graph.node("Tanh", &[&x], &format!("mask_tanh{stage}"), &[]);
    }
    let mut split = Vec::new();
    bytes(&mut split, 1, x.as_bytes());
    for i in 0..32 {
        bytes(
            &mut split,
            2,
            format!("/mask.{i}/mask.{i}.4/Tanh_output_0").as_bytes(),
        );
    }
    bytes(&mut split, 3, b"/beeswax/mask/split");
    bytes(&mut split, 4, b"Split");
    bytes(&mut split, 5, &int("axis", if matmul { 0 } else { 1 }));
    let mut encoded = Vec::new();
    bytes(&mut encoded, 1, &split);
    graph.nodes.push(encoded);
    graph
}

fn encode_node(op: &str, inputs: &[&str], output: &str, attrs: &[Vec<u8>]) -> Vec<u8> {
    encode_node_full(op, inputs, &[output], output, attrs, "")
}

fn encode_node_full(
    op: &str,
    inputs: &[&str],
    outputs: &[&str],
    name: &str,
    attrs: &[Vec<u8>],
    domain: &str,
) -> Vec<u8> {
    let mut node = Vec::new();
    for input in inputs {
        bytes(&mut node, 1, input.as_bytes());
    }
    for output in outputs {
        bytes(&mut node, 2, output.as_bytes());
    }
    bytes(&mut node, 3, name.as_bytes());
    bytes(&mut node, 4, op.as_bytes());
    for attr in attrs {
        bytes(&mut node, 5, attr);
    }
    if !domain.is_empty() {
        bytes(&mut node, 7, domain.as_bytes());
    }
    let mut encoded = Vec::new();
    bytes(&mut encoded, 1, &node); // GraphProto.node
    encoded
}

fn float_attr(name: &str, value: f32) -> Vec<u8> {
    let mut attr = Vec::new();
    bytes(&mut attr, 1, name.as_bytes());
    push_varint(&mut attr, (2 << 3) | 5); // AttributeProto.f (fixed32)
    attr.extend_from_slice(&value.to_le_bytes());
    varint(&mut attr, 20, 1); // FLOAT
    attr
}

fn int(name: &str, value: i64) -> Vec<u8> {
    let mut attr = Vec::new();
    bytes(&mut attr, 1, name.as_bytes());
    varint(&mut attr, 3, value as u64);
    varint(&mut attr, 20, 2); // INT
    attr
}

fn string_attr(name: &str, value: &str) -> Vec<u8> {
    let mut attr = Vec::new();
    bytes(&mut attr, 1, name.as_bytes());
    bytes(&mut attr, 4, value.as_bytes());
    varint(&mut attr, 20, 3); // STRING
    attr
}

fn ints(name: &str, values: &[i64]) -> Vec<u8> {
    let mut attr = Vec::new();
    bytes(&mut attr, 1, name.as_bytes());
    for &value in values {
        varint(&mut attr, 8, value as u64);
    }
    varint(&mut attr, 20, 7); // INTS
    attr
}

fn varint(out: &mut Vec<u8>, number: u64, value: u64) {
    push_varint(out, number << 3);
    push_varint(out, value);
}

fn bytes(out: &mut Vec<u8>, number: u64, value: &[u8]) {
    push_varint(out, (number << 3) | 2);
    push_varint(out, value.len() as u64);
    out.extend_from_slice(value);
}

#[cfg(test)]
mod tests {
    use super::*;

    const ATTENTION_ONLY: Batching = Batching {
        attention: true,
        masks: None,
    };

    #[test]
    fn unknown_and_truncated_models_are_untouched() {
        assert!(batch_chunk(b"not an ONNX model", ATTENTION_ONLY).is_none());
        assert!(rewrite(&[0x3a, 0xff], true, ATTENTION_ONLY).is_none());
    }

    #[test]
    fn replacement_keeps_graph_outputs_and_removes_dead_branches() {
        let mut graph = encode_node("Identity", &["dead"], "unused", &[]);
        let mut concat = Vec::new();
        bytes(&mut concat, 1, b"old_attention");
        bytes(&mut concat, 2, OUTPUT.as_bytes());
        bytes(&mut concat, 3, b"/attenFuse/Concat");
        bytes(&mut concat, 4, b"Concat");
        bytes(&mut graph, 1, &concat);
        let mut output = Vec::new();
        bytes(&mut output, 1, OUTPUT.as_bytes());
        bytes(&mut graph, 12, &output);
        let optimized = rewrite_graph(&graph, true, ATTENTION_ONLY).unwrap();
        let nodes = bytes_fields(&optimized, 1).unwrap();
        assert_eq!(
            nodes
                .iter()
                .filter(|n| first_bytes_field(n, 0, n.len(), 4).unwrap() == Some(b"Softmax"))
                .count(),
            1
        );
        assert!(
            nodes
                .iter()
                .all(|n| first_bytes_field(n, 0, n.len(), 3).unwrap() != Some(b"unused"))
        );
        assert_eq!(
            bytes_fields(&optimized, 12).unwrap(),
            vec![output.as_slice()]
        );
    }

    #[test]
    fn symmetric_quantization_and_affine_folding_are_accurate() {
        let w = [0.5f32, -1.0, 0.25, 0.75];
        let (q, s) = quantize_sym_s8(&w, 1, 2, 2).unwrap();
        for row in 0..2 {
            for col in 0..2 {
                let deq = (q[row * 2 + col] as i8) as f32 * s[col];
                assert!((deq - w[row * 2 + col]).abs() < 0.01);
            }
        }
        let (wf, bf) = fold_ln_into_conv1x1(
            &[2.0, 3.0],
            &[0.5, -1.0],
            &[1.0, 2.0, -1.0, 0.5],
            &[0.1, 0.2],
            2,
            2,
        )
        .unwrap();
        // x = [1.0, 2.0] -> ln_affine = [2.5, 5.0] -> out = [2.5*1 + 5*2 + 0.1, 2.5*(-1) + 5*0.5 + 0.2] = [12.6, 0.2]
        let y0 = 1.0 * wf[0] + 2.0 * wf[2] + bf[0];
        let y1 = 1.0 * wf[1] + 2.0 * wf[3] + bf[1];
        assert!((y0 - 12.6).abs() < 1e-5);
        assert!((y1 - 0.2).abs() < 1e-5);
    }
}
