//! Batch the pinned VoxLock export's independent attention and mask branches.
//!
//! All 32 bands share Q and output projection weights, with separate constant
//! K/V projections of the enrollment. Treating the band/head pair as a batch
//! replaces 32 small attention paths with one, without changing precision,
//! weights, softmax axes, recurrent state, or the 40 ms streaming cadence.
//! The first two mask projections also share their shapes across bands: CPU
//! uses grouped 1x1 convolutions and CUDA uses batched matrix multiplication.
//!
//! This deliberately recognizes exact model hashes, not just node names. A
//! different export can reuse names with different semantics; it must keep its
//! original graph until separately validated. No generated weights are saved.

use super::{ProtoIter, WireSpan, first_bytes_field, push_varint};
use crate::Backend;
use sha2::{Digest, Sha256};
use std::collections::HashSet;

const INT8_HASH: &str = "f0d2b0aaf95affe8894ea008d0105be4f5f5354f7244835534c31b1a7dd4699a";
const FP32_HASH: &str = "3c31444926cdf3d548935344e2f5f1c71538ded6c2c7d1bd22e2c2141ea0bc2a";
const PREFIX: &str = "/beeswax/attention/";
const ATTENTION: &str = "/attenFuse/multihead_attn";
const OUTPUT: &str = "/attenFuse/Concat_output_0";

#[derive(Clone, Copy)]
pub(super) struct Batching {
    pub attention: bool,
    pub masks: Option<Backend>,
}

struct Node<'a> {
    encoded: &'a [u8],
    name: &'a [u8],
    inputs: Vec<&'a [u8]>,
    outputs: Vec<&'a [u8]>,
}

impl<'a> Node<'a> {
    fn parse(encoded: &'a [u8], payload: &'a [u8]) -> Option<Self> {
        Some(Self {
            encoded,
            name: first_bytes_field(payload, 0, payload.len(), 3)??,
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

pub(super) fn batch_chunk(model: &[u8], batching: Batching) -> Option<Vec<u8>> {
    // Skip hashing unrelated/custom models, including the small parser tests.
    if (!batching.attention && batching.masks.is_none())
        || !matches!(model.len(), 66_608_213 | 87_391_085)
    {
        return None;
    }
    let hash = format!("{:x}", Sha256::digest(model));
    let int8 = match hash.as_str() {
        INT8_HASH => true,
        FP32_HASH => false,
        _ => return None,
    };
    rewrite(model, int8, batching)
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
            // ValueInfo for removed intermediates is unnecessary. Graph inputs,
            // outputs, documentation and all other metadata are preserved.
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
        nodes.splice(position..=position, parse_nodes(attention)?);
    }
    if let Some(masks) = &masks {
        // Both pinned exports place all normalization inputs before this node,
        // and all final mask convolutions after it. Split restores the exact
        // original tensor names, so subsequent mask construction is unchanged.
        let position = nodes
            .iter()
            .position(|n| n.name == b"/mask.31/mask.31.4/Tanh")?;
        nodes.splice(position..=position, parse_nodes(masks)?);
        nodes.retain(|n| !n.name.starts_with(b"/mask.") || !n.name.ends_with(b".4/Tanh"));
    }

    // The source export is topologically sorted. Walk backwards from graph
    // outputs to remove replaced branches and their shape plumbing, while
    // retaining all producers and weights used by the replacements.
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
    let mut out = Vec::with_capacity(graph.len());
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
    Some(out)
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

fn attention_nodes(int8: bool) -> Vec<Vec<u8>> {
    let mut graph = Graph::default();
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
    graph.nodes
}

fn mask_nodes(backend: Backend) -> Vec<Vec<u8>> {
    let mut graph = Graph {
        prefix: "/beeswax/mask/",
        nodes: Vec::new(),
    };
    let matmul = backend == Backend::Cuda;
    // Each band has its own weights. Concatenation is constant-folded by ORT;
    // the grouped/batched operation never mixes one band's channels with another.
    // CPU layout: [1, 32*C, 5]. CUDA layout: [32, C, 5].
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
    // Opset 17 supports equal splitting without a split input. num_outputs
    // was introduced in opset 18 and must not be emitted for these models.
    let mut encoded = Vec::new();
    bytes(&mut encoded, 1, &split);
    graph.nodes.push(encoded);
    graph.nodes
}

struct Graph {
    prefix: &'static str,
    nodes: Vec<Vec<u8>>,
}

impl Default for Graph {
    fn default() -> Self {
        Self {
            prefix: PREFIX,
            nodes: Vec::new(),
        }
    }
}

impl Graph {
    fn node(&mut self, op: &str, inputs: &[&str], name: &str, attrs: &[Vec<u8>]) -> String {
        let output = format!("{}{name}", self.prefix);
        self.nodes.push(encode_node(op, inputs, &output, attrs));
        output
    }

    fn reshape(&mut self, input: &str, name: &str, shape: &[i64]) -> String {
        let shape = self.constant(&format!("{name}_shape"), shape);
        self.node("Reshape", &[input, &shape], name, &[])
    }

    fn constant(&mut self, name: &str, shape: &[i64]) -> String {
        // Small shape constants are nodes so the reachability pass keeps them.
        let mut tensor = Vec::new();
        varint(&mut tensor, 1, shape.len() as u64);
        varint(&mut tensor, 2, 7); // INT64
        let raw: Vec<u8> = shape.iter().flat_map(|v| v.to_le_bytes()).collect();
        bytes(&mut tensor, 9, &raw);
        let mut attr = Vec::new();
        bytes(&mut attr, 1, b"value");
        bytes(&mut attr, 5, &tensor);
        varint(&mut attr, 20, 4); // TENSOR
        self.node("Constant", &[], name, &[attr])
    }
}

fn encode_node(op: &str, inputs: &[&str], output: &str, attrs: &[Vec<u8>]) -> Vec<u8> {
    let mut node = Vec::new();
    for input in inputs {
        bytes(&mut node, 1, input.as_bytes());
    }
    bytes(&mut node, 2, output.as_bytes());
    bytes(&mut node, 3, output.as_bytes());
    bytes(&mut node, 4, op.as_bytes());
    for attr in attrs {
        bytes(&mut node, 5, attr);
    }
    let mut encoded = Vec::new();
    bytes(&mut encoded, 1, &node); // GraphProto.node
    encoded
}

fn int(name: &str, value: i64) -> Vec<u8> {
    let mut attr = Vec::new();
    bytes(&mut attr, 1, name.as_bytes());
    varint(&mut attr, 3, value as u64);
    varint(&mut attr, 20, 2); // INT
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
}
