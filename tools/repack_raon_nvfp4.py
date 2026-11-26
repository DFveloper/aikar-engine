#!/usr/bin/env python3
"""Repack original NVFP4 into the integrated KRAFTON Raon runtime schema."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'gguf-py'))
import gguf
import numpy as np
import raon_nvfp4_bits as base

Q = gguf.GGMLQuantizationType
SOURCE = ROOT / 'source'
OUTPUT = ROOT / 'output/Raon-1-mini-NVFP4.gguf'
HP = {}


def fp32(a, dtype):
    if dtype == 'BF16':
        return (a.astype(np.uint32) << 16).view(np.float32)
    if dtype != 'F32':
        raise ValueError(dtype)
    return np.asarray(a, dtype=np.float32)


def make_plan():
    headers, original = base.collect(SOURCE)
    records = {r['name']: r for r in original}
    mapping = gguf.get_tensor_name_map(gguf.MODEL_ARCH.RAON1, HP['num_hidden_layers'])
    consumed, plan = set(), []

    def add(name, names, op='copy', **kwargs):
        refs = [records[n] for n in names]
        consumed.update(names)
        plan.append(dict(name=name, refs=refs, op=op, **kwargs))

    for layer in range(HP['num_hidden_layers']):
        for site, target in [('self_attn_raon_mhc', 'hc_attn'), ('mlp_raon_mhc', 'hc_ffn')]:
            prefix = f'model.layers.{layer}.{site}.'
            for kind, parts in [('fn', ['phi_pre', 'phi_post', 'res.phi_z']),
                                ('base', ['b_pre', 'b_post', 'res.b_z']),
                                ('scale', ['alpha_pre', 'alpha_post', 'res.alpha_z', 'res.eta'])]:
                add(f'blk.{layer}.{target}_{kind}.weight', [prefix + p for p in parts],
                    op='concat' if kind == 'fn' else 'concat_f32')
        if layer:
            for proj in ['gate', 'down', 'up']:
                prefix = f'model.layers.{layer}.moe.experts.'
                for suffix, target_suffix in [('weight', 'weight'), ('weight_scale_2', 'scale'), ('input_scale', 'input_scale')]:
                    names = [f'{prefix}{eid}.{proj}_proj.{suffix}' for eid in range(HP['num_experts'])]
                    add(f'blk.{layer}.ffn_{proj}_exps.{target_suffix}', names, op='stack')
    for n, r in records.items():
        if n in consumed:
            continue
        match = re.search(r'model.layers\.(\d+)\.', n)
        layer = int(match[1]) if match else None
        if n.endswith('.self_attn.kv_b_proj.weight'):
            add(f'blk.{layer}.attn_k_b.weight', [n], op='kv_k')
            add(f'blk.{layer}.attn_v_b.weight', [n], op='kv_v')
            continue
        if n.endswith('.moe.reasoning_effort_steering'):
            add(f'blk.{layer}.ffn_effort_steer.weight', [n])
            continue
        if n == 'lm_head.weight_scale':
            add('output.block_scale', [n], op='e8m0_f32')
            continue
        renamed = n.replace('.moe.', '.block_sparse_moe.')
        suffix = None
        for ending, replacement in [('.weight_scale_2', '.scale'), ('.input_scale', '.input_scale')]:
            if renamed.endswith(ending):
                renamed = renamed[:-len(ending)] + '.weight'
                suffix = replacement
                break
        if renamed.endswith('.self_attn.g_proj.weight'):
            role = 'ssm_g' if layer + 1 in HP['rda_config']['rda_layers'] else 'attn_gate'
            target = f'blk.{layer}.{role}.weight'
        else:
            renamed = renamed.replace('.dt_bias', '.dt_proj.bias')
            renamed = renamed.replace('e_score_correction_bias', 'e_score_correction.bias')
            target = mapping.get_name(renamed, try_suffixes=('.weight', '.bias'))
            if target is None:
                raise ValueError(f'No runtime mapping: {n} ({renamed})')
        if suffix:
            target = target.removesuffix('.weight') + suffix
        op = 'conv' if n.endswith(('.q_conv1d.weight', '.k_conv1d.weight', '.v_conv1d.weight')) else 'copy'
        add(target, [n], op=op)
    if consumed != set(records):
        raise ValueError('Incomplete source coverage')
    if len({p['name'] for p in plan}) != len(plan):
        raise ValueError('Duplicate output tensor names')
    return headers, plan


def get_raw(r):
    return base.source_array(SOURCE / r['file'], r['start'], r['source'])


def get(r):
    data = get_raw(r)
    if r['kind'] == 'nvfp4':
        scales = base.source_array(SOURCE / r['file'], r['start'], r['scale_source'])
        return base.pack_nvfp4(data.view(np.uint8), scales.view(np.uint8))
    return data


def render(p):
    refs, op = p['refs'], p['op']
    if op == 'stack':
        if refs[0]['kind'] == 'nvfp4':
            return np.stack([get(r) for r in refs])
        return np.concatenate([get(r).reshape(-1) for r in refs])
    if op == 'concat':
        return np.concatenate([get(r) for r in refs], axis=0)
    if op == 'concat_f32':
        return np.concatenate([fp32(get(r), r['source']['dtype']).reshape(-1) for r in refs])
    a = get(refs[0])
    if op == 'conv':
        return a.reshape(1, -1, 1, a.shape[-1])
    if op.startswith('kv_'):
        kv = a.reshape(HP['num_attention_heads'], HP['qk_nope_head_dim'] + HP['v_head_dim'], HP['kv_lora_rank'])
        if op == 'kv_k':
            return np.ascontiguousarray(kv[:, :HP['qk_nope_head_dim']].transpose(0, 2, 1))
        return np.ascontiguousarray(kv[:, HP['qk_nope_head_dim']:])
    if op == 'e8m0_f32':
        codes = a.view(np.uint8)
        if np.any(codes == 255):
            raise ValueError('Non-finite E8M0 output scale')
        return np.ldexp(np.ones(codes.shape, dtype=np.float32), codes.astype(np.int32) - 127)
    return a


def qtype(p):
    if p['op'] in ('concat_f32', 'e8m0_f32'):
        return Q.F32
    return p['refs'][0]['qtype']


def byte_shape(p):
    r, op = p['refs'][0], p['op']
    shape = r['byte_shape'] if r['kind'] == 'nvfp4' else r['shape']
    if op == 'stack':
        return [len(p['refs'])] + shape if r['kind'] == 'nvfp4' else [len(p['refs'])]
    if op == 'concat':
        return [sum(x['shape'][0] for x in p['refs'])] + shape[1:]
    if op == 'concat_f32':
        return [sum(int(np.prod(x['shape'])) for x in p['refs'])]
    if op == 'conv':
        return [1, int(np.prod(shape[:-1])), 1, shape[-1]]
    if op == 'kv_k':
        return [HP['num_attention_heads'], HP['kv_lora_rank'], HP['qk_nope_head_dim']]
    if op == 'kv_v':
        return [HP['num_attention_heads'], HP['v_head_dim'], HP['kv_lora_rank']]
    return shape


def metadata(w, headers):
    base.metadata(w, SOURCE, headers)
    w.add_name('Raon-1-mini NVFP4')
    w.add_description('Lossless NVFP4 repack for the integrated KRAFTON Raon runtime. Original FP4 and FP8 codes are unchanged.')
    w.add_string('repack.format', 'raon-runtime-nvfp4-lossless-v1')
    w.add_string('repack.nvfp4_semantics', 'effective_weight = decode_ggml_NVFP4(.weight) * .scale; per-expert global scales and input scales are retained; standard 36-byte blocks per 64 values')
    w.add_string('repack.u8_semantics', 'Original E8M0 output scale bytes are stored as exactly equivalent F32 powers of two in output.block_scale, group_size=32')
    w.add_string('repack.runtime', 'krafton-ai/llama.cpp raon-1-mini integrated with ggml-org/llama.cpp master')
    w.add_bool('repack.requires_custom_runtime', True)
    w.add_string('repack.tensor_naming', 'KRAFTON Raon native GGUF schema')
    w.add_string('repack.runtime_transforms', 'mHC concatenation and exact BF16-to-F32 promotion; MLA K/V split and transpose; E8M0 scale bytes to exact F32 powers of two; raw A_log evaluated by runtime')
    w.add_tokenizer_pre('raon')
    w.add_bool('tokenizer.ggml.normalizer.nfc', True)
    w.add_vocab_size(HP['vocab_size'])
    w.add_feed_forward_length(HP['intermediate_size'])
    w.add_layer_norm_rms_eps(HP['rms_norm_eps'])
    w.add_head_count_kv([0 if i + 1 in HP['rda_config']['rda_layers'] else 1 for i in range(HP['num_hidden_layers'])])
    w.add_ssm_conv_kernel(4)
    w.add_ssm_time_step_rank(128)
    w.add_kda_head_dim(128)
    w.add_kda_gate_lower_bound(-5.)
    w.add_q_lora_rank(HP['q_lora_rank'])
    w.add_kv_lora_rank(HP['kv_lora_rank'])
    w.add_rope_dimension_count(HP['qk_rope_head_dim'])
    w.add_key_length(HP['kv_lora_rank'] + HP['qk_rope_head_dim'])
    w.add_value_length(HP['kv_lora_rank'])
    w.add_key_length_mla(HP['qk_nope_head_dim'] + HP['qk_rope_head_dim'])
    w.add_value_length_mla(HP['v_head_dim'])
    w.add_latent_norm_rms_eps(1.e-6)
    w.add_expert_feed_forward_length(HP['moe_intermediate_size'])
    w.add_expert_shared_count(1)
    w.add_leading_dense_block_count(1)
    w.add_expert_weights_scale(1.)
    w.add_expert_weights_norm(True)
    w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
    w.add_activation_situ_beta(4.)
    w.add_activation_situ_linear_beta(25.)
    w.add_hyper_connection_count(4)
    w.add_hyper_connection_epsilon(1.e-5)
    w.add_hyper_connection_magnitude(2.)
    steering = HP['reasoning_effort_steering']
    w.add_reasoning_effort_names(list(steering['alpha']))
    w.add_reasoning_effort_alpha(list(steering['alpha'].values()))
    w.add_reasoning_effort_default(steering['default'])
    w.add_reasoning_effort_layers(steering['layers'])
    w.add_bool('raon1.ssm.a_log_raw', True)


def verify_nvfp4(p, data):
    refs = p['refs']
    parts = list(data) if p['op'] == 'stack' else [data]
    for r, part in zip(refs, parts):
        if r['kind'] != 'nvfp4':
            continue
        weight, scale = base.unpack_nvfp4(part)
        raw = get_raw(r).view(np.uint8)
        original_scale = base.source_array(SOURCE / r['file'], r['start'], r['scale_source']).view(np.uint8)
        if not np.array_equal(weight, raw) or not np.array_equal(scale, original_scale):
            raise ValueError('NVFP4 bit mismatch: ' + r['name'])


def run(verify_only=False):
    headers, plan = make_plan()
    if not verify_only:
        w = gguf.GGUFWriter(OUTPUT.with_suffix('.gguf.partial'), 'raon1')
        metadata(w, headers)
        for p in plan:
            shape, qt = byte_shape(p), qtype(p)
            dtype = np.dtype('f4') if qt == Q.F32 else p['refs'][0]['dtype']
            nbytes = int(np.prod(shape)) * dtype.itemsize
            w.add_tensor_info(p['name'], shape, dtype, nbytes, raw_dtype=qt)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_ti_data_to_file()
        manifest = []
        for i, p in enumerate(plan):
            data = render(p)
            verify_nvfp4(p, data)
            w.write_tensor_data(data)
            manifest.append({'name': p['name'], 'operation': p['op'], 'sources': [r['name'] for r in p['refs']],
                             'ggml_type': qtype(p).name, 'sha256': base.digest(data)})
            if i % 30 == 0:
                print(f'Written {i + 1}/{len(plan)}: {p["name"]}', flush=True)
        w.close()
        OUTPUT.with_suffix('.gguf.partial').replace(OUTPUT)
        OUTPUT.with_suffix('.manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    reader = gguf.GGUFReader(OUTPUT)
    tensors = {t.name: t for t in reader.tensors}
    assert len(tensors) == len(plan)
    for i, p in enumerate(plan):
        tensor = tensors[p['name']]
        expected = render(p)
        assert tensor.tensor_type == qtype(p), p['name']
        assert tensor.data.tobytes() == expected.tobytes(), p['name']
        verify_nvfp4(p, tensor.data)
        if i % 100 == 0:
            print(f'Verified {i + 1}/{len(plan)}', flush=True)
    sha = hashlib.file_digest(OUTPUT.open('rb'), 'sha256').hexdigest()
    OUTPUT.with_suffix('.gguf.sha256').write_text(f'{sha}  {OUTPUT.name}\n')
    result = {'status': 'PASS', 'source_revision': base.REVISION, 'requantized': False,
              'nvfp4_row_meta_bytes': 0,
              'gguf_tensor_count': len(plan), 'tensor_types': dict(Counter(t.tensor_type.name for t in reader.tensors)),
              'all_nvfp4_codes_and_block_scales_exact': True, 'all_tensors_compared_to_source_recipes': True,
              'bytes': OUTPUT.stat().st_size, 'sha256': sha}
    OUTPUT.with_suffix('.verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    SOURCE, OUTPUT = args.source.resolve(), args.output.resolve()
    HP = json.loads((SOURCE / 'config.json').read_text())
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    run(args.verify_only)
