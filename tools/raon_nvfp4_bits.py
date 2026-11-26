#!/usr/bin/env python3
"""Bit-preserving ModelOpt NVFP4 helpers for standard llama.cpp GGUF."""
import hashlib
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'gguf-py'))
import gguf
import numpy as np

REVISION = 'f6962d7a7d498fbb32347514e5f254b1b577b7b8'
Q = gguf.GGMLQuantizationType
TYPES = {'BF16': (np.dtype('<u2'), Q.BF16),
         'F32': (np.dtype('<f4'), Q.F32),
         'F8_E4M3': (np.dtype('u1'), Q.F8_E4M3),
         'U8': (np.dtype('i1'), Q.I8)}


def load_header(path):
    with path.open('rb') as f:
        size, = struct.unpack('<Q', f.read(8))
        return json.loads(f.read(size)), size + 8


def source_array(path, start, info):
    dtype = TYPES[info['dtype']][0]
    return np.memmap(path, mode='r', dtype=dtype,
                     offset=start + info['data_offsets'][0],
                     shape=tuple(info['shape']) or (1,))


def pack_nvfp4(weight, scale):
    """Match llama.cpp ModelBase._nvfp4_pack, preserving every source bit."""
    rows, packed_cols = weight.shape
    groups = packed_cols // 8
    if packed_cols % 32 or scale.shape != (rows, groups):
        raise ValueError(f'Incompatible NVFP4 shapes: {weight.shape}, {scale.shape}')
    if np.any(scale & 0x80) or np.any(scale == 0x7f):
        raise ValueError('NVFP4 scales must be nonnegative finite E4M3')
    w = weight.reshape(rows, groups, 8)
    values = np.empty((rows, groups, 16), dtype=np.uint8)
    values[..., 0::2] = w & 15
    values[..., 1::2] = w >> 4
    qs = values[..., :8] | (values[..., 8:] << 4)
    result = np.empty((rows, groups // 4, 36), dtype=np.uint8)
    result[..., :4] = scale.reshape(rows, groups // 4, 4)
    result[..., 4:] = qs.reshape(rows, groups // 4, 32)
    return result.reshape(rows, groups // 4 * 36)


def unpack_nvfp4(raw):
    """Inverse permutation for exhaustive byte-for-byte verification."""
    rows = raw.shape[0]
    blocks = raw.reshape(rows, -1, 36)
    scales = blocks[..., :4].copy().reshape(rows, -1)
    qs = blocks[..., 4:].reshape(rows, -1, 8)
    values = np.concatenate((qs & 15, qs >> 4), axis=-1)
    weight = (values[..., 0::2] | (values[..., 1::2] << 4)).reshape(rows, -1)
    return weight, scales


def digest(array):
    return hashlib.sha256(array.tobytes(order='C')).hexdigest()


def collect(source):
    index = json.loads((source / 'model.safetensors.index.json').read_text())
    files = sorted(set(index['weight_map'].values()))
    headers, plan = {}, []
    for filename in files:
        path = source / filename
        h, start = load_header(path)
        headers[filename] = h
        consumed = set()
        for name, info in h.items():
            if name == '__metadata__' or name in consumed:
                continue
            prefix = name.removesuffix('.weight')
            scale_name = prefix + '.weight_scale'
            scale2_name = prefix + '.weight_scale_2'
            is_nvfp4 = (name.endswith('.weight') and info['dtype'] == 'U8'
                        and scale_name in h and scale2_name in h)
            record = {'name': name, 'file': filename, 'start': start,
                      'source': info, 'kind': 'nvfp4' if is_nvfp4 else 'raw'}
            shape = info['shape'] or [1]
            if is_nvfp4:
                rows, cols = shape
                if cols % 32:
                    raise ValueError(f'{name}: row length is not a multiple of 64')
                record['scale_name'] = scale_name
                record['scale_source'] = h[scale_name]
                record['shape'] = [rows, cols * 2]
                record['byte_shape'] = [rows, cols // 32 * 36]
                record['nbytes'] = rows * cols // 32 * 36
                record['qtype'] = Q.NVFP4
                record['dtype'] = np.dtype('u1')
                consumed.add(scale_name)
            else:
                record['shape'] = shape
                record['byte_shape'] = shape
                record['nbytes'] = info['data_offsets'][1] - info['data_offsets'][0]
                record['dtype'], record['qtype'] = TYPES[info['dtype']]
            plan.append(record)
    accounted = {r['name'] for r in plan}
    accounted.update(r['scale_name'] for r in plan if r['kind'] == 'nvfp4')
    if accounted != set(index['weight_map']):
        raise ValueError('Source tensor coverage mismatch')
    return headers, plan


def metadata(writer, source, headers):
    writer.add_name('Raon-1-mini NVFP4 lossless repack')
    writer.add_description('Lossless ModelOpt NVFP4 repack; requires custom raon1_mini runtime support. Original tensor names and separate global/input scales are retained.')
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_NVFP4)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
    writer.add_string('general.license', 'apache-2.0')
    writer.add_string('repack.source_repository', 'KRAFTON/Raon-1-mini-nvfp4')
    writer.add_string('repack.source_revision', REVISION)
    writer.add_string('repack.format', 'raon-modelopt-nvfp4-lossless-v1')
    writer.add_bool('repack.requantized', False)
    writer.add_bool('repack.requires_custom_runtime', True)
    writer.add_string('repack.tensor_naming', 'Original Hugging Face tensor names')
    writer.add_string('repack.nvfp4_semantics', 'weight = decode_ggml_NVFP4(weight) * weight_scale_2; weight_scale is embedded in NVFP4 blocks; input_scale retained separately')
    writer.add_string('repack.u8_semantics', 'U8 auxiliary tensors use GGML I8 storage with identical raw bits; reinterpret as unsigned. lm_head.weight_scale is E8M0 with group_size=32.')
    writer.add_string('repack.source_headers_json', json.dumps(headers, separators=(',', ':')))
    writer.add_string('repack.source_config_json', (source / 'config.json').read_text())
    writer.add_string('repack.source_index_json', (source / 'model.safetensors.index.json').read_text())
    writer.add_string('repack.source_tokenizer_json', (source / 'tokenizer.json').read_text())
    writer.add_string('repack.source_tokenizer_config_json', (source / 'tokenizer_config.json').read_text())
    writer.add_string('repack.source_generation_config_json', (source / 'generation_config.json').read_text())
    writer.add_string('repack.source_download_manifest_json', (source / 'download-manifest.json').read_text())
    writer.add_string('repack.gguf_py_revision', 'aikar-engine Raon standard NVFP4 integration')
    writer.add_chat_template((source / 'chat_template.jinja').read_text())
    config = json.loads((source / 'config.json').read_text())
    writer.add_block_count(config['num_hidden_layers'])
    writer.add_context_length(config['max_position_embeddings'])
    writer.add_embedding_length(config['hidden_size'])
    writer.add_head_count(config['num_attention_heads'])
    writer.add_expert_count(config['num_experts'])
    writer.add_expert_used_count(config['num_experts_per_token'])
    # Preserve BPE vocabulary and merges; do not claim a different supported
    # tokenizer preprocessor. The exact custom regex lives in tokenizer_json.
    tok = json.loads((source / 'tokenizer.json').read_text())
    vocab = tok['model']['vocab']
    tokens = [f'[PAD{i}]' for i in range(config['vocab_size'])]
    types = [int(gguf.TokenType.UNUSED)] * len(tokens)
    for token, index in vocab.items():
        tokens[index] = token
        types[index] = int(gguf.TokenType.NORMAL)
    for token in tok['added_tokens']:
        tokens[token['id']] = token['content']
        types[token['id']] = int(gguf.TokenType.CONTROL if token['special'] else gguf.TokenType.USER_DEFINED)
    writer.add_tokenizer_model('gpt2')
    writer.add_tokenizer_pre('raon1_mini')
    writer.add_token_list(tokens)
    writer.add_token_types(types)
    merges = tok['model']['merges']
    writer.add_token_merges([' '.join(m) if isinstance(m, list) else m for m in merges])
    writer.add_eos_token_id(vocab.get('<|im_end|>', 259202))
    writer.add_pad_token_id(vocab.get('<|endoftext|>', 259200))
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)

