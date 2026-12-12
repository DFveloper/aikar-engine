
import sys
import json
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT.parent / "gemma4-tiny-6l-hf"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "gguf-py"))

import gguf
from conversion import gemma

VOCAB_SIZE = 8192
HEAD_DIM = 64
KV_HEADS = 2

# ── Direct GGUF tokenizer ────────────────────────

def set_vocab_direct(self):
    w = self.gguf_writer

    tokens = [
        "<pad>",
        "<eos>",
        "<bos>",
        "<unk>",
    ]

    scores = [0.0] * 4

    types = [
        gguf.TokenType.CONTROL,
        gguf.TokenType.CONTROL,
        gguf.TokenType.CONTROL,
        gguf.TokenType.UNKNOWN,
    ]

    # All 256 byte fallback tokens.
    for i in range(256):
        tokens.append(f"<0x{i:02X}>")
        scores.append(-1000.0)
        types.append(gguf.TokenType.BYTE)

    # Printable ASCII.
    for i in range(32, 127):
        tokens.append(chr(i))
        scores.append(-1.0)
        types.append(gguf.TokenType.NORMAL)

    tokens.append("▁")
    scores.append(-1.0)
    types.append(gguf.TokenType.NORMAL)

    # Fill the remaining embedding vocabulary.
    while len(tokens) < VOCAB_SIZE:
        tokens.append(f"<unused_{len(tokens)}>")
        scores.append(-1000.0)
        types.append(gguf.TokenType.UNUSED)

    assert len(tokens) == VOCAB_SIZE
    assert len(set(tokens)) == VOCAB_SIZE

    # SentencePiece-style tokenizer.
    # Sufficient for synthetic ASCII training data.
    w.add_tokenizer_model("llama")
    w.add_token_list(tokens)
    w.add_token_scores(scores)
    w.add_token_types(types)

    w.add_pad_token_id(0)
    w.add_eos_token_id(1)
    w.add_bos_token_id(2)
    w.add_unk_token_id(3)

    w.add_add_space_prefix(False)
    w.add_add_bos_token(True)

    print("[tiny] Direct GGUF tokenizer written")

# ── Restore missing Gemma 4 config ───────────────

def patch_hparams(self):
    self.hparams["global_head_dim"] = HEAD_DIM
    self.hparams["num_global_key_value_heads"] = KV_HEADS

    self.hparams["per_layer_config"] = {
        str(i): {
            "head_dim": HEAD_DIM,
            "num_key_value_heads": KV_HEADS,
        }
        for i in range(6)
    }

# ── Patch converter in memory only ───────────────

patched = []

for name, cls in list(vars(gemma).items()):
    if not isinstance(cls, type):
        continue

    if "gemma4" not in name.lower():
        continue

    if "generate_extra_tensors" not in cls.__dict__:
        continue

    original_extra = cls.generate_extra_tensors
    original_params = cls.set_gguf_parameters

    def extra(self, *args, _orig=original_extra, **kwargs):
        patch_hparams(self)
        yield from _orig(self, *args, **kwargs)

    def params(self, *args, _orig=original_params, **kwargs):
        patch_hparams(self)
        return _orig(self, *args, **kwargs)

    cls.generate_extra_tensors = extra
    cls.set_gguf_parameters = params
    cls.set_vocab = set_vocab_direct

    patched.append(name)

assert patched, "Gemma4 converter class not found"

print("[tiny] Patched:", patched)

# ── Execute conversion ──────────────────────────

sys.argv = [
    str(ROOT / "convert_hf_to_gguf.py"),
    str(MODEL),
    "--outfile",
    str(ROOT.parent / "gemma4-tiny-Q8_0.gguf"),
    "--outtype", "q8_0",
    "--fuse-qkv",
    "--fuse-gate-up-exps",
]

runpy.run_path(
    str(ROOT / "convert_hf_to_gguf.py"),
    run_name="__main__",
)
