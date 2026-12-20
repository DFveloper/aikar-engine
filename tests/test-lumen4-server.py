"""Run against llama-server with a packed Lumen model and gemma-decide LoRA at id 0."""
from concurrent.futures import ThreadPoolExecutor
import base64
import struct
import zlib
import json
import math
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def request(path, data=None):
    body = json.dumps(data).encode() if data is not None else None
    req = Request(root + path, body, {"Content-Type": "application/json"})
    with urlopen(req, timeout=120) as response:
        return json.load(response)


def solid_image(rgb):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", 128, 128, 8, 2, 0, 0, 0)
    pixels = zlib.compress((b"\0" + rgb * 128) * 128)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", pixels) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def decision(passes, scale=None):
    data = dict(example, loop_passes=passes)
    if scale is not None:
        data["lora"] = [{"id": 0, "scale": scale}]
    result = request("/v1/systemone", data)
    assert result["loop_passes"] == passes
    probs = result["answers"]["city"]["probabilities"]
    assert math.isclose(sum(probs.values()), 1, abs_tol=1e-5)
    return tuple(probs[k] for k in ("France", "Italy", "Japan"))


def chat(passes):
    result = request("/v1/chat/completions", dict(chat_body, loop_passes=passes))
    assert result["choices"][0]["message"]["role"] == "assistant"


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:11435"
    example = {"state": "Paris is in France.", "questions": {"city": {
        "type": "choice", "instructions": "Where is Paris?", "options": ["France", "Italy", "Japan"]}}}
    chat_body = {"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 5}
    props = request("/props")
    assert {"decisions", "text"} <= set(props["output_modalities"])
    assert request("/detokenize", {"tokens": [38, 100]})["content"] == "<unused32><|channel>"
    result = request("/completion", dict(prompt="Hello", n_predict=3, temperature=0, return_tokens=True,
                                         logit_bias={"38": 100, "100": 65}))
    assert result["tokens"] == [100] * 3, result["tokens"]
    # Volta switches expert prefill kernels at 256 tokens.
    for size in (255, 256, 1024):
        prompt = request("/tokenize", {"content": "Hello " * size})["tokens"][:size]
        result = request("/completion", dict(prompt=prompt, n_predict=4, cache_prompt=False, seed=1, n_probs=2))
        assert result["tokens_evaluated"] == size
        assert "<unused" not in result["content"], result["content"]
        for token in result["completion_probabilities"]:
            assert token["logprob"] is not None and math.isfinite(token["logprob"]), token
    ref = {n: decision(n) for n in range(1, 5)}
    assert len(set(ref.values())) > 1
    assert math.dist(decision(3, 0), ref[3]) > 0.01
    assert math.dist(decision(3, 1), ref[3]) < 1e-5
    if any(a["task_name"] == "gev-decision" for a in request("/lora-adapters")):
        if props.get("modalities", {}).get("vision"):
            scores = []
            for rgb in (b"\xff\0\0", b"\0\0\xff"):
                result = request("/v1/decide", dict(kind="choice", question="What color is the image?",
                                                    images=[solid_image(rgb)], options=["red", "blue"]))
                scores.append(result["probabilities"])
            assert math.dist(*scores) > 1e-5
        for kind, size in (("choice", 3), ("score", 6), ("noul", 2)):
            data = dict(state=example["state"], kind=kind, question="Where is Paris?", loop_passes=2)
            if kind == "choice":
                data["options"] = ["France", "Italy", "Japan"]
            answer = request("/v1/decide", data)
            assert len(answer["probabilities"]) == size and answer["loop_passes"] == 2
            assert math.isclose(sum(answer["probabilities"]), 1, abs_tol=1e-6)
            assert answer["choice"] == answer["options"][answer["choice_index"]]
            if kind == "choice":
                assert math.dist(answer["probabilities"], ref[2]) < 1e-5
    with ThreadPoolExecutor(4) as pool:
        futures = [(n, pool.submit(decision, n)) for n in (4, 1, 3, 2)]
        chats = [pool.submit(chat, n) for n in (2, 4)]
        for n, future in futures:
            assert math.dist(future.result(), ref[n]) < 1e-5
        for future in chats:
            future.result()
    result = request("/v1/decisions", dict(example, questions=[
        {"type": "noul", "statement": "Paris is in France."},
        {"type": "score", "instructions": "Accuracy", "min": 1, "max": 3}]))
    assert result["loop_passes"] == props["loop_passes"]
    assert 0 <= result["decisions"]["q_0"]["noul"] <= 1
    assert len(result["decisions"]["q_1"]["probabilities"]) == 3
    for path, data in [("/v1/systemone", example), ("/v1/chat/completions", chat_body)]:
        for n in (0, 5, 1.5, True):
            try:
                request(path, dict(data, loop_passes=n))
            except HTTPError as exc:
                assert exc.code == 400
            else:
                raise AssertionError((path, n))
    print("Lumen server checks passed")
