"""Check external vs embedded decision inference with the same base and Loop weights."""
import argparse
import math
import os
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runner", "base", "loop", "head", "packed"):
        parser.add_argument(name)
    parser.add_argument("-ngl", default="0")
    args = parser.parse_args()
    env = os.environ.copy()
    env.pop("AIKAR_GEMMA4_LOOP_ADAPTER", None)
    env.pop("AIKAR_GEMMA4_DECISION_HEAD", None)

    def run(model, *question, **overrides):
        result = subprocess.run([args.runner, "-m", model, "-ngl", args.ngl, "--decision", *question],
                                env={**env, **overrides}, text=True, capture_output=True)
        if result.returncode:
            raise RuntimeError(result.stderr[-3000:])
        rows = [line.split("\t", 2) for line in result.stdout.splitlines()]
        assert len(rows) == (2 if question[0] == "noul" else len(question) - 3)
        assert math.isclose(sum(float(row[0]) for row in rows), 1, abs_tol=1e-6)
        assert all(math.isfinite(float(row[1])) for row in rows)
        print(question[0], rows)
        return rows

    choice = ("choice", "Paris is in France.", "Where is Paris?", "France", "Italy", "Japan")
    packed = run(args.packed, *choice)
    external = run(args.base, *choice, AIKAR_GEMMA4_LOOP_ADAPTER=args.loop, AIKAR_GEMMA4_DECISION_HEAD=args.head)
    for a, b in zip(packed, external):
        assert a[2] == b[2] and math.isclose(float(a[1]), float(b[1]), abs_tol=1e-4)
    run(args.packed, "score", "Very good", "Sentiment", "negative", "neutral", "positive")
    run(args.packed, "noul", "The light is green.", "The light is green.", AIKAR_GEMMA4_DECISION_HEAD=args.head)


if __name__ == "__main__":
    main()
