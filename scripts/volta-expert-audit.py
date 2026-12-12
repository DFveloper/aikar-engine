#!/usr/bin/env python3
"""Join CUDA/NVTX expert ranges, Graph clones, and opt-in tensor metadata."""

import argparse
import bisect
import collections
import csv
import json
import re
import sqlite3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace")
    parser.add_argument("metadata")
    parser.add_argument("output_prefix")
    args = parser.parse_args()
    metadata = {}
    current = None
    with open(args.metadata) as source:
        for line in source:
            if line.startswith("EXPERT_AUDIT\t"):
                fields = line.rstrip().split("\t")
                current = {"name": fields[1], "weight": fields[2], "tensors": {}}
                current.update(field.split("=", 1) for field in fields[3:])
                metadata.setdefault(fields[1], current)
            elif line.startswith("EXPERT_TENSOR\t") and current is not None:
                fields = line.rstrip().split("\t")
                tensor = {"name": fields[2], "type": fields[3],
                          "ne": [int(x) for x in fields[4].split(",")],
                          "nb": [int(x) for x in fields[5].split(",")]}
                tensor.update(field.split("=", 1) for field in fields[6:])
                current["tensors"][fields[1]] = tensor
    connection = sqlite3.connect(f"file:{args.trace}?mode=ro", uri=True)
    ranges = connection.execute("SELECT start,end,text,globalTid FROM NVTX_EVENTS WHERE text LIKE 'expert:%' ORDER BY start").fetchall()
    if not ranges:
        raise RuntimeError("no expert NVTX ranges: enable GGML_CUDA_EXPERT_AUDIT and trace cuda,nvtx")
    starts = [row[0] for row in ranges]

    def owner(timestamp, tid=None):
        index = bisect.bisect_right(starts, timestamp) - 1
        if index >= 0:
            start, end, text, range_tid = ranges[index]
            if start <= timestamp <= end and (tid is None or tid == range_tid):
                return text
        return None

    graph_labels = {}
    original = {}
    graph_events = []
    if connection.execute("SELECT 1 FROM sqlite_master WHERE name='CUDA_GRAPH_EVENTS'").fetchone():
        graph_events = connection.execute("SELECT start,graphNodeId,originalGraphNodeId,globalTid FROM CUDA_GRAPH_EVENTS ORDER BY start")
    for start, node, source, tid in graph_events:
        label = owner(start, tid)
        if label:
            graph_labels[node] = label
        if source is not None:
            original[node] = source

    def graph_owner(node):
        seen = set()
        while node not in graph_labels and node in original and node not in seen:
            seen.add(node)
            node = original[node]
        return graph_labels.get(node)

    runtime = {correlation: (start, tid) for correlation, start, tid in connection.execute("SELECT correlationId,start,globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME")}
    summary = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0.0]))
    with open(args.output_prefix + "-kernels.csv", "w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["node", "weight", "kernel", "graph_replay", "start_ns", "gpu_us"])
        query = """SELECT k.start,k.end,k.correlationId,k.graphNodeId,s.value
                   FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName ORDER BY k.start"""
        for start, end, correlation, graph, kernel in connection.execute(query):
            label = graph_owner(graph) if graph is not None else None
            if label is None and correlation in runtime:
                label = owner(*runtime[correlation])
            if not label:
                continue
            _, name, weight = label.split(":", 2)
            elapsed = (end - start)/1000
            writer.writerow([name, weight, kernel, int(graph is not None), start, elapsed])
            entry = summary[name][kernel]
            entry[0] += 1
            entry[1] += elapsed
    with open(args.output_prefix + "-projections.json", "w") as output:
        rows = []
        for name, kernels in summary.items():
            if name not in metadata:
                raise RuntimeError(f"missing metadata for {name}")
            row = dict(metadata[name])
            weight = row["tensors"]["0"]
            activation = row["tensors"]["1"]
            ids = row["tensors"]["2"]
            row.update(layer=int(re.search(r"blk\.(\d+)\.", row["weight"])[1]),
                       projection="fused_gate_up" if "gate_up" in row["weight"] else "down",
                       M=activation["ne"][2], N=weight["ne"][1], K=weight["ne"][0],
                       experts=weight["ne"][2], routed_rows=ids["ne"][0]*ids["ne"][1],
                       kernels={key: {"calls": value[0], "gpu_us": value[1]} for key, value in kernels.items()})
            rows.append(row)
        json.dump(sorted(rows, key=lambda r: (r["layer"], r["projection"])), output, indent=2)
    print(f"{len(summary)} logical projections, {sum(v[0] for k in summary.values() for v in k.values())} attributed GPU kernels")


if __name__ == "__main__":
    main()
