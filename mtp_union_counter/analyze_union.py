#!/usr/bin/env python3
"""Analyze GLM MoE union-expert-load NDJSON.

Computes the union multiplier as:
    mean(distinct_experts | n_positions == K, common layers only) /
    mean(distinct_experts | n_positions == 1)
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, DefaultDict, Iterable


@dataclass
class Bucket:
    by_positions: DefaultDict[int, list[float]] = field(default_factory=lambda: defaultdict(list))

    def add(self, n_positions: int, value: float) -> None:
        self.by_positions[n_positions].append(value)

    def mean(self, n_positions: int) -> float | None:
        values = self.by_positions.get(n_positions, [])
        if not values:
            return None
        return statistics.fmean(values)

    def count(self, n_positions: int) -> int:
        return len(self.by_positions.get(n_positions, []))

    def values(self, n_positions: int) -> list[float]:
        return self.by_positions.get(n_positions, [])


def load_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise SystemExit(f"{path}:{line_no}: record is not a JSON object")
            records.append(record)
    return records


def has_residency(records: Iterable[dict[str, Any]]) -> bool:
    for record in records:
        for layer in record.get("layers", []):
            if isinstance(layer, dict) and "host_offloaded" in layer:
                return True
    return False


def include_layer(layer: dict[str, Any], use_residency_filter: bool) -> bool:
    if not use_residency_filter:
        return True
    return layer.get("host_offloaded") is True


def format_float(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}"


def multiplier(bucket: Bucket, verify_positions: int) -> float | None:
    mean_1 = bucket.mean(1)
    mean_k = bucket.mean(verify_positions)
    if mean_1 is None or mean_k is None or mean_1 == 0:
        return None
    return mean_k / mean_1


def interpretation(value: float | None, verify_positions: int) -> str:
    if value is None:
        return f"insufficient common-layer n_positions==1 and n_positions=={verify_positions} samples"
    if value < 1.15:
        return f"{value:.3f} is consistent with little/no union tax"
    if value < 1.6:
        return f"{value:.3f} is consistent with a moderate union tax; the selected verify bucket may be marginal"
    return f"{value:.3f} is consistent with a large union tax that could explain a speculative negative"


def record_int(record: dict[str, Any], key: str, default: int = 0) -> int:
    try:
        return int(record.get(key, default))
    except (TypeError, ValueError):
        return default


def format_histogram(histogram: Counter[int]) -> str:
    if not histogram:
        return "empty"
    return ", ".join(f"{n}:{histogram[n]}" for n in sorted(histogram))


def format_layer_set(layers: set[int]) -> str:
    if not layers:
        return "none"

    ordered = sorted(layers)
    if len(ordered) <= 12:
        return ",".join(str(layer) for layer in ordered)

    head = ",".join(str(layer) for layer in ordered[:12])
    return f"{head},...(+{len(ordered) - 12})"


def analyze(path: Path, verify_positions: int, include_warmup: bool) -> int:
    records = load_records(path)
    use_residency_filter = has_residency(records)

    histogram = Counter(record_int(record, "n_positions") for record in records)
    skipped_warmup = 0
    per_layer: dict[int, Bucket] = {}

    for record in records:
        if not include_warmup and record_int(record, "forward_index", -1) == 0:
            skipped_warmup += 1
            continue

        n_positions = record_int(record, "n_positions")
        if n_positions not in (1, verify_positions):
            continue

        layers = record.get("layers", [])
        if not isinstance(layers, list):
            continue

        for layer in layers:
            if not isinstance(layer, dict) or not include_layer(layer, use_residency_filter):
                continue

            layer_index = int(layer.get("layer_index", -1))
            distinct = float(layer.get("distinct_experts", 0))

            per_layer.setdefault(layer_index, Bucket()).add(n_positions, distinct)

    layers_1 = {layer_index for layer_index, bucket in per_layer.items() if bucket.count(1) > 0}
    layers_k = {layer_index for layer_index, bucket in per_layer.items() if bucket.count(verify_positions) > 0}
    common_layers = layers_1 & layers_k

    aggregate = Bucket()
    for layer_index in common_layers:
        bucket = per_layer[layer_index]
        aggregate.by_positions[1].extend(bucket.values(1))
        aggregate.by_positions[verify_positions].extend(bucket.values(verify_positions))

    scope = "host_offloaded layers" if use_residency_filter else "all layers (no host_offloaded field found)"
    print(f"input: {path}")
    print(f"scope: {scope}")
    print(f"verify bucket: n_positions=={verify_positions}")
    print(f"n_positions histogram (records): {format_histogram(histogram)}")
    if skipped_warmup:
        print(f"WARNING: skipped {skipped_warmup} forward_index==0 warmup record(s); pass --include-warmup to include")
    if layers_1 != layers_k:
        print(
            "WARNING: layer sets differ between "
            f"n_positions==1 and n_positions=={verify_positions}; "
            "headline aggregate is restricted to their intersection"
        )
        print(f"only @1 layers: {format_layer_set(layers_1 - layers_k)}")
        print(f"only @{verify_positions} layers: {format_layer_set(layers_k - layers_1)}")
    print(f"aggregate common layers: {len(common_layers)} ({format_layer_set(common_layers)})")
    print()

    mean_k_label = f"mean@{verify_positions}"
    n_k_label = f"n@{verify_positions}"
    header = f"{'layer':>8} {'mean@1':>8} {mean_k_label:>8} {'mult':>8} {'n@1':>5} {n_k_label:>5}"
    print(header)

    for layer_index in sorted(per_layer):
        bucket = per_layer[layer_index]
        print(
            f"{layer_index:>8} "
            f"{format_float(bucket.mean(1)):>8} "
            f"{format_float(bucket.mean(verify_positions)):>8} "
            f"{format_float(multiplier(bucket, verify_positions)):>8} "
            f"{bucket.count(1):>5} "
            f"{bucket.count(verify_positions):>5}"
        )

    headline = multiplier(aggregate, verify_positions)
    print("-" * len(header))
    print(
        f"{'aggregate':>8} "
        f"{format_float(aggregate.mean(1)):>8} "
        f"{format_float(aggregate.mean(verify_positions)):>8} "
        f"{format_float(headline):>8} "
        f"{aggregate.count(1):>5} "
        f"{aggregate.count(verify_positions):>5}"
    )
    print()
    print(f"headline union_multiplier: {format_float(headline)}")
    print(f"interpretation: {interpretation(headline, verify_positions)}")
    return 0 if headline is not None else 1


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ndjson", type=Path, help="union_counter NDJSON log")
    parser.add_argument(
        "--k",
        "--verify-positions",
        dest="verify_positions",
        type=int,
        default=2,
        help="n_positions bucket for verify forwards (default: 2; inspect the histogram, some depth-2 paths use 3)",
    )
    parser.add_argument(
        "--include-warmup",
        action="store_true",
        help="include forward_index==0 instead of treating it as warmup",
    )
    args = parser.parse_args(argv)
    if args.verify_positions <= 1:
        parser.error("--k/--verify-positions must be greater than 1")
    return analyze(args.ndjson, args.verify_positions, args.include_warmup)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
