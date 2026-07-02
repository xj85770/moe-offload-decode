#!/usr/bin/env python3
"""Generate fixture.ndjson.

Expected analyzer aggregate after skipping forward_index==0 warmup:
    common layers = 0,1,2,3,4
    mean distinct at n_positions==1 = 2.000
    mean distinct at n_positions==2 = 3.800
    union_multiplier = 1.900

The fixture also includes a higher-il MTP/nextn-looking @1 record with layers
100 and 101, which must not enter the headline aggregate because those layers
are absent from the @2 main-context verify bucket.
"""

from __future__ import annotations

import json
import sys
from typing import TextIO


def layer(layer_index: int, distinct_experts: int) -> dict[str, int]:
    return {
        "layer_index": layer_index,
        "n_expert_used": 2,
        "distinct_experts": distinct_experts,
    }


def make_record(forward_index: int, n_positions: int, layers: list[dict[str, int]]) -> dict[str, object]:
    return {
        "state_id": 1,
        "forward_index": forward_index,
        "n_positions": n_positions,
        "layers": layers,
    }


def write_fixture(out: TextIO) -> None:
    records = [
        make_record(0, 2, [layer(i, 9) for i in range(5)]),  # warmup garbage; skipped by default
        make_record(1, 1, [layer(100, 2), layer(101, 2)]),    # stray MTP/nextn layer population
        make_record(2, 1, [layer(i, 2) for i in range(5)]),   # spec-off target baseline
        make_record(3, 1, [layer(i, 2) for i in range(5)]),   # spec-off target baseline
        make_record(4, 2, [layer(i, v) for i, v in enumerate([4, 4, 4, 4, 3])]),
        make_record(5, 2, [layer(i, v) for i, v in enumerate([4, 4, 4, 4, 3])]),
    ]

    for record in records:
        out.write(json.dumps(record, separators=(",", ":")) + "\n")


def main() -> int:
    write_fixture(sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
