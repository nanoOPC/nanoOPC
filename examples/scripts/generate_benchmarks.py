#!/usr/bin/env python3
"""Generate reproducible canonical OASIS teaching and benchmark layouts."""

from __future__ import annotations

from pathlib import Path

import nanoopc as nopc

PATTERNS = [
    "iso_dense_lines",
    "l_corner",
    "t_junction",
    "sram_clip",
    "contact_array",
    "m1_benchmark",
]


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "layouts" / "canonical"
    out_dir.mkdir(parents=True, exist_ok=True)
    for pat in PATTERNS:
        oas_path = out_dir / f"{pat}.oas"
        nopc.create_canonical_layout(pat, oas_path, layer=(1, 0))
        inv = nopc.inspect_layout(oas_path)
        print(f"Generated {oas_path.name:<22} | cell={inv['top_cells'][0]:<16} | DBU={inv['dbu_nm']} nm")


if __name__ == "__main__":
    main()
