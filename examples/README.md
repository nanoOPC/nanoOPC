# nanoOPC Examples & Benchmarks

English | [简体中文](README.zh-CN.md)

## Included OASIS & GDSII Layouts

1. **Canonical Computational Lithography Suite (`examples/layouts/canonical/*.oas`)** — clean-room MIT-licensed 1 nm DBU OASIS clips with target layer `1/0` and context border `100/0`:
   - `iso_dense_lines.oas`: Isolated 90 nm line vs 3 dense 80 nm lines (iso-dense proximity bias).
   - `l_corner.oas`: Classic 90 nm L-corner (inner/outer corner rounding + line-end pullback).
   - `t_junction.oas`: T-junction proximity hotspot.
   - `sram_clip.oas`: Coupled 2D interconnect metal clip.
   - `contact_array.oas`: 2×3 90 nm contact hole array.
   - `m1_benchmark.oas`: Multi-feature M1 benchmark clip inspired by academic contest topologies.
2. **Open-Source SKY130 Standard Cells (`examples/layouts/sky130/`)** — Apache-2.0 licensed standard cells from Google/SkyWater (`sky130_fd_sc_hd__inv_1.{oas,gds}` and `sky130_fd_sc_hd__fah_1.{oas,gds}`, target Metal-1/local-interconnect layer `67/20`), with pinned commit provenance in `*.SOURCE.json`.

## Runnable Scripts

```bash
# Regenerate all canonical OASIS files
.venv/bin/python examples/scripts/generate_benchmarks.py

# Benchmark all 6 published OPC & ILT solvers across L-Corner, M1, and SKY130
.venv/bin/python examples/scripts/benchmark_solvers.py

# Verify a stitched contact mask against a 10%-of-CD EPE limit
.venv/bin/python examples/scripts/tiled_epe_demo.py --output-dir out/epe_demo

# Run the OPC and ILT examples with one update function each
.venv/bin/python examples/scripts/callback_solver_demo.py

# Run a 25-line custom Python Nesterov ILT solver backed by Rust SOCS adjoints
.venv/bin/python examples/scripts/custom_solver_demo.py

# Run all 8 reproduced peer-reviewed OPC/ILT papers on paired calibrated templates
.venv/bin/python papers/benchmark_papers.py --templates iccad13_m1_193i via_array_193i_quasar
```

For full peer-reviewed paper reproductions and BibTeX, see [`papers/README.md`](../papers/README.md). For calibrated paired `(optical model + layout)` templates, see `nanoopc template list --json` and [`docs/en/api_reference.md`](../docs/en/api_reference.md).
