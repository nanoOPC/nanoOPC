---
name: nanoopc
description: Run high-performance computational lithography (OPC & ILT) on OASIS and GDSII layouts, inspect segmentation points and model evaluation points (MEPs), compare peer-reviewed solvers, and export verified OASIS results via CLI, MCP, or Python SDK.
---

# nanoOPC Agent Skill

Use `nanoopc` for computational lithography simulation, Optical Proximity Correction (OPC), Inverse Lithography Technology (ILT), and OASIS/GDSII metrology.

## 1. Self-Discovery First

Always start with machine-readable discovery or layout inspection using `--json`:

```bash
nanoopc describe --json
nanoopc template list --json
nanoopc layout inspect input.oas --json
nanoopc solve list --json
```

Read `data.top_cells`, `data.layers`, and `data.dbu_nm` before choosing a target layer (`layer/datatype`, e.g., `1/0` or `67/20`). For physically $k_1$-calibrated model+layout pairings (32 nm 193i M1, Quasar Via, 65 nm dipole, SKY130 248 nm), use `nanoopc template inspect <id> --json` and `nanoopc template run <id> --solver ilt_mosaic --json`.

## 2. Inspect Segmentation Points & Model Evaluation Points (MEPs)

Before running a solver, inspect edge fragmentation, segmentation vertices, aerial intensity, NILS, and baseline signed EPE:

```bash
nanoopc segment inspect input.oas --layer 1/0 --preset arf_193_immersion --json
```

## 3. Run or Compare Published OPC / ILT Solvers

Available clean-room peer-reviewed solvers:
- `rule_opc` — Rule-based OPC (Cobb & Zakhor, SPIE 1995)
- `mbopc_epe` — EPE-driven Model-Based OPC (Cobb & Zakhor, SPIE 1996/1997)
- `mbopc_intensity` — Intensity-slope MBOPC (Yu & Pan, ICCAD 2007)
- `ilt_pixel` — Continuous Pixel ILT (Poonawala & Milanfar, IEEE TIP 2007)
- `ilt_mosaic` — Process-Window-Aware ILT (Gao et al., DAC 2014; ICCAD 2013 metrics)
- `ilt_levelset` — Level-Set Curvilinear ILT (Shen, Wong & Lam, Optics Express 2009/2011)

Run one solver and export full replacement + comparison OASIS + Markdown/JSON reports:

```bash
nanoopc solve run input.oas \
  --layer 1/0 \
  --solver ilt_mosaic \
  --preset arf_193_immersion \
  --output-dir out \
  --base-name result \
  --format oas \
  --json
```

Compare multiple solvers side by side:

```bash
nanoopc solve compare input.oas --layer 1/0 --json
```

## 4. Stateful REPL & Batch JSONL (CLI-Anything Pattern)

For multi-step interactive sessions with undo/history:

```bash
nanoopc repl --json
```

For parallel/scripted pipelines, stream JSONL requests into `nanoopc batch -`:

```json
{"id": "1", "op": "inspect_layout", "path": "input.oas"}
{"id": "2", "op": "run_solver", "path": "input.oas", "solver": "mbopc_epe", "export_compare": "out/compare.oas"}
```

## 5. MCP Server Integration

Register `nanoopc-mcp` (or `nanoopc mcp`) as a stdio MCP server in Claude Code, Codex, Cursor, or Antigravity to expose `list_solvers`, `list_citations`, `list_templates`, `inspect_template`, `run_template`, `inspect_layout`, `inspect_segmentation`, `create_canonical_layout`, `run_opc_ilt`, and `compare_solvers` (plus resources `nanoopc://solvers`, `nanoopc://citations`, `nanoopc://presets`, `nanoopc://templates`).

See [`docs/en/api_reference.md`](../../docs/en/api_reference.md) for the full Python SDK (`OpticalModel`, `nanoopc.ops`, `nanoopc.templates`, `run_opc`, `run_ilt`) and [`papers/README.md`](../../papers/README.md) for all 8 reproduced peer-reviewed OPC/ILT papers.

## 6. Verification & Citations

- Read back exported OASIS files with `nanoopc layout inspect` or `layouttk inventory` to verify layers (`1/0` original, `2/0` mask, `10/0` nominal contour, `11/0` outer, `12/0` inner, `20/0` segmentation points, `21/0` MEPs).
- Export verified BibTeX via `nanoopc citations bibtex`.
