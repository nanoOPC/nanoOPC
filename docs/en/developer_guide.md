# Developer, Python SDK, GUI & AI-Agent Guide

English | [简体中文](../zh-CN/developer_guide.md)

## 1. Writing a Custom OPC or ILT Solver in Python

Start with a layout and one update function. The SDK prepares the target and model, measures each candidate at fixed target sites, records the iterations, and exports a standard `RunResult`.

```python
import numpy as np
import nanoopc as nopc

target = "examples/layouts/canonical/l_corner.oas"

def edge_step(state):
    return -0.65 * state.segment_epe_nm

def pixel_step(state):
    return np.clip(state.mask - 0.3 * state.gradient, 0, 1)

opc = nopc.run_opc(target, edge_step, iterations=10)
ilt = nopc.run_ilt(target, pixel_step, iterations=20)

opc.save_opc_review_layout("out/python_opc.oas")
ilt.save_opc_review_layout("out/python_ilt.oas")
```

Run the [callback demo](../../examples/scripts/callback_solver_demo.py) from the repository root to generate both OASIS review layouts and metrology reports.

### Model-based OPC loop

`run_opc(target)` uses damped EPE feedback by default. Supply an update function to change how the edge increment is calculated. The SDK freezes the target segments and evaluation sites, simulates the current mask, limits the proposed step and cumulative bias, and reconstructs the candidate. Failed mask rule checks trigger a half, quarter and eighth step retry. If every trial fails, the run stops with `no_legal_edge_move` and returns the retained mask. The history records the applied `step_scale` and current MRC status.

Set `initial_bias_nm` to start with a uniform or per-segment prebias. The prebiased mask supplies the before measurements while the target and its sites stay fixed. Set `epe_tolerance_nm` to the nominal EPE limit, which defaults to 4 nm. Convergence requires a printed contour crossing within the tolerance at every site. Use `stop_on_tolerance=False` for a fixed-iteration experiment or `enforce_mrc=False` to study candidates that fail the mask rules.

### What your function receives

| Data | Use |
| --- | --- |
| `state.segments`, `state.bias_nm` | Fixed target edges and their accumulated shifts. OPC callbacks return an **increment** in nm per segment. Positive increments move along the outward normal. |
| `state.target_polygons`, `state.mask_polygons`, `state.mrc_report` | Fixed target geometry, the actual geometry simulated in this iteration, and the current mask rule report. |
| `state.segment_epe_nm`, `state.mep_intensity`, `state.mep_threshold`, `state.mep_slope` | Signed EPE by segment and measured intensity, print threshold, and normal intensity slope by evaluation site. Map a per-site signal back to the edges with `state.segment_mean(values)`. |
| `state.mask`, `state.target`, `state.intensity` | Current mask, binary target, and nominal aerial image on the simulation grid. The ILT callback returns the **next mask** in `[0, 1]` with shape `(ny, nx)`. |
| `state.resist_image`, `state.resist_derivative`, `state.gradient` | ILT soft print, its intensity derivative, and the mask gradient of half the summed squared print error. These fields are computed on demand. |
| `state.model` | Lower-level simulation, resist and adjoint operations for either callback. Use `simulate(mask, corner_idx)`, `resist_response(intensity)`, and `adjoint(mask, dloss_d_intensity, corner_idx)`. |
| `state.metrics`, `state.iteration` | Binary-mask metrology and the iteration being updated. Iteration 0 is the baseline. |

Return `None` to stop. `progress_cb(record, total)` receives the baseline and each measured candidate and can return `False` to cancel. A converged OPC run returns the mask that met the EPE limit. Otherwise the solver retains the lowest-scoring eligible iterate. OPC uses nominal mean absolute EPE and ILT uses the nominal binary pattern error. Supply `objective(metrics)` to choose a different score, or `keep_best=False` to return the last iterate. Both solvers report mask rule checks for the returned geometry. The OPC callback proposes a step and the SDK applies the configured limits and checks.

Pass an OASIS/GDSII path, a `LayoutClip`, or nanometer polygons. To choose the layer, top cell or ROI, prepare the clip with `load_layout(..., layer=..., top_cell=..., roi=...)`. Optics and segmentation can be set with `optical` and `solver_config`.

For a fully custom optimization loop, use `BaseSolver` with `@nopc.register_solver(...)`. [Class-based example](../../examples/scripts/custom_solver_demo.py).

## 2. `layouttk` & PyTorch Interoperability

- **From `layouttk.Layout` / `Region` / `PolygonBatch`**:
  ```python
  from layouttk import Layer, Layout
  import nanoopc as nopc

  ly = Layout.read("examples/layouts/canonical/l_corner.oas")
  clip = nopc.from_layouttk(ly, layer=Layer(1, 0))
  res = nopc.run_solver(clip, solver="mbopc_epe")
  verts, indptr = nopc.polygons_to_numpy(res.optimized_polygons, dbu_nm=1.0)
  ```
- **PyTorch Differentiable Layer** (when `torch` is installed):
  ```python
  import torch
  import nanoopc as nopc

  model = nopc.OpticalModel((0, 0, 380, 380), pixel_nm=8.0, params="arf_193_immersion")
  litho = nopc.make_torch_litho_layer(model, corner_idx=0)
  mask = torch.zeros(model.shape, dtype=torch.float64, requires_grad=True)
  aerial = litho(mask)
  aerial.sum().backward()  # Uses Rust SOCS analytical adjoint!
  ```

## 3. Pure-Rust Cross-Platform Native GUI Review Guide

Build & launch the standalone native binary (`macOS` / `Windows` / `Linux`, zero Qt/LGPL dependency):

```bash
cargo build --release -p nanoopc-gui
./target/release/nanoopc-gui examples/layouts/canonical/m1_benchmark.oas
```

1. **Original OASIS & Context Layers**: Open any `.oas` or `.gds` file, switch Top Cell and Layer/Datatype, and toggle `Original OASIS` (cyan) and `Context` (slate) overlays.
2. **Segmentation Points**: Toggle `Segmentation Pts` to view diamond markers at `original_corner` (cyan), `corner_split` (orange), and `fragment_split` (yellow) vertices plus outward normal ticks. Click any row in the **Segmentation Pts** tab to zoom onto that vertex.
3. **Model Evaluation Points (MEPs)**: Toggle `Model Eval Pts (MEPs)` and `EPE Vectors` to inspect green pass markers, red violation markers, and signed EPE displacement arrows from each MEP to the printed contour. Click any row in the **Model Eval Points** tab (or click a marker on canvas) to cross-highlight and zoom.
4. **Before/After Comparison & Export**: Drag the **Before/After Wipe** slider to compare unoptimized vs optimized aerial images, view the **Paper Citation Card** with DOI & Copy BibTeX, and export Comparison or Full Replacement OASIS files.

### Comparison OASIS Default Layer Map

| Layer/DT | Content |
| --- | --- |
| `1/0` | Original target polygons |
| `2/0` | Optimized OPC / ILT mask polygons |
| `10/0` | Nominal printed contour |
| `11/0` | Process-window outer contour (overdose / best focus) |
| `12/0` | Process-window inner contour (underdose / defocus) |
| `20/0` | Segmentation point markers (diamonds) |
| `21/0` | Model evaluation point (MEP) markers (diamonds) |

## 4. AI-Agent Integration (CLI-Anything + MCP + Skill)

### JSON-First CLI, REPL & Batch Mode
- Self-discovery: `nanoopc describe --json`
- Stateful REPL with undo: `nanoopc repl --json`
- Batch JSONL stream: `nanoopc batch jobs.jsonl`

### MCP Server Configuration Example (Claude Code / Cursor / Codex / Antigravity)

```json
{
  "mcpServers": {
    "nanoopc": {
      "command": "/path/to/nanoOPC/.venv/bin/nanoopc-mcp",
      "args": []
    }
  }
}
```

### Agent Skill
Copy or symlink `skills/nanoopc/SKILL.md` into your agent's skill directory to enable zero-prompt discovery of `nanoopc` workflows.
