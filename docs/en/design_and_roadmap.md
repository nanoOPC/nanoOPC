# nanoOPC Overall Architecture Design & Implementation Roadmap

English | [简体中文](../zh-CN/design_and_roadmap.md)

## 1. Mission & First-Principles Goals

`nanoOPC` is designed from first principles as a modern **computational lithography (OPC & ILT) teaching, algorithm-research, and AI-agent platform** with zero legacy baggage:

1. **Traceable algorithm sources**. The module index records published methods, project adaptations, software dependencies, DOIs and BibTeX. [Reference index](../REFERENCES.md).
2. **High-Performance Rust Native Core**: Built in Rust 2024 (`crates/nanoopc-core`) with integer-DBU OASIS/GDSII I/O (`layouttk`), multi-threaded 2D FFTs (`rustfft` + `rayon`), exact dual-space Hopkins TCC → SOCS eigen-decomposition (`nalgebra`), and exact analytical adjoints (VJP).
3. **Cross-Platform Pure-Rust Native GUI**: Built in pure Rust with `eframe`/`egui` + `rfd` (`crates/nanoopc-gui`) — single standalone binary across **macOS, Windows, and Linux**, 100% MIT/Apache-2.0 licensed (zero Qt/LGPL dependency), capable of interactively inspecting **original OASIS layouts, segmentation points, model evaluation points (MEPs), EPE vectors, aerial images, optimized masks, PVBand corners, convergence curves, SOCS spectra, and live academic citation cards**.
4. **Python Ecosystem Interoperability**: Modeled after `layouttk` using **PyO3 + Maturin** (`crates/nanoopc-py` → `nanoopc._core`), providing zero-copy NumPy exchange, direct `layouttk` `Layout`/`Region`/`PolygonBatch` adapters, a `@nanoopc.register_solver` plugin framework for writing custom Python OPC/ILT solvers in ~25 lines, and an optional PyTorch `autograd.Function` bridge.
5. **AI-Agent-Native Interfaces**: Inspired by `HKUDS/CLI-Anything` and `layouttk`, offering a JSON-first CLI (`--json`, `describe --json`, stateful `repl --json` with undo, `batch jobs.jsonl`), a standard **MCP** JSON-RPC 2.0 stdio server (`nanoopc-mcp`), and a drop-in Agent Skill (`skills/nanoopc/SKILL.md`).

---

## 2. System Architecture

```text
┌────────────────────────────────────────────────────────────────────────────┐
│  Pure-Rust Native GUI (crates/nanoopc-gui: eframe/egui + rfd, Win/Mac/Lin) │
│  • Interactive nm CAD Viewport (OASIS, SegPts, MEPs, EPE, Aerial, PVBand)  │
│  • Live Source/Pupil Preview, Convergence & SOCS Charts, Citation Cards    │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │ Direct zero-overhead Rust API
┌───────────────────────────────────▼────────────────────────────────────────┐
│                    Rust Core Engine (crates/nanoopc-core)                  │
│  ┌──────────────┐ ┌─────────────────────────┐ ┌─────────────────────────┐  │
│  │ layouttk 0.5 │ │ Hopkins/SOCS + Adjoint  │ │ 6 Peer-Reviewed Solvers │  │
│  │ OASIS/GDSII  │ │ Abbe / Gaussian / VTR   │ │ rule_opc, mbopc_epe,    │  │
│  │ Integer DBU  │ │ rustfft + rayon FFT2D   │ │ mbopc_intensity,        │  │
│  │ Boolean/MRC  │ │ Multi-Corner PVBand     │ │ ilt_pixel, ilt_mosaic,  │  │
│  └──────────────┘ └─────────────────────────┘ │ ilt_levelset + Citations│  │
│                                               └─────────────────────────┘  │
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │ PyO3 + NumPy (crates/nanoopc-py, Maturin)
┌───────────────────────────────────▼────────────────────────────────────────┐
│      Python SDK, Agent CLI & MCP Server (python/nanoopc + skills/)         │
│  • layouttk / NumPy / PyTorch Bridge & @register_solver Custom Solver API  │
│  • CLI-Anything JSON/REPL/Batch CLI (`nanoopc`)                            │
│  • MCP JSON-RPC 2.0 Stdio Server (`nanoopc-mcp`) + `skills/nanoopc/SKILL.md`│
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Built-in Peer-Reviewed Solvers

| Solver ID | Family | Mathematical Formulation | Primary Citations |
| --- | --- | --- | --- |
| `rule_opc` | Rule-based OPC | Edge bias + line-end hammerhead + outer/inner corner serifs | Cobb & Zakhor, *Proc. SPIE 2440*, 1995 (`10.1117/12.209263`) |
| `mbopc_epe` | Edge MBOPC | Corner-aware segmentation + signed EPE feedback at MEPs + MRC legalization | Cobb et al., *Proc. SPIE 2726/3051*, 1996/1997 (`10.1117/12.240907`, `10.1117/12.275977`); Cobb 1998 |
| `mbopc_intensity` | Intensity MBOPC | Direct intensity-slope shift $\Delta s_i = -\alpha (I - I_{\text{th}})/\max(|\partial I/\partial n|, g_{\min})$ | Yu & Pan, *ICCAD*, 2007 (`10.1109/ICCAD.2007.4397371`) |
| `ilt_pixel` | Continuous Pixel ILT | Sigmoid mask relaxation + differentiable resist + $L_2$ + TV + binarization via Rust SOCS adjoint | Poonawala & Milanfar, *IEEE TIP*, 2007 (`10.1109/TIP.2006.891332`) |
| `ilt_mosaic` | Process-Window ILT | Joint nominal + multi-corner PVBand optimization (ICCAD-2013 metrics) | Gao et al., *DAC*, 2014 (`10.1145/2593069.2593163`); Banerjee et al., *ICCAD*, 2013 (`10.1109/ICCAD.2013.6691131`) |
| `ilt_levelset` | Level-Set ILT | Signed Distance Function (SDF) evolution with curvature regularization & Godunov reinitialization | Shen, Wong & Lam, *Optics Express*, 2009 (`10.1364/OE.17.023690`); Shen et al., 2011 (`10.1364/OE.19.005511`) |

---

## 4. Phased Implementation Plan & Verification Gates

| Phase | Milestone | Key Deliverables | Verification Gate |
| --- | --- | --- | --- |
| **Phase 1** | Workspace & Toolchain Bootstrap | Rust 2024 Cargo workspace (`nanoopc-core`, `nanoopc-py`, `nanoopc-gui`), Maturin `pyproject.toml`, formal `citation.rs` bibliography, preserve Apache-2.0 SKY130 assets | `cargo check --workspace` |
| **Phase 2** | OASIS/GDSII I/O, Segmentation & MEPs | `layouttk` integer-DBU load/save/ROI/export, corner-aware edge fragmentation (`SegmentationPoint`, `EdgeSegment`, `MepSite`), MRC checks, parallel scanline rasterizer, Marching Squares contour vectorizer | Rust unit tests + `layouttk inventory` round-trip |
| **Phase 3** | Hopkins/SOCS Optical & Resist Engine | Multi-threaded `rustfft` 2D FFT, dual-space exact TCC → SOCS eigen-decomposition, exact analytical adjoint (VJP), Abbe & Gaussian models, CTR/Sigmoid/VTR resist, multi-corner PVBand metrology | Parseval $< 10^{-12}$, SOCS vs Abbe $< 10^{-9}$, Adjoint vs FD $< 10^{-7}$ |
| **Phase 4** | Six Peer-Reviewed OPC & ILT Solvers | Clean-room `rule_opc`, `mbopc_epe`, `mbopc_intensity`, `ilt_pixel`, `ilt_mosaic`, `ilt_levelset` with progress/cancellation callbacks & formal citations | All 6 solvers measurably improve printability and round-trip to OASIS |
| **Phase 5** | PyO3 SDK, Agent CLI, MCP & Skill | `nanoopc._core` PyO3/NumPy extension, `.pyi` stubs, `layouttk`/PyTorch adapters, `@register_solver` Python plugin API, CLI-Anything JSON/REPL/batch CLI, `nanoopc-mcp` stdio server, `skills/nanoopc/SKILL.md` | `pytest -v` (core, 6 solvers, custom Python solver, CLI, REPL, batch, MCP) |
| **Phase 6** | Pure-Rust Cross-Platform Native GUI | `crates/nanoopc-gui` (`eframe`/`egui` + `rfd`) with interactive physical-nm viewport, OASIS/Context/SegPts/MEPs/EPE/Aerial/PVBand overlays, click-to-zoom inspector tables, live source preview, convergence & SOCS charts, Paper Citation Cards, native OASIS export | `cargo test -p nanoopc-gui --release`, `cargo build --release -p nanoopc-gui`, `cargo clippy --workspace --all-targets -- -D warnings` |
| **Phase 7** | Open-Source Benchmarks, Bilingual Docs & QA | 6 canonical OASIS layouts + SKY130 OASIS/GDS cells, benchmark & custom-solver scripts, complete EN + ZH-CN documentation, `docs/REFERENCES.md` + `docs/references.bib`, `THIRD_PARTY_NOTICES.md` | Full Rust + Clippy + Ruff + Pytest verification passes with zero warnings |
| **Tiled OPC** | Partitioning and boundary healing | [Parallel OPC for one selected layout cell](../TILING.md), with optical overlap and verified repairs | OASIS/GDSII round trip plus seam metrology |

---

## 5. Future Extensions Roadmap

- **Curvilinear & Differentiable Edge OPC (`diffopc`)**: Differentiable edge rasterization with MRC-aware polygon gradients (Chen et al., ICCAD 2024).
- **Sub-Resolution Assist Feature (SRAF) Placement**: Model-based interference-map SRAF generation for edge-based MBOPC.
- **Larger-die scaling**. Stream layout geometry by region and measure performance and seam quality on full-chip data.
- **External Open-Source Kernel Adapters**: Direct import of community SOCS kernel bundles (OpenILT / LithoBench format).
