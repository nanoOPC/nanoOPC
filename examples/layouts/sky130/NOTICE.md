# SKY130 Standard Cell Sample Attribution & Modification Notice

The layout files in this directory are derived from the open-source **SkyWater SKY130 PDK** standard cell library (`sky130_fd_sc_hd`), licensed under the **Apache License, Version 2.0** (see [LICENSE-APACHE-2.0.txt](LICENSE-APACHE-2.0.txt)).

- **Upstream Copyright**: Google LLC / SkyWater Technology Foundry (see pinned commit & SHA-256 provenance in [inv_1.SOURCE.json](inv_1.SOURCE.json) and [fah_1.SOURCE.json](fah_1.SOURCE.json)).
- **Unmodified Files**:
  - `sky130_fd_sc_hd__inv_1.gds`
  - `sky130_fd_sc_hd__fah_1.gds`
- **Derivative Files & Statement of Modifications (Apache-2.0 §4(b))**:
  - `sky130_fd_sc_hd__inv_1.oas`
  - `sky130_fd_sc_hd__fah_1.oas`
  - *Modification*: Converted from the corresponding unmodified `.gds` files to OASIS format using `layouttk extract` on the geometry shape layers, omitting GDSII-specific text presentation records that have no exact lossless representation in OASIS. All polygon geometry and integer database units (1 nm DBU) are preserved faithfully.
- **Scope Disclaimer**: No foundry-calibrated optical or resist models are included; all optical simulations run on these layouts in `nanoOPC` use transparent, educational textbook parameters only.
