# vProt-FreeBindCraft

Unified `vprot` hub launcher for **[FreeBindCraft](https://github.com/cytokineking/FreeBindCraft)**, an actively maintained PyRosetta-free accelerated fork of Martin Pacesa's [BindCraft](https://github.com/martinpacesa/BindCraft) created and maintained by **Aaron Ring / [Ariax Bio, LLC](https://www.ariax.bio)** (`cytokineking`) for NVIDIA CUDA GPUs and Apple Silicon Metal (`tmol`, GPU OpenMM `FASPR + omm-cuda`, empirical early exit, ipSAE ranking, and optional Mol-1 co-folding).

`vProt` links `third_party/FreeBindCraft` strictly as an **unmodified git submodule** (zero vendoring) and provides an Apache-2.0 hub launcher that forwards shared AlphaFold 2 weights (`weights/alphafold/`), target/filter/advanced configs, and CLI options directly to the upstream CLI.

!!! note "Upstream Attribution & License"
    `third_party/FreeBindCraft` is governed by the **[Ariax Bio Source-Available License 1.0](https://github.com/cytokineking/FreeBindCraft/blob/master/LICENSE)** (`LicenseRef-AriaxBio-SAL-1.0`) for Ariax Bio's contributions (with upstream BindCraft components under MIT). It is free for academic research, internal commercial R&D and production, and internally operated contracted design work, with no PyRosetta license required; offering third-party hosted/SaaS execution requires a commercial license (`licensing@ariax.bio`). Accordingly, `vprot-freebindcraft` is integrated as a local CLI / `vprot run` engine only and is **not** exposed via `vprot serve`. See [Model Weights & Licenses](../licensing.md).

## 1. Initialize Submodule & Environment

```bash
# Fetch the unmodified upstream FreeBindCraft submodule
git submodule update --init third_party/FreeBindCraft

# Follow upstream Linux (Conda) or Apple Silicon setup inside third_party/FreeBindCraft
# (e.g. bash install_bindcraft.sh --no-pyrosetta)
# Point vProt to a dedicated interpreter if desired:
# export VPROT_FREEBINDCRAFT_PYTHON=/path/to/BindCraft/bin/python

# Share AlphaFold 2 parameters across all vProt engines (CC BY 4.0)
vprot weights setup --engine vprot-freebindcraft
```

## 2. Verify & Run

```bash
# Check submodule & weight readiness
vprot engines

# Dry-run via Unified Hub (prints resolved upstream command & shared AF2 weights)
vprot run --engine vprot-freebindcraft \
  --settings third_party/FreeBindCraft/settings_target/ubiquitin_apple_small.json \
  --advanced third_party/FreeBindCraft/settings_advanced/apple_silicon_ubiquitin_small.json \
  --backend tmol --max-attempts 1 --early-exit safe \
  --out-dir out_freebindcraft --dry-run

# Live campaign via Unified Hub (writes normalized out_freebindcraft/vprot_run.json)
vprot run --engine vprot-freebindcraft \
  --settings third_party/FreeBindCraft/settings_target/ubiquitin_apple_small.json \
  --backend tmol --max-attempts 1 \
  --out-dir out_freebindcraft

# Direct passthrough to upstream FreeBindCraft CLI
vprot freebindcraft --backend openmm --no-pyrosetta \
  --settings settings_target/PDL1.json --early-exit safe
```

For full documentation of PyRosetta-free scoring backends (`tmol`, GPU `openmm`), empirical early exit, ipSAE ranking, Mol-1 validation (`--mol1`), and benchmarks, see the upstream **[FreeBindCraft repository](https://github.com/cytokineking/FreeBindCraft)**.
