# vProt-TurboCraft2

Unified `vprot` hub launcher for **[TurboCraft2](https://github.com/cytokineking/TurboCraft2)**, an actively maintained NVIDIA CUDA (12/13) and Apple Silicon Metal accelerated fork of [BindCraft2](https://github.com/PacesaLab/BindCraft2) created and maintained by **Aaron Ring / [Ariax Bio, LLC](https://www.ariax.bio)** (`cytokineking`), building on the BindCraft2 methodology from **Pacesa Lab / University of Zurich**.

`vProt` links `third_party/TurboCraft2` strictly as an **unmodified git submodule** (zero vendoring) and provides an Apache-2.0 hub launcher that forwards shared AlphaFold 2 weights (`weights/alphafold/`) and campaign overrides directly to the upstream CLI.

!!! note "Upstream Attribution & License"
    `third_party/TurboCraft2` is governed by the **[Ariax Bio Source-Available License 1.0](https://github.com/cytokineking/TurboCraft2/blob/main/LICENSE)** (`LicenseRef-AriaxBio-SAL-1.0`) for Ariax Bio's additions/modifications and the **[BindCraft2 Source-Available License](https://github.com/cytokineking/TurboCraft2/blob/main/LICENSES/BindCraft2-SAL.txt)** for upstream BindCraft2 code. Both are free for academic research and internal commercial R&D on infrastructure you control, and restrict third-party hosted/SaaS execution without a commercial license (`licensing@ariax.bio` / UZH). Accordingly, `vprot-turbocraft2` is integrated as a local CLI / `vprot run` engine only and is **not** exposed via `vprot serve`. See [Model Weights & Licenses](../licensing.md).

## 1. Initialize Submodule & Environment

```bash
# Fetch the unmodified upstream TurboCraft2 submodule
git submodule update --init third_party/TurboCraft2

# Set up TurboCraft2's dedicated environment (auto-detects CUDA 12/13 or Apple Silicon Metal)
(cd third_party/TurboCraft2 && bash install.sh --no-weights)

# Share AlphaFold 2 parameters across all vProt engines (CC BY 4.0)
vprot weights setup --engine vprot-turbocraft2
```

When `third_party/TurboCraft2/.venv/bin/python` is present (or `VPROT_TURBOCRAFT2_PYTHON` is set), `vprot` automatically dispatches to it while forwarding `BINDCRAFT_AF2_PARAMS` and `BINDCRAFT_WEIGHTS` from `weights/alphafold/`.

## 2. Verify & Run

```bash
# Check submodule & weight readiness
vprot engines

# Dry-run via Unified Hub (prints resolved upstream command & environment)
vprot run --engine vprot-turbocraft2 \
  --settings third_party/TurboCraft2/examples/pdl1.json \
  --modality VHH --early-exit safe --num-designs 4 \
  --out-dir out_turbocraft2 --dry-run

# Live campaign via Unified Hub (writes normalized out_turbocraft2/vprot_run.json)
vprot run --engine vprot-turbocraft2 \
  --settings third_party/TurboCraft2/examples/pdl1.json \
  --modality VHH --early-exit safe --num-designs 4 \
  --out-dir out_turbocraft2

# Direct passthrough to upstream TurboCraft2 CLI (e.g. warmup, mol1-rank, filter)
vprot turbocraft2 design examples/pdl1.json --modality VHH --set 'project_folder=results/pdl1_vhh'
vprot turbocraft2 warmup examples/pdl1.json
```

For full documentation of modalities, empirical early exit (`safe` / `balanced` / `shadow` / `off`), Mol-1 orthogonal co-folding (`--mol1`), and benchmarks, see the upstream **[TurboCraft2 repository](https://github.com/cytokineking/TurboCraft2)**.
