"""Unified vProt Hub: single Python & CLI interface across all native GPU design engines.

Supported engines (strict `vprot-*` identifiers):
  - ``vprot-rfantibody``:     Zero-DGL resident 3-stage RFdiffusion_Ab -> ProteinMPNN -> RF2_Ab
  - ``vprot-boltzgen``:       Resident BoltzGen-1 batched EDM -> BoltzIF -> optional Boltz-2 refolding
  - ``vprot-bindcraft2``:     Differentiable AF2-Multimer/PTM hallucination + resident cf-af2 refolding
  - ``vprot-turbocraft2``:    Unmodified TurboCraft2 submodule (Ariax Bio / Pacesa Lab BindCraft2 fork; CLI-only)
  - ``vprot-freebindcraft``:  Unmodified FreeBindCraft submodule (Ariax Bio PyRosetta-free BindCraft fork; CLI-only)
  - ``vprot-germinal``:       PyRosetta-free single-target antibody hallucination + AbMPNN + vprot-relax
  - ``vprot-germinal-multi``: PyRosetta-free simultaneous K-target antibody co-optimization

All engines default to ``precision="fast"`` (Tensor-Core / MPS accelerated) and support
``precision="exact"`` (strict IEEE FP32).
"""

from __future__ import annotations

import csv
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from vprot.design.boltzgen.runner import find_colabfold_cuda_binary
from vprot.design.freebindcraft.runner import probe_freebindcraft, run_freebindcraft
from vprot.design.rfantibody.runner import find_native_binary
from vprot.design.turbocraft2.runner import probe_turbocraft2, run_turbocraft2

ENGINE_ALIASES: dict[str, str] = {
    "vprot-rfantibody": "vprot-rfantibody",
    "vprot-boltzgen": "vprot-boltzgen",
    "vprot-bindcraft2": "vprot-bindcraft2",
    "vprot-turbocraft2": "vprot-turbocraft2",
    "vprot-freebindcraft": "vprot-freebindcraft",
    "vprot-germinal": "vprot-germinal",
    "vprot-germinal-multi": "vprot-germinal-multi",
}


@dataclass(frozen=True)
class EngineSpec:
    """Metadata and readiness descriptor for a registered cuDesign engine."""

    name: str
    aliases: tuple[str, ...]
    description: str
    modalities: tuple[str, ...]
    precision_modes: tuple[str, ...] = ("fast", "exact")
    runner: Callable[..., "DesignResult"] | None = field(default=None, repr=False, compare=False)
    readiness_fn: Callable[[Path | None], dict[str, Any]] | None = field(default=None, repr=False, compare=False)


@dataclass
class DesignResult:
    """Normalized return value across every cuDesign engine."""

    engine: str
    out_dir: Path
    precision: str
    exit_code: int
    elapsed_sec: float
    command: list[str] = field(default_factory=list)
    dry_run: bool = False
    artifacts: dict[str, str] = field(default_factory=dict)
    candidates: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["out_dir"] = str(self.out_dir)
        return data

    def write_summary(self, path: Path | None = None) -> Path:
        target = path or (self.out_dir / "vprot_run.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        return target


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _candidate_weight_roots(weights_dir: Path | str | None = None) -> list[Path]:
    roots: list[Path] = []
    if weights_dir is not None:
        roots.append(Path(weights_dir))
    for env_key in ("VPROT_WEIGHTS_DIR", "VPROT_CACHE_DIR", "CUDESIGN_WEIGHTS_DIR", "CUDESIGN_CACHE_DIR", "BINDCRAFT_WEIGHTS"):
        val = os.environ.get(env_key)
        if val:
            roots.append(Path(val))
    roots.append(_repo_root() / "weights")
    roots.append(Path.cwd() / "weights")
    # Deduplicate preserving order
    unique: list[Path] = []
    seen: set[str] = set()
    for r in roots:
        key = str(r)
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique


def resolve_weight_path(
    explicit: Path | str | None,
    rel_candidates: tuple[str, ...],
    *,
    weights_dir: Path | str | None = None,
    label: str,
    expect_dir: bool = False,
    required: bool = True,
    hint: str = "",
) -> Path | None:
    """Resolve an explicit weight path or auto-discover it under known weights directories."""
    if explicit is not None:
        p = Path(explicit)
        exists = p.is_dir() if expect_dir else p.is_file()
        if required and not exists:
            raise FileNotFoundError(f"{label} not found at explicit path: {p}")
        return p

    for root in _candidate_weight_roots(weights_dir):
        for rel in rel_candidates:
            cand = root / rel
            if expect_dir and cand.is_dir():
                return cand
            if not expect_dir and cand.is_file():
                return cand

    if not required:
        return None

    searched = ", ".join(str(r / rel_candidates[0]) for r in _candidate_weight_roots(weights_dir)[:3])
    msg = f"{label} not found (searched: {searched})."
    if hint:
        msg += f" {hint}"
    raise FileNotFoundError(msg)


def normalize_engine_name(engine: str) -> str:
    key = engine.strip().lower()
    if key in ENGINE_ALIASES:
        return ENGINE_ALIASES[key]
    if key in _ENGINE_REGISTRY:
        return key
    available = ", ".join(sorted(_ENGINE_REGISTRY.keys()))
    raise ValueError(f"Unknown engine '{engine}'. Available engines: {available}")


def normalize_precision(precision: str) -> str:
    val = precision.strip().lower()
    if val not in ("fast", "exact"):
        raise ValueError(f"precision must be 'fast' or 'exact', got '{precision}'")
    return val


def parse_quiver_scores(quiver_path: Path) -> list[dict[str, Any]]:
    """Parse QV_TAG / QV_SCORE metadata records from an RFantibody Quiver (.qv) file."""
    if not quiver_path.is_file():
        return []
    candidates: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    with quiver_path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if line.startswith("QV_TAG "):
                if cur is not None:
                    candidates.append(cur)
                tag = line[len("QV_TAG ") :].strip()
                cur = {"design_id": tag, "scores": {}}
            elif line.startswith("QV_SCORE ") and cur is not None:
                payload = line[len("QV_SCORE ") :].strip()
                # Formats supported: "tag key=val|key2=val2" or "key=val key2=val2"
                parts = payload.split(None, 1)
                score_str = parts[1] if (len(parts) == 2 and "=" not in parts[0]) else payload
                for token in score_str.replace("|", " ").split():
                    if "=" not in token:
                        continue
                    k, v = token.split("=", 1)
                    try:
                        cur["scores"][k] = float(v)
                    except ValueError:
                        cur["scores"][k] = v
    if cur is not None:
        candidates.append(cur)

    def _sort_key(rec: dict[str, Any]) -> tuple[float, float]:
        sc = rec.get("scores", {})
        plddt = sc.get("RF2_pLDDT", sc.get("rf2_plddt", sc.get("rfdiff_pLDDT", -1.0)))
        ipae = sc.get("i_pAE", sc.get("i_pae", 1e9))
        return (
            float(plddt) if isinstance(plddt, (int, float)) else -1.0,
            -float(ipae) if isinstance(ipae, (int, float)) else -1e9,
        )

    candidates.sort(key=_sort_key, reverse=True)
    return candidates


def _parse_bindcraft2_candidates(out_dir: Path) -> list[dict[str, Any]]:
    """Extract ranked candidate rows from BindCraft2 CSV outputs if present."""
    for rel in ("final_design_stats.csv", "trajectory_stats.csv", "mpnn_design_stats.csv"):
        csv_path = out_dir / rel
        if not csv_path.is_file():
            continue
        rows: list[dict[str, Any]] = []
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader):
                design_id = row.get("Design") or row.get("design") or f"design_{idx:04d}"
                scores: dict[str, Any] = {}
                for k, v in row.items():
                    if k in ("Design", "design", "Sequence", "sequence") or v is None or v == "":
                        continue
                    try:
                        scores[k] = float(v)
                    except ValueError:
                        scores[k] = v
                rows.append(
                    {
                        "design_id": design_id,
                        "sequence": row.get("Sequence") or row.get("sequence") or "",
                        "scores": scores,
                        "source_csv": rel,
                    }
                )
        if rows:
            return rows
    return []


# ---------------------------------------------------------------------------
# Engine Adapters
# ---------------------------------------------------------------------------


def _run_rfantibody(
    *,
    out_dir: Path,
    precision: str,
    weights_dir: Path | None,
    dry_run: bool,
    target: Path | str | None = None,
    framework: Path | str | None = None,
    design_loops: str | None = None,
    hotspots: str | None = None,
    forced_lengths: str | None = None,
    init_dir: Path | str | None = None,
    template_pdb: Path | str | None = None,
    L: int | None = None,
    rfdiff_weights: Path | str | None = None,
    mpnn_weights: Path | str | None = None,
    rf2_weights: Path | str | None = None,
    out_quiver: Path | str | None = None,
    num_designs: int = 1,
    seqs_per_design: int = 2,
    steps: int = 50,
    recycles: int = 10,
    temp: float = 0.1,
    seed: int = 42,
    use_cuda_graph: bool = True,
    extra_args: list[str] | None = None,
    **unknown: Any,
) -> DesignResult:
    if unknown:
        raise ValueError(f"Unsupported rfantibody options: {', '.join(sorted(unknown.keys()))}")

    native_mode = target is not None and framework is not None and bool(design_loops)
    legacy_mode = init_dir is not None and template_pdb is not None and L is not None
    if not native_mode and not legacy_mode:
        raise ValueError(
            "RFantibody requires --target, --framework, and --design-loops "
            "(or legacy --init-dir, --template-pdb, and --L)."
        )
    if num_designs < 1:
        raise ValueError(f"num_designs must be >= 1, got {num_designs}")
    if seqs_per_design < 1:
        raise ValueError(f"seqs_per_design must be >= 1, got {seqs_per_design}")
    if steps < 15 or steps > 200:
        raise ValueError(f"steps (--T) for RFantibody must be in [15, 200], got {steps}")
    if recycles < 0:
        raise ValueError(f"recycles must be >= 0, got {recycles}")

    rfab_bin = find_native_binary("vprot-rfab")
    if rfab_bin is None and not dry_run:
        raise FileNotFoundError(
            "Native binary 'vprot-rfab' not found. Build with `cmake -S . -B build && cmake --build build -j`."
        )
    rfab_bin_str = str(rfab_bin) if rfab_bin is not None else "vprot-rfab"

    w_rfdiff = resolve_weight_path(
        rfdiff_weights,
        ("rfantibody/rfdiffusion_ab.cudw", "rfdiffusion_ab.cudw"),
        weights_dir=weights_dir,
        label="RFdiffusion_Ab weights",
        required=not dry_run,
        hint="Pack with `python vprot/design/rfantibody/pack_weights.py --ckpt weights/rfantibody/RFdiffusion_Ab.pt --out weights/rfantibody/rfdiffusion_ab.cudw`.",
    )
    w_mpnn = resolve_weight_path(
        mpnn_weights,
        ("rfantibody/proteinmpnn_v48_020.cudw", "proteinmpnn_v48_020.cudw"),
        weights_dir=weights_dir,
        label="ProteinMPNN weights",
        required=not dry_run,
        hint="Pack with `python vprot/design/mpnn/pack_weights.py --ckpt weights/rfantibody/ProteinMPNN_v48_noise_0.2.pt --out weights/rfantibody/proteinmpnn_v48_020.cudw`.",
    )
    w_rf2 = resolve_weight_path(
        rf2_weights,
        ("rfantibody/rf2_ab.cudw", "rf2_ab.cudw"),
        weights_dir=weights_dir,
        label="RF2_Ab weights",
        required=not dry_run,
        hint="Pack with `python vprot/design/rfantibody/pack_weights.py --ckpt weights/rfantibody/RF2_ab.pt --out weights/rfantibody/rf2_ab.cudw`.",
    )

    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
    qv_path = Path(out_quiver) if out_quiver is not None else (out_dir / "designs.qv")

    cmd: list[str] = [
        rfab_bin_str,
        "run-all",
        "--rfdiff-weights",
        str(w_rfdiff or "weights/rfantibody/rfdiffusion_ab.cudw"),
        "--mpnn-weights",
        str(w_mpnn or "weights/rfantibody/proteinmpnn_v48_020.cudw"),
        "--rf2-weights",
        str(w_rf2 or "weights/rfantibody/rf2_ab.cudw"),
    ]
    if native_mode:
        cmd.extend(["--target", str(target), "--framework", str(framework), "--design-loops", str(design_loops)])
        if hotspots:
            cmd.extend(["--hotspots", str(hotspots)])
        if forced_lengths:
            cmd.extend(["--forced-lengths", str(forced_lengths)])
    else:
        cmd.extend(["--init-dir", str(init_dir), "--template-pdb", str(template_pdb), "--L", str(L)])

    cmd.extend(
        [
            "--out-quiver",
            str(qv_path),
            "--num-designs",
            str(num_designs),
            "--T",
            str(steps),
            "--seqs-per-design",
            str(seqs_per_design),
            "--recycles",
            str(recycles),
            "--temp",
            str(temp),
            "--seed",
            str(seed),
            "--fast" if precision == "fast" else "--exact",
        ]
    )
    if not use_cuda_graph:
        cmd.append("--no-cuda-graph")
    if extra_args:
        cmd.extend(extra_args)

    t0 = time.perf_counter()
    if dry_run:
        return DesignResult(
            engine="vprot-rfantibody",
            out_dir=out_dir,
            precision=precision,
            exit_code=0,
            elapsed_sec=0.0,
            command=cmd,
            dry_run=True,
            artifacts={"quiver": str(qv_path)},
        )

    from vprot.runtime import native_library_env

    proc = subprocess.run(cmd, check=True, env=native_library_env())
    elapsed = time.perf_counter() - t0
    candidates = parse_quiver_scores(qv_path)
    res = DesignResult(
        engine="vprot-rfantibody",
        out_dir=out_dir,
        precision=precision,
        exit_code=int(proc.returncode),
        elapsed_sec=elapsed,
        command=cmd,
        artifacts={"quiver": str(qv_path)},
        candidates=candidates,
        metadata={"num_designs": num_designs, "seqs_per_design": seqs_per_design, "T": steps, "recycles": recycles},
    )
    res.write_summary()
    return res


def _run_boltzgen(
    *,
    out_dir: Path,
    precision: str,
    weights_dir: Path | None,
    dry_run: bool,
    fixture: Path | str | None = None,
    yaml_path: Path | str | None = None,
    mols_dir: Path | str | None = None,
    weights: Path | str | None = None,
    if_weights: Path | str | None = None,
    M: int | None = None,
    N: int | None = None,
    S_msa: int | None = None,
    recycles: int = 3,
    steps: int = 500,
    num_designs: int = 4,
    batch_size: int = 4,
    seqs_per_design: int = 4,
    temp: float = 0.1,
    greedy: bool = False,
    seed: int = 42,
    refold: bool = False,
    boltz2_weights: Path | str | None = None,
    refold_seeds: list[int] | None = None,
    extra_args: list[str] | None = None,
    **unknown: Any,
) -> DesignResult:
    if unknown:
        raise ValueError(f"Unsupported boltzgen options: {', '.join(sorted(unknown.keys()))}")
    if extra_args:
        raise ValueError(f"BoltzGen unified run does not accept raw extra_args ({extra_args}); pass named options or use `vprot boltzgen design`.")
    if fixture is None and yaml_path is None:
        raise ValueError("BoltzGen requires either --fixture <dir> or --yaml <design.yaml>.")
    if fixture is not None and yaml_path is not None:
        raise ValueError("Provide either --fixture or --yaml for BoltzGen, not both.")

    w_bg = resolve_weight_path(
        weights,
        ("boltzgen/boltzgen1_diverse.cudw", "boltzgen1_diverse.cudw"),
        weights_dir=weights_dir,
        label="BoltzGen-1 weights",
        required=not dry_run,
        hint="Pack with `python vprot/design/boltzgen/pack_weights.py --ckpt weights/boltzgen/boltzgen1_diverse.ckpt --out weights/boltzgen/boltzgen1_diverse.cudw`.",
    )
    w_if = resolve_weight_path(
        if_weights,
        ("boltzgen/boltzgen1_ifold.cudw", "boltzgen1_ifold.cudw"),
        weights_dir=weights_dir,
        label="BoltzIF weights",
        required=not dry_run,
        hint="Pack with `python vprot/design/boltzgen/pack_weights.py --ckpt weights/boltzgen/boltzgen1_ifold.ckpt --out weights/boltzgen/boltzgen1_ifold.cudw`.",
    )
    w_b2: Path | None = None
    if refold:
        w_b2 = resolve_weight_path(
            boltz2_weights,
            ("boltz2", "boltzgen/boltz2"),
            weights_dir=weights_dir,
            label="Boltz-2 weights directory",
            expect_dir=True,
            required=not dry_run,
            hint="Pass --boltz2-weights <dir> containing Boltz-2 checkpoints for cf-af3.",
        )

    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "vprot.design.boltzgen.pipeline",
        "--weights",
        str(w_bg or "weights/boltzgen/boltzgen1_diverse.cudw"),
        "--if-weights",
        str(w_if or "weights/boltzgen/boltzgen1_ifold.cudw"),
        "--out-dir",
        str(out_dir),
    ]
    if fixture is not None:
        cmd.extend(["--fixture", str(fixture)])
    else:
        cmd.extend(["--yaml", str(yaml_path)])
        if mols_dir is not None:
            cmd.extend(["--mols-dir", str(mols_dir)])
    if M is not None:
        cmd.extend(["--M", str(M)])
    if N is not None:
        cmd.extend(["--N", str(N)])
    if S_msa is not None:
        cmd.extend(["--S", str(S_msa)])
    cmd.extend(
        [
            "--recycles",
            str(recycles),
            "--steps",
            str(steps),
            "--num-designs",
            str(num_designs),
            "--batch-size",
            str(batch_size),
            "--seqs-per-design",
            str(seqs_per_design),
            "--temp",
            str(temp),
            "--seed",
            str(seed),
            "--fast" if precision == "fast" else "--exact",
        ]
    )
    if greedy:
        cmd.append("--greedy")
    if refold:
        cmd.append("--refold")
        if w_b2 is not None:
            cmd.extend(["--boltz2-weights", str(w_b2)])
        if refold_seeds:
            cmd.append("--refold-seeds")
            cmd.extend(str(s) for s in refold_seeds)

    if dry_run:
        return DesignResult(
            engine="vprot-boltzgen",
            out_dir=out_dir,
            precision=precision,
            exit_code=0,
            elapsed_sec=0.0,
            command=cmd,
            dry_run=True,
            artifacts={"ranked_designs": str(out_dir / "ranked_designs.json")},
        )

    from vprot.design.boltzgen.pipeline import run_boltzgen_pipeline

    t0 = time.perf_counter()
    assert w_bg is not None and w_if is not None
    manifest = run_boltzgen_pipeline(
        weights=w_bg,
        if_weights=w_if,
        out_dir=out_dir,
        fixture_dir=Path(fixture) if fixture is not None else None,
        yaml_path=Path(yaml_path) if yaml_path is not None else None,
        mols_dir=Path(mols_dir) if mols_dir is not None else None,
        M=M,
        N=N,
        S_msa=S_msa,
        recycles=recycles,
        steps=steps,
        num_designs=num_designs,
        batch_size=batch_size,
        seqs_per_design=seqs_per_design,
        temp=temp,
        greedy=greedy,
        seed=seed,
        fast_mode=(precision == "fast"),
        refold=refold,
        boltz2_weights=w_b2,
        refold_seeds=refold_seeds,
    )
    elapsed = time.perf_counter() - t0
    res = DesignResult(
        engine="vprot-boltzgen",
        out_dir=out_dir,
        precision=precision,
        exit_code=0,
        elapsed_sec=elapsed,
        command=cmd,
        artifacts={
            "designs": str(out_dir / "designs.json"),
            "ranked_designs": str(out_dir / "ranked_designs.json"),
        },
        candidates=list(manifest.get("candidates", [])),
        metadata={
            "mode": manifest.get("mode"),
            "timing_ms": manifest.get("timing_ms", {}),
            "gpu_used_mib": manifest.get("gpu_used_mib"),
        },
    )
    res.write_summary()
    return res


def _run_bindcraft2(
    *,
    out_dir: Path,
    precision: str,
    weights_dir: Path | None,
    dry_run: bool,
    settings: Path | str | None = None,
    num_designs: int | None = None,
    seed: int | None = None,
    extra_args: list[str] | None = None,
    **unknown: Any,
) -> DesignResult:
    if unknown:
        raise ValueError(f"Unsupported bindcraft2 options: {', '.join(sorted(unknown.keys()))}")
    if settings is None:
        raise ValueError("BindCraft2 requires --settings <campaign.json>.")

    settings_path = Path(settings)
    if not dry_run and not settings_path.is_file():
        raise FileNotFoundError(f"BindCraft2 settings JSON not found: {settings_path}")

    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
    effective_settings = settings_path

    # Apply unified overrides (out_dir, num_designs, seed) into a materialized copy under out_dir
    if settings_path.is_file():
        cfg = json.loads(settings_path.read_text())
        cfg["design_path"] = str(out_dir)
        if num_designs is not None:
            cfg["number_of_final_designs"] = int(num_designs)
        if seed is not None:
            cfg["seed"] = int(seed)
        effective_settings = out_dir / "effective_settings.json"
        if not dry_run:
            effective_settings.write_text(json.dumps(cfg, indent=2) + "\n")

    af2_weights = resolve_weight_path(
        None,
        ("alphafold",),
        weights_dir=weights_dir,
        label="AlphaFold2 weights directory",
        expect_dir=True,
        required=False,
    )

    bc2_argv = ["run", "--settings", str(effective_settings), *(extra_args or [])]
    cmd = ["bc2-cuda", *bc2_argv]
    env_overrides: dict[str, str] = {
        "BC2_CUDA_BF16": "1" if precision == "fast" else "0",
    }
    if af2_weights is not None:
        env_overrides["BINDCRAFT_WEIGHTS"] = str(af2_weights.parent)

    if dry_run:
        return DesignResult(
            engine="vprot-bindcraft2",
            out_dir=out_dir,
            precision=precision,
            exit_code=0,
            elapsed_sec=0.0,
            command=cmd,
            dry_run=True,
            artifacts={"settings": str(effective_settings)},
            metadata={"env": env_overrides},
        )

    try:
        from vprot.design.bindcraft2 import cli as bc2_cli
    except ImportError as exc:
        raise ImportError(
            f"bc2_cuda is not installed in this Python environment ({exc}). "
            "Install with `pip install -e third_party/BindCraft2 -e '.[cuda12,dev]'`."
        ) from exc

    t0 = time.perf_counter()
    prev_env = {k: os.environ.get(k) for k in env_overrides}
    try:
        os.environ.update(env_overrides)
        rc = int(bc2_cli.main(bc2_argv) or 0)
    finally:
        for k, prev in prev_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev
    elapsed = time.perf_counter() - t0

    if rc != 0:
        raise RuntimeError(f"BindCraft2 exited with non-zero status {rc}")

    candidates = _parse_bindcraft2_candidates(out_dir)
    res = DesignResult(
        engine="vprot-bindcraft2",
        out_dir=out_dir,
        precision=precision,
        exit_code=rc,
        elapsed_sec=elapsed,
        command=cmd,
        artifacts={"settings": str(effective_settings)},
        candidates=candidates,
        metadata={"env": env_overrides},
    )
    res.write_summary()
    return res


def _run_germinal_common(
    *,
    engine_name: str,
    require_multi: bool,
    out_dir: Path,
    precision: str,
    weights_dir: Path | None,
    dry_run: bool,
    target: Path | str | None = None,
    targets: list[Path | str] | tuple[Path | str, ...] | None = None,
    framework: Path | str | None = None,
    target_chain: str = "A",
    framework_chain: str | None = None,
    binder_chain: str = "B",
    hotspots: str | list[str] | None = None,
    preset: str | None = None,
    cdr_lengths: list[int] | None = None,
    fw_lengths: list[int] | None = None,
    cdr_positions: list[int] | None = None,
    num_designs: int = 2,
    seqs_per_design: int | None = None,
    max_mpnn_sequences: int | None = None,
    logits_steps: int | None = None,
    softmax_steps: int | None = None,
    search_steps: int | None = None,
    recycles: int | None = None,
    temp: float | None = None,
    seed: int = 42,
    ablm_model: str | None = None,
    grad_merge_method: str | None = None,
    multi_grad_merge_method: str | None = None,
    refold_backend: str = "af2",
    boltz2_weights: Path | str | None = None,
    af2_weights: Path | str | None = None,
    abmpnn_weights: Path | str | None = None,
    relax: bool = True,
    n_relax: int = 1,
    compute_amber_dE: bool = False,
    extra_args: list[str] | None = None,
    **unknown: Any,
) -> DesignResult:
    if unknown:
        raise ValueError(f"Unsupported {engine_name} options: {', '.join(sorted(unknown.keys()))}")
    if extra_args:
        raise ValueError(f"{engine_name} does not accept raw extra_args: {extra_args}")

    target_list: list[Path] = []
    if targets:
        target_list.extend(Path(t) for t in targets)
    elif target is not None:
        if isinstance(target, str) and "," in target:
            target_list.extend(Path(t.strip()) for t in target.split(",") if t.strip())
        else:
            target_list.append(Path(target))

    if not target_list:
        raise ValueError(f"{engine_name} requires --target <pdb> (or --targets <p0> <p1> ...).")
    if require_multi and len(target_list) < 2:
        raise ValueError("germinal-multi requires at least 2 target PDBs via --targets (or comma-separated --target).")
    if framework is None:
        raise ValueError(f"{engine_name} requires --framework <antibody.pdb>.")

    eff_preset = preset or ("scfv" if require_multi else "vhh")
    w_af2 = resolve_weight_path(
        af2_weights,
        ("alphafold",),
        weights_dir=weights_dir,
        label="AlphaFold2 weights directory",
        expect_dir=True,
        required=not dry_run,
        hint="Place AF2-Multimer params_model_*_multimer_v3.npz under weights/alphafold/ or pass --af2-weights.",
    )
    w_abmpnn = resolve_weight_path(
        abmpnn_weights,
        ("germinal/abmpnn.cudw", "abmpnn.cudw", "rfantibody/proteinmpnn_v48_020.cudw"),
        weights_dir=weights_dir,
        label="AbMPNN CUDW weights",
        required=not dry_run,
        hint="Pack with `python vprot/design/mpnn/pack_weights.py --ckpt third_party/germinal/colabdesign/colabdesign/mpnn/weights_abmpnn/abmpnn.pkl --out weights/germinal/abmpnn.cudw`.",
    )
    w_b2: Path | None = None
    if refold_backend == "boltz2":
        w_b2 = resolve_weight_path(
            boltz2_weights,
            ("boltz2", "boltzgen/boltz2"),
            weights_dir=weights_dir,
            label="Boltz-2 weights directory",
            expect_dir=True,
            required=not dry_run,
        )

    cmd = [
        sys.executable,
        "-m",
        "vprot.cli",
        "run",
        "--engine",
        engine_name,
        "--out-dir",
        str(out_dir),
        "--framework",
        str(framework),
        "--preset",
        eff_preset,
        "--af2-weights",
        str(w_af2 or "weights/alphafold"),
        "--abmpnn-weights",
        str(w_abmpnn or "weights/germinal/abmpnn.cudw"),
        "--num-designs",
        str(num_designs),
        "--seed",
        str(seed),
        "--fast" if precision == "fast" else "--exact",
    ]
    if len(target_list) == 1:
        cmd.extend(["--target", str(target_list[0])])
    else:
        cmd.append("--targets")
        cmd.extend(str(p) for p in target_list)
    if target_chain != "A":
        cmd.extend(["--target-chain", str(target_chain)])
    if framework_chain is not None:
        cmd.extend(["--framework-chain", str(framework_chain)])
    if binder_chain != "B":
        cmd.extend(["--binder-chain", str(binder_chain)])
    if hotspots is not None:
        hs_str = hotspots if isinstance(hotspots, str) else ",".join(str(h) for h in hotspots)
        cmd.extend(["--hotspots", hs_str])
    if cdr_lengths is not None:
        cmd.append("--cdr-lengths")
        cmd.extend(str(int(x)) for x in cdr_lengths)
    if fw_lengths is not None:
        cmd.append("--fw-lengths")
        cmd.extend(str(int(x)) for x in fw_lengths)
    if logits_steps is not None:
        cmd.extend(["--logits-steps", str(logits_steps)])
    if softmax_steps is not None:
        cmd.extend(["--softmax-steps", str(softmax_steps)])
    if search_steps is not None:
        cmd.extend(["--search-steps", str(search_steps)])
    if recycles is not None:
        cmd.extend(["--recycles", str(recycles)])
    if seqs_per_design is not None:
        cmd.extend(["--seqs-per-design", str(seqs_per_design)])
    if max_mpnn_sequences is not None:
        cmd.extend(["--max-mpnn-sequences", str(max_mpnn_sequences)])
    if temp is not None:
        cmd.extend(["--temp", str(temp)])
    if ablm_model is not None:
        cmd.extend(["--ablm-model", str(ablm_model)])
    if grad_merge_method is not None:
        cmd.extend(["--grad-merge", str(grad_merge_method)])
    if multi_grad_merge_method is not None:
        cmd.extend(["--multi-grad-merge", str(multi_grad_merge_method)])
    if refold_backend != "af2":
        cmd.extend(["--refold-backend", str(refold_backend)])
        if w_b2 is not None:
            cmd.extend(["--boltz2-weights", str(w_b2)])
    if not relax:
        cmd.append("--no-relax")
    elif n_relax != 1:
        cmd.extend(["--n-relax", str(n_relax)])
    if compute_amber_dE:
        cmd.append("--amber-de")

    if dry_run:
        return DesignResult(
            engine=engine_name,
            out_dir=out_dir,
            precision=precision,
            exit_code=0,
            elapsed_sec=0.0,
            command=cmd,
            dry_run=True,
            artifacts={"results": str(out_dir / "germinal_results.json")},
            metadata={"num_targets": len(target_list), "preset": eff_preset, "relax": relax},
        )

    from vprot.design.germinal.pipeline import run_germinal_pipeline

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    assert w_af2 is not None and w_abmpnn is not None
    manifest = run_germinal_pipeline(
        target_pdbs=target_list,
        framework_pdb=Path(framework),
        out_dir=out_dir,
        af2_weights_dir=w_af2,
        abmpnn_weights=w_abmpnn,
        target_chain=target_chain,
        framework_chain=framework_chain,
        binder_chain=binder_chain,
        hotspots=hotspots,
        preset=eff_preset,
        cdr_lengths=cdr_lengths,
        fw_lengths=fw_lengths,
        cdr_positions=cdr_positions,
        num_designs=num_designs,
        logits_steps=logits_steps,
        softmax_steps=softmax_steps,
        search_steps=search_steps,
        num_recycles=recycles,
        ablm_model=ablm_model,
        grad_merge_method=grad_merge_method,
        multi_grad_merge_method=multi_grad_merge_method,
        num_mpnn_seqs=seqs_per_design,
        max_mpnn_sequences=max_mpnn_sequences,
        mpnn_temp=temp,
        refold_backend=refold_backend,
        boltz2_weights=w_b2,
        relax=relax,
        n_relax=n_relax,
        compute_amber_dE=compute_amber_dE,
        fast_mode=(precision == "fast"),
        seed=seed,
    )
    elapsed = time.perf_counter() - t0
    res = DesignResult(
        engine=engine_name,
        out_dir=out_dir,
        precision=precision,
        exit_code=0,
        elapsed_sec=elapsed,
        command=cmd,
        artifacts={"results": str(out_dir / "germinal_results.json")},
        candidates=list(manifest.get("candidates", [])),
        metadata={
            "preset": eff_preset,
            "num_targets": len(target_list),
            "refold_backend": refold_backend,
            "relax_enabled": manifest.get("relax_enabled"),
            "trajectories": len(manifest.get("trajectories", [])),
        },
    )
    res.write_summary()
    return res


def _run_germinal(**kwargs: Any) -> DesignResult:
    return _run_germinal_common(engine_name="vprot-germinal", require_multi=False, **kwargs)


def _run_germinal_multi(**kwargs: Any) -> DesignResult:
    return _run_germinal_common(engine_name="vprot-germinal-multi", require_multi=True, **kwargs)


# ---------------------------------------------------------------------------
# Readiness Probes & Registry
# ---------------------------------------------------------------------------


def _probe_rfantibody(weights_dir: Path | None) -> dict[str, Any]:
    bins = {n: find_native_binary(n) is not None for n in ("vprot-rfab", "vprot-rfdiff", "vprot-rf2", "vprot-mpnn")}
    weights = {
        "rfdiffusion_ab": resolve_weight_path(None, ("rfantibody/rfdiffusion_ab.cudw",), weights_dir=weights_dir, label="rfdiff", required=False) is not None,
        "proteinmpnn": resolve_weight_path(None, ("rfantibody/proteinmpnn_v48_020.cudw",), weights_dir=weights_dir, label="mpnn", required=False) is not None,
        "rf2_ab": resolve_weight_path(None, ("rfantibody/rf2_ab.cudw",), weights_dir=weights_dir, label="rf2", required=False) is not None,
    }
    return {"ready": bins["vprot-rfab"], "binaries": bins, "weights": weights}


def _probe_boltzgen(weights_dir: Path | None) -> dict[str, Any]:
    bins = {
        "vprot-boltzgen": find_native_binary("vprot-boltzgen") is not None,
        "vprot-boltzif": find_native_binary("vprot-boltzif") is not None,
        "cf-af3": find_colabfold_cuda_binary("cf-af3") is not None,
        "af3-featurise": find_colabfold_cuda_binary("af3-featurise") is not None,
    }
    weights = {
        "boltzgen1_diverse": resolve_weight_path(None, ("boltzgen/boltzgen1_diverse.cudw",), weights_dir=weights_dir, label="bg", required=False) is not None,
        "boltzgen1_ifold": resolve_weight_path(None, ("boltzgen/boltzgen1_ifold.cudw",), weights_dir=weights_dir, label="if", required=False) is not None,
    }
    return {"ready": bins["vprot-boltzgen"] and bins["vprot-boltzif"], "binaries": bins, "weights": weights}


def _probe_bindcraft2(weights_dir: Path | None) -> dict[str, Any]:
    import importlib.util

    core_ok = False
    try:
        core_ok = importlib.util.find_spec("vprot.design.bindcraft2._core") is not None
    except Exception:
        core_ok = False
    if not core_ok:
        bc2_dir = _repo_root() / "vprot" / "design" / "bindcraft2"
        core_ok = any(bc2_dir.glob("_core*.so"))
    cf_af2 = find_colabfold_cuda_binary("cf-af2") is not None
    af2_w = resolve_weight_path(None, ("alphafold",), weights_dir=weights_dir, label="af2", expect_dir=True, required=False)
    n_npz = len(list(af2_w.glob("params_model_*.npz"))) if af2_w is not None else 0
    return {
        "ready": core_ok,
        "binaries": {"vprot.design.bindcraft2._core": core_ok, "cf-af2": cf_af2},
        "weights": {"alphafold_npz_count": n_npz},
    }


def _probe_germinal(weights_dir: Path | None) -> dict[str, Any]:
    bc2 = _probe_bindcraft2(weights_dir)
    mpnn_ok = find_native_binary("vprot-mpnn") is not None
    relax_ok = find_native_binary("vprot-relax") is not None
    abmpnn_ok = (
        resolve_weight_path(
            None,
            ("germinal/abmpnn.cudw", "abmpnn.cudw"),
            weights_dir=weights_dir,
            label="abmpnn",
            required=False,
        )
        is not None
    )
    af2_ok = int(bc2["weights"]["alphafold_npz_count"]) > 0
    return {
        "ready": bool(bc2["ready"] and mpnn_ok),
        "binaries_ready": bool(bc2["ready"] and mpnn_ok),
        "weights_ready": bool(abmpnn_ok and af2_ok),
        "binaries": {
            "vprot.design.bindcraft2._core": bc2["binaries"]["vprot.design.bindcraft2._core"],
            "vprot-mpnn": mpnn_ok,
            "vprot-relax": relax_ok,
            "cf-af3": find_colabfold_cuda_binary("cf-af3") is not None,
        },
        "weights": {
            "abmpnn": abmpnn_ok,
            "alphafold_npz_count": bc2["weights"]["alphafold_npz_count"],
        },
    }


_ENGINE_REGISTRY: dict[str, EngineSpec] = {}


def register_engine(spec: EngineSpec) -> None:
    """Register a design engine (and its aliases) with the unified cuDesign hub."""
    key = spec.name.strip().lower()
    _ENGINE_REGISTRY[key] = spec
    ENGINE_ALIASES[key] = key
    for alias in spec.aliases:
        ENGINE_ALIASES[alias.strip().lower()] = key


register_engine(
    EngineSpec(
        name="vprot-rfantibody",
        aliases=(),
        description="Zero-DGL resident 3-stage RFdiffusion_Ab -> ProteinMPNN -> RF2_Ab antibody/nanobody pipeline",
        modalities=("antibody", "nanobody", "cdr-loop"),
        runner=_run_rfantibody,
        readiness_fn=_probe_rfantibody,
    )
)
register_engine(
    EngineSpec(
        name="vprot-boltzgen",
        aliases=(),
        description="Resident BoltzGen-1 batched EDM -> BoltzIF -> optional Boltz-2 refolding all-atom pipeline",
        modalities=("protein", "peptide", "nanobody", "all-atom"),
        runner=_run_boltzgen,
        readiness_fn=_probe_boltzgen,
    )
)
register_engine(
    EngineSpec(
        name="vprot-bindcraft2",
        aliases=(),
        description="Differentiable AF2-Multimer/PTM hallucination (vProt _core) + resident cf-af2 refolding",
        modalities=("protein", "nanobody", "hallucination"),
        runner=_run_bindcraft2,
        readiness_fn=_probe_bindcraft2,
    )
)
register_engine(
    EngineSpec(
        name="vprot-germinal",
        aliases=(),
        description="PyRosetta-free Germinal antibody hallucination (AF2-Multimer + AbLM + AbMPNN + vprot-relax)",
        modalities=("antibody", "nanobody", "scfv", "hallucination"),
        runner=_run_germinal,
        readiness_fn=_probe_germinal,
    )
)
register_engine(
    EngineSpec(
        name="vprot-germinal-multi",
        aliases=(),
        description="PyRosetta-free Germinal-multi simultaneous K-target co-optimization + multi-state AbMPNN + vprot-relax",
        modalities=("antibody", "nanobody", "scfv", "multi-target"),
        runner=_run_germinal_multi,
        readiness_fn=_probe_germinal,
    )
)
register_engine(
    EngineSpec(
        name="vprot-turbocraft2",
        aliases=(),
        description="TurboCraft2 (Ariax Bio accelerated BindCraft2 fork; unmodified submodule, CUDA/Metal, CLI-only)",
        modalities=("protein", "nanobody", "antibody", "peptide", "hallucination"),
        runner=run_turbocraft2,
        readiness_fn=probe_turbocraft2,
    )
)
register_engine(
    EngineSpec(
        name="vprot-freebindcraft",
        aliases=(),
        description="FreeBindCraft (Ariax Bio PyRosetta-free accelerated BindCraft fork; unmodified submodule, CUDA/Metal, CLI-only)",
        modalities=("protein", "peptide", "hallucination"),
        runner=run_freebindcraft,
        readiness_fn=probe_freebindcraft,
    )
)


def list_engines(weights_dir: Path | str | None = None) -> dict[str, dict[str, Any]]:
    """Return metadata and live binary/weight readiness for every registered engine."""
    w_dir = Path(weights_dir) if weights_dir is not None else None
    out: dict[str, dict[str, Any]] = {}
    for name, spec in _ENGINE_REGISTRY.items():
        probe = spec.readiness_fn(w_dir) if spec.readiness_fn is not None else {"ready": True}
        out[name] = {
            "aliases": list(spec.aliases),
            "description": spec.description,
            "modalities": list(spec.modalities),
            "precision_modes": list(spec.precision_modes),
            **probe,
        }
    return out


def load_job_config(config_path: Path | str) -> dict[str, Any]:
    """Load a unified cuDesign job specification from a JSON file (or YAML if PyYAML is installed)."""
    p = Path(config_path)
    if not p.is_file():
        raise FileNotFoundError(f"Job config file not found: {p}")
    text = p.read_text(encoding="utf-8")
    suffix = p.suffix.lower()
    if suffix in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "PyYAML is required to load .yaml/.yml job configs (install pyyaml or use .json)."
            ) from exc
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"Job config {p} must be a JSON/YAML object at top level.")
    return data


def run(
    engine: str,
    *,
    out_dir: Path | str,
    precision: str = "fast",
    weights_dir: Path | str | None = None,
    dry_run: bool = False,
    **kwargs: Any,
) -> DesignResult:
    """Unified Python entrypoint to run any registered vProt engine.

    Parameters
    ----------
    engine:
        Engine identifier: ``"vprot-rfantibody"``, ``"vprot-boltzgen"``,
        ``"vprot-bindcraft2"``, ``"vprot-turbocraft2"``, ``"vprot-freebindcraft"``,
        ``"vprot-germinal"``, or ``"vprot-germinal-multi"``.
    out_dir:
        Output directory where engine artifacts and ``vprot_run.json`` are written.
    precision:
        ``"fast"`` (default, Tensor-Core / MPS accelerated) or ``"exact"`` (strict IEEE FP32).
    weights_dir:
        Optional root directory for automatic weight discovery.
    dry_run:
        When True, validate arguments and resolve paths/commands without executing GPU work.
    **kwargs:
        Engine-specific parameters (e.g. ``target``, ``framework``, ``design_loops`` for
        ``vprot-rfantibody``; ``fixture``/``yaml_path``, ``batch_size``, ``refold`` for
        ``vprot-boltzgen``; ``settings`` for ``vprot-bindcraft2``).
    """
    canonical = normalize_engine_name(engine)
    prec = normalize_precision(precision)
    spec = _ENGINE_REGISTRY[canonical]
    if spec.runner is None:
        raise RuntimeError(f"Engine '{canonical}' has no runner configured.")
    return spec.runner(
        out_dir=Path(out_dir),
        precision=prec,
        weights_dir=Path(weights_dir) if weights_dir is not None else None,
        dry_run=dry_run,
        **kwargs,
    )


def format_command(cmd: list[str]) -> str:
    return " ".join(shlex.quote(c) for c in cmd)
