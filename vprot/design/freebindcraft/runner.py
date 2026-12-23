"""Thin Apache-2.0 launcher for the unmodified `third_party/FreeBindCraft` submodule.

This module contains only original vProt hub glue (path discovery, readiness
probing, subprocess invocation, and normalized `DesignResult` reporting). It
does not copy or vendor any FreeBindCraft source code.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vprot.hub import DesignResult

UPSTREAM_URL = "https://github.com/cytokineking/FreeBindCraft"
SUBMODULE_RELPATH = "third_party/FreeBindCraft"
SUBMODULE_INIT_HINT = f"git submodule update --init {SUBMODULE_RELPATH}"
LICENSE_SUMMARY = (
    "Ariax Bio Source-Available License 1.0 "
    "(hosting-restricted; CLI / local execution only)"
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _is_valid_freebindcraft_dir(path: Path) -> bool:
    return (path / "bindcraft.py").is_file() and (path / "functions").is_dir()


def find_freebindcraft_root(explicit: Path | str | None = None) -> Path | None:
    """Locate the initialized `third_party/FreeBindCraft` submodule checkout."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_dir = os.environ.get("VPROT_FREEBINDCRAFT_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(_repo_root() / SUBMODULE_RELPATH)
    candidates.append(Path.cwd() / SUBMODULE_RELPATH)

    for cand in candidates:
        if _is_valid_freebindcraft_dir(cand):
            return cand.resolve()
    return None


def find_freebindcraft_python(submodule_root: Path) -> str:
    """Select the Python interpreter used to launch `third_party/FreeBindCraft/bindcraft.py`."""
    env_py = os.environ.get("VPROT_FREEBINDCRAFT_PYTHON")
    if env_py:
        return env_py
    for rel in (".venv/bin/python", ".venv-metaljax/bin/python", ".venv/Scripts/python.exe"):
        cand = submodule_root / rel
        if cand.is_file():
            return str(cand)
    return sys.executable


def _resolve_af2_weights(weights_dir: Path | str | None) -> Path | None:
    from vprot.hub import resolve_weight_path

    return resolve_weight_path(
        None,
        ("alphafold",),
        weights_dir=weights_dir,
        label="AlphaFold2 weights directory",
        expect_dir=True,
        required=False,
    )


def _resolve_config_path(path_arg: Path | str, submodule_root: Path | None) -> Path:
    p = Path(path_arg)
    if p.is_file() or p.is_absolute():
        return p.resolve() if p.is_file() else p
    if submodule_root is not None:
        sub_cand = submodule_root / p
        if sub_cand.is_file():
            return sub_cand.resolve()
    return p


def parse_freebindcraft_candidates(out_dir: Path) -> list[dict[str, Any]]:
    """Parse ranked or trajectory CSV outputs produced by FreeBindCraft."""
    for rel in ("final_design_stats.csv", "mpnn_design_stats.csv", "trajectory_stats.csv"):
        csv_path = out_dir / rel
        if not csv_path.is_file():
            continue
        rows: list[dict[str, Any]] = []
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader):
                design_id = row.get("Design") or row.get("design") or f"design_{idx:04d}"
                seq = row.get("Sequence") or row.get("sequence") or ""
                scores: dict[str, Any] = {}
                for k, v in row.items():
                    if k in ("Design", "design", "Sequence", "sequence") or v in (None, ""):
                        continue
                    try:
                        scores[k] = float(v)
                    except ValueError:
                        scores[k] = v
                rows.append(
                    {
                        "design_id": design_id,
                        "sequence": seq,
                        "scores": scores,
                        "source_csv": rel,
                    }
                )
        if rows:
            return rows
    return []


def probe_freebindcraft(
    weights_dir: Path | None = None,
    *,
    submodule_root: Path | str | None = None,
) -> dict[str, Any]:
    """Check whether the unmodified FreeBindCraft submodule and shared AF2 weights are present."""
    from vprot.design.boltzgen.runner import find_colabfold_cuda_binary

    root = find_freebindcraft_root(submodule_root)
    submodule_present = root is not None
    venv_present = bool(
        root is not None
        and ((root / ".venv" / "bin" / "python").is_file() or (root / ".venv-metaljax" / "bin" / "python").is_file())
    )
    cf_af3 = find_colabfold_cuda_binary("cf-af3") is not None

    af2_dir = _resolve_af2_weights(weights_dir)
    n_npz = len(list(af2_dir.glob("params_model_*.npz"))) if af2_dir is not None else 0

    info: dict[str, Any] = {
        "ready": submodule_present,
        "submodule_present": submodule_present,
        "submodule_path": str(root) if root is not None else str(_repo_root() / SUBMODULE_RELPATH),
        "upstream": UPSTREAM_URL,
        "license": LICENSE_SUMMARY,
        "binaries": {
            SUBMODULE_RELPATH: submodule_present,
            "freebindcraft_venv": venv_present,
            "cf-af3": cf_af3,
        },
        "weights": {
            "alphafold_npz_count": n_npz,
        },
    }
    if not submodule_present:
        info["hint"] = f"Initialize the unmodified submodule with: {SUBMODULE_INIT_HINT}"
    return info


def _build_env_overrides(
    af2_weights: Path | None,
    precision: str,
) -> dict[str, str]:
    env_overrides: dict[str, str] = {}
    if af2_weights is not None:
        env_overrides["BINDCRAFT_AF2_PARAMS"] = str(af2_weights)
        env_overrides["BINDCRAFT_WEIGHTS"] = str(af2_weights.parent)
    if precision == "exact":
        env_overrides["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
    return env_overrides


def run_freebindcraft_cli(
    argv: list[str],
    *,
    weights_dir: Path | str | None = None,
    submodule_root: Path | str | None = None,
) -> int:
    """Direct CLI passthrough to `third_party/FreeBindCraft/bindcraft.py`."""
    root = find_freebindcraft_root(submodule_root)
    if root is None:
        print(
            f"Error: FreeBindCraft submodule is not initialized at {SUBMODULE_RELPATH}. "
            f"Run `{SUBMODULE_INIT_HINT}` to fetch the unmodified upstream repository ({UPSTREAM_URL}).",
            file=sys.stderr,
        )
        return 1

    py_exe = find_freebindcraft_python(root)
    af2_weights = _resolve_af2_weights(weights_dir)
    env = dict(os.environ)
    env.update(_build_env_overrides(af2_weights, precision="fast"))
    cmd = [py_exe, str(root / "bindcraft.py"), *argv]
    proc = subprocess.run(cmd, cwd=str(root), env=env, check=False)
    return int(proc.returncode)


def run_freebindcraft(
    *,
    out_dir: Path,
    precision: str = "fast",
    weights_dir: Path | None = None,
    dry_run: bool = False,
    settings: Path | str | None = None,
    filters: Path | str | None = None,
    advanced: Path | str | None = None,
    backend: str | None = None,
    no_pyrosetta: bool = True,
    early_exit: str | None = None,
    num_designs: int | None = None,
    max_attempts: int | None = None,
    seed: int | None = None,
    mol1: bool = False,
    rank_by: str | None = None,
    extra_args: list[str] | None = None,
    submodule_root: Path | str | None = None,
    **unknown: Any,
) -> "DesignResult":
    """Unified hub runner for the unmodified `third_party/FreeBindCraft` submodule."""
    from vprot.hub import DesignResult

    if unknown:
        raise ValueError(f"Unsupported vprot-freebindcraft options: {', '.join(sorted(unknown.keys()))}")
    if settings is None:
        raise ValueError("vprot-freebindcraft requires --settings <target_settings.json>.")

    root = find_freebindcraft_root(submodule_root)
    if root is None and not dry_run:
        raise FileNotFoundError(
            f"FreeBindCraft submodule not found at {SUBMODULE_RELPATH}. "
            f"Initialize it with `{SUBMODULE_INIT_HINT}`."
        )
    effective_root = root if root is not None else (_repo_root() / SUBMODULE_RELPATH)

    settings_path = _resolve_config_path(settings, root)
    if not dry_run and not settings_path.is_file():
        raise FileNotFoundError(f"FreeBindCraft settings JSON not found: {settings_path}")

    out_resolved = out_dir.resolve() if not dry_run else out_dir
    if not dry_run:
        out_resolved.mkdir(parents=True, exist_ok=True)

    # Materialize settings JSON with design_path (and optional num_designs) under out_dir
    effective_settings = settings_path
    if settings_path.is_file():
        cfg = json.loads(settings_path.read_text(encoding="utf-8"))
        cfg["design_path"] = str(out_resolved)
        if num_designs is not None:
            cfg["number_of_final_designs"] = int(num_designs)
        effective_settings = out_resolved / "effective_settings.json"
        if not dry_run:
            effective_settings.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # Forward shared AlphaFold2 weights directory into advanced settings when af_params_dir is unset
    af2_weights = _resolve_af2_weights(weights_dir)
    resolved_advanced: Path | None = None
    if advanced is not None:
        resolved_advanced = _resolve_config_path(advanced, root)
        if not dry_run and not resolved_advanced.is_file():
            raise FileNotFoundError(f"FreeBindCraft advanced JSON not found: {resolved_advanced}")
    elif af2_weights is not None:
        default_adv = effective_root / "settings_advanced" / "default_4stage_multimer.json"
        if default_adv.is_file():
            resolved_advanced = default_adv

    effective_advanced = resolved_advanced
    if af2_weights is not None and resolved_advanced is not None and resolved_advanced.is_file():
        adv_cfg = json.loads(resolved_advanced.read_text(encoding="utf-8"))
        if not adv_cfg.get("af_params_dir"):
            adv_cfg["af_params_dir"] = str(af2_weights)
            effective_advanced = out_resolved / "effective_advanced.json"
            if not dry_run:
                effective_advanced.write_text(json.dumps(adv_cfg, indent=2) + "\n", encoding="utf-8")

    resolved_filters: Path | None = None
    if filters is not None:
        resolved_filters = _resolve_config_path(filters, root)
        if not dry_run and not resolved_filters.is_file():
            raise FileNotFoundError(f"FreeBindCraft filters JSON not found: {resolved_filters}")

    py_exe = find_freebindcraft_python(effective_root)
    cmd: list[str] = [
        py_exe,
        str(effective_root / "bindcraft.py"),
        "--settings",
        str(effective_settings),
    ]
    if resolved_filters is not None:
        cmd.extend(["--filters", str(resolved_filters)])
    if effective_advanced is not None:
        cmd.extend(["--advanced", str(effective_advanced)])
    if backend:
        cmd.extend(["--backend", str(backend)])
    if no_pyrosetta and (backend is None or backend.lower() != "pyrosetta"):
        cmd.append("--no-pyrosetta")
    if early_exit:
        cmd.extend(["--early-exit", str(early_exit)])
    if max_attempts is not None:
        cmd.extend(["--max-attempts", str(int(max_attempts))])
    if seed is not None:
        cmd.extend(["--seed", str(int(seed))])
    if mol1:
        cmd.append("--mol1")
    if rank_by:
        cmd.extend(["--rank-by", str(rank_by)])
    if extra_args:
        cmd.extend(extra_args)

    env_overrides = _build_env_overrides(af2_weights, precision=precision)
    artifacts: dict[str, str] = {
        "settings": str(effective_settings),
        "final_stats": str(out_resolved / "final_design_stats.csv"),
    }
    if effective_advanced is not None:
        artifacts["advanced"] = str(effective_advanced)
    if resolved_filters is not None:
        artifacts["filters"] = str(resolved_filters)

    metadata: dict[str, Any] = {
        "submodule": str(effective_root),
        "upstream": UPSTREAM_URL,
        "env": env_overrides,
    }
    if af2_weights is not None:
        metadata["af_params_dir"] = str(af2_weights)

    if dry_run:
        return DesignResult(
            engine="vprot-freebindcraft",
            out_dir=out_dir,
            precision=precision,
            exit_code=0,
            elapsed_sec=0.0,
            command=cmd,
            dry_run=True,
            artifacts=artifacts,
            metadata=metadata,
        )

    env = dict(os.environ)
    env.update(env_overrides)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(effective_root), env=env, check=False)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"FreeBindCraft exited with non-zero status {proc.returncode}")

    candidates = parse_freebindcraft_candidates(out_resolved)
    res = DesignResult(
        engine="vprot-freebindcraft",
        out_dir=out_resolved,
        precision=precision,
        exit_code=int(proc.returncode),
        elapsed_sec=elapsed,
        command=cmd,
        artifacts=artifacts,
        candidates=candidates,
        metadata=metadata,
    )
    res.write_summary()
    return res
