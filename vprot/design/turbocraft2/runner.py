"""Thin Apache-2.0 launcher for the unmodified `third_party/TurboCraft2` submodule.

This module contains only original vProt hub glue (path discovery, readiness
probing, subprocess invocation, and normalized `DesignResult` reporting). It
does not copy or vendor any TurboCraft2 source code.
"""
from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vprot.hub import DesignResult

UPSTREAM_URL = "https://github.com/cytokineking/TurboCraft2"
SUBMODULE_RELPATH = "third_party/TurboCraft2"
SUBMODULE_INIT_HINT = f"git submodule update --init {SUBMODULE_RELPATH}"
LICENSE_SUMMARY = (
    "Ariax Bio Source-Available License 1.0 + BindCraft2 Source-Available License "
    "(hosting-restricted; CLI / local execution only)"
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _is_valid_turbocraft2_dir(path: Path) -> bool:
    return (path / "bindcraft.py").is_file() and (path / "bindcraft").is_dir()


def find_turbocraft2_root(explicit: Path | str | None = None) -> Path | None:
    """Locate the initialized `third_party/TurboCraft2` submodule checkout."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_dir = os.environ.get("VPROT_TURBOCRAFT2_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(_repo_root() / SUBMODULE_RELPATH)
    candidates.append(Path.cwd() / SUBMODULE_RELPATH)

    for cand in candidates:
        if _is_valid_turbocraft2_dir(cand):
            return cand.resolve()
    return None


def find_turbocraft2_python(submodule_root: Path) -> str:
    """Select the Python interpreter used to launch `third_party/TurboCraft2/bindcraft.py`."""
    env_py = os.environ.get("VPROT_TURBOCRAFT2_PYTHON")
    if env_py:
        return env_py
    for rel in (".venv/bin/python", ".venv/Scripts/python.exe"):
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


def _resolve_settings_path(settings: Path | str, submodule_root: Path | None) -> Path:
    p = Path(settings)
    if p.is_file() or p.is_absolute():
        return p.resolve() if p.is_file() else p
    if submodule_root is not None:
        sub_cand = submodule_root / p
        if sub_cand.is_file():
            return sub_cand.resolve()
    return p


def parse_turbocraft2_candidates(out_dir: Path) -> list[dict[str, Any]]:
    """Parse ranked or refolded candidate CSV rows produced by TurboCraft2."""
    rel_paths = (
        "3_Ranked/!_Ranked.csv",
        "2_Refolded/!_Refolded.csv",
        "1_Trajectories/!_Trajectories.csv",
    )
    for rel in rel_paths:
        csv_path = out_dir / rel
        if not csv_path.is_file():
            continue
        rows: list[dict[str, Any]] = []
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader):
                design_id = (
                    row.get("Design")
                    or row.get("design")
                    or row.get("design_id")
                    or f"design_{idx:04d}"
                )
                seq = row.get("Sequence") or row.get("sequence") or ""
                scores: dict[str, Any] = {}
                for k, v in row.items():
                    if k in ("Design", "design", "design_id", "Sequence", "sequence") or v in (None, ""):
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


def probe_turbocraft2(
    weights_dir: Path | None = None,
    *,
    submodule_root: Path | str | None = None,
) -> dict[str, Any]:
    """Check whether the unmodified TurboCraft2 submodule and shared AF2 weights are present."""
    from vprot.design.boltzgen.runner import find_colabfold_cuda_binary

    root = find_turbocraft2_root(submodule_root)
    submodule_present = root is not None
    venv_present = bool(root is not None and (root / ".venv" / "bin" / "python").is_file())
    cli_on_path = shutil.which("turbocraft2") is not None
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
            "turbocraft2_venv": venv_present,
            "turbocraft2_cli": cli_on_path,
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


def run_turbocraft2_cli(
    argv: list[str],
    *,
    weights_dir: Path | str | None = None,
    submodule_root: Path | str | None = None,
) -> int:
    """Direct CLI passthrough to `third_party/TurboCraft2/bindcraft.py`."""
    root = find_turbocraft2_root(submodule_root)
    if root is None:
        print(
            f"Error: TurboCraft2 submodule is not initialized at {SUBMODULE_RELPATH}. "
            f"Run `{SUBMODULE_INIT_HINT}` to fetch the unmodified upstream repository ({UPSTREAM_URL}).",
            file=sys.stderr,
        )
        return 1

    py_exe = find_turbocraft2_python(root)
    af2_weights = _resolve_af2_weights(weights_dir)
    env = dict(os.environ)
    env.update(_build_env_overrides(af2_weights, precision="fast"))
    cmd = [py_exe, str(root / "bindcraft.py"), *argv]
    proc = subprocess.run(cmd, cwd=str(root), env=env, check=False)
    return int(proc.returncode)


def run_turbocraft2(
    *,
    out_dir: Path,
    precision: str = "fast",
    weights_dir: Path | None = None,
    dry_run: bool = False,
    settings: Path | str | None = None,
    modality: str | None = None,
    core: str | None = None,
    early_exit: str | None = None,
    num_designs: int | None = None,
    seed: int | None = None,
    mol1: bool = False,
    extra_args: list[str] | None = None,
    submodule_root: Path | str | None = None,
    **unknown: Any,
) -> "DesignResult":
    """Unified hub runner for the unmodified `third_party/TurboCraft2` submodule."""
    from vprot.hub import DesignResult

    if unknown:
        raise ValueError(f"Unsupported vprot-turbocraft2 options: {', '.join(sorted(unknown.keys()))}")
    if settings is None:
        raise ValueError("vprot-turbocraft2 requires --settings <campaign.json>.")

    root = find_turbocraft2_root(submodule_root)
    if root is None and not dry_run:
        raise FileNotFoundError(
            f"TurboCraft2 submodule not found at {SUBMODULE_RELPATH}. "
            f"Initialize it with `{SUBMODULE_INIT_HINT}`."
        )
    effective_root = root if root is not None else (_repo_root() / SUBMODULE_RELPATH)

    settings_path = _resolve_settings_path(settings, root)
    if not dry_run and not settings_path.is_file():
        raise FileNotFoundError(f"TurboCraft2 settings JSON not found: {settings_path}")

    out_resolved = out_dir.resolve() if not dry_run else out_dir
    if not dry_run:
        out_resolved.mkdir(parents=True, exist_ok=True)

    py_exe = find_turbocraft2_python(effective_root)
    cmd: list[str] = [
        py_exe,
        str(effective_root / "bindcraft.py"),
        "design",
        str(settings_path),
    ]
    if core:
        cmd.extend(["--core", str(core)])
    if modality:
        cmd.extend(["--modality", str(modality)])
    if early_exit:
        cmd.extend(["--early-exit", str(early_exit)])
    if mol1:
        cmd.append("--mol1")

    cmd.extend(["--set", f"project_folder={out_resolved}"])
    if num_designs is not None:
        cmd.extend(["--set", f"number_of_final_designs={int(num_designs)}"])
    if seed is not None:
        cmd.extend(["--set", f"campaign_seed={int(seed)}"])
    if extra_args:
        cmd.extend(extra_args)

    af2_weights = _resolve_af2_weights(weights_dir)
    env_overrides = _build_env_overrides(af2_weights, precision=precision)
    artifacts = {
        "settings": str(settings_path),
        "ranked_csv": str(out_resolved / "3_Ranked" / "!_Ranked.csv"),
    }
    metadata: dict[str, Any] = {
        "submodule": str(effective_root),
        "upstream": UPSTREAM_URL,
        "env": env_overrides,
    }

    if dry_run:
        return DesignResult(
            engine="vprot-turbocraft2",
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
        raise RuntimeError(f"TurboCraft2 exited with non-zero status {proc.returncode}")

    candidates = parse_turbocraft2_candidates(out_resolved)
    res = DesignResult(
        engine="vprot-turbocraft2",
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
