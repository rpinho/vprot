"""Unified weight discovery, downloading, and CUDW packing for all vProt engines.

Model weights are downloaded directly from upstream hosts and remain governed by
their respective upstream licenses (not vProt's Apache-2.0 code license).

Supports:
  - `vprot weights status [--engine <name|all>] [--weights-dir <dir>] [--json]`
  - `vprot weights setup --engine <name|all> [--weights-dir <dir>] [--dry-run]`
  - `vprot weights pack --engine <name|all> [--weights-dir <dir>]`
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from vprot.hub import normalize_engine_name


@dataclass(frozen=True)
class WeightSpec:
    """Metadata and setup recipe for a model checkpoint used by vProt."""

    id: str
    description: str
    engines: tuple[str, ...]
    required_for: tuple[str, ...]
    target_relpath: str
    raw_relpath: str | None
    url: str
    packer: str  # "mpnn" | "rfantibody" | "boltzgen" | "alphafold_tar" | "zip_extract" | "none"
    local_source: str | None = None
    is_dir: bool = False
    needs_torch: bool = False
    approx_size_mb: int = 0
    license_note: str = ""
    license_url: str = ""


WEIGHT_REGISTRY: tuple[WeightSpec, ...] = (
    WeightSpec(
        id="rfdiffusion_ab",
        description="RFdiffusion_Ab antibody backbone denoiser",
        engines=("vprot-rfantibody",),
        required_for=("vprot-rfantibody",),
        target_relpath="rfantibody/rfdiffusion_ab.cudw",
        raw_relpath="rfantibody/RFdiffusion_Ab.pt",
        url="https://files.ipd.uw.edu/pub/RFantibody/RFdiffusion_Ab.pt",
        packer="rfantibody",
        needs_torch=True,
        approx_size_mb=240,
        license_note="MIT (RFantibody code & weights)",
        license_url="https://github.com/RosettaCommons/RFantibody/blob/main/LICENSE",
    ),
    WeightSpec(
        id="proteinmpnn",
        description="ProteinMPNN v_48_020 inverse folding",
        engines=("vprot-rfantibody", "vprot-mpnn"),
        required_for=("vprot-rfantibody", "vprot-mpnn"),
        target_relpath="rfantibody/proteinmpnn_v48_020.cudw",
        raw_relpath="rfantibody/ProteinMPNN_v48_noise_0.2.pt",
        url="https://files.ipd.uw.edu/pub/RFantibody/ProteinMPNN_v48_noise_0.2.pt",
        packer="mpnn",
        needs_torch=True,
        approx_size_mb=7,
        license_note="MIT (ProteinMPNN)",
        license_url="https://github.com/dauparas/ProteinMPNN/blob/main/LICENSE",
    ),
    WeightSpec(
        id="rf2_ab",
        description="RF2_Ab antibody structure predictor",
        engines=("vprot-rfantibody", "vprot-rf2"),
        required_for=("vprot-rfantibody", "vprot-rf2"),
        target_relpath="rfantibody/rf2_ab.cudw",
        raw_relpath="rfantibody/RF2_ab.pt",
        url="https://files.ipd.uw.edu/pub/RFantibody/RF2_ab.pt",
        packer="rfantibody",
        needs_torch=True,
        approx_size_mb=460,
        license_note="MIT (RFantibody code & weights)",
        license_url="https://github.com/RosettaCommons/RFantibody/blob/main/LICENSE",
    ),
    WeightSpec(
        id="boltzgen1_diverse",
        description="BoltzGen-1 all-atom binder diffusion (diverse)",
        engines=("vprot-boltzgen",),
        required_for=("vprot-boltzgen",),
        target_relpath="boltzgen/boltzgen1_diverse.cudw",
        raw_relpath="boltzgen/boltzgen1_diverse.ckpt",
        url="https://huggingface.co/boltzgen/boltzgen-1/resolve/main/boltzgen1_diverse.ckpt",
        packer="boltzgen",
        needs_torch=True,
        approx_size_mb=1990,
        license_note="MIT (BoltzGen)",
        license_url="https://github.com/HannesStark/boltzgen/blob/main/LICENSE",
    ),
    WeightSpec(
        id="boltzgen1_ifold",
        description="BoltzIF all-atom inverse folding",
        engines=("vprot-boltzgen", "vprot-mpnn", "vprot-boltzif"),
        required_for=("vprot-boltzgen", "vprot-boltzif"),
        target_relpath="boltzgen/boltzgen1_ifold.cudw",
        raw_relpath="boltzgen/boltzgen1_ifold.ckpt",
        url="https://huggingface.co/boltzgen/boltzgen-1/resolve/main/boltzgen1_ifold.ckpt",
        packer="boltzgen",
        needs_torch=True,
        approx_size_mb=13,
        license_note="MIT (BoltzGen)",
        license_url="https://github.com/HannesStark/boltzgen/blob/main/LICENSE",
    ),
    WeightSpec(
        id="boltzgen1_adherence",
        description="BoltzGen-1 all-atom binder diffusion (adherence variant, optional)",
        engines=("vprot-boltzgen",),
        required_for=(),
        target_relpath="boltzgen/boltzgen1_adherence.cudw",
        raw_relpath="boltzgen/boltzgen1_adherence.ckpt",
        url="https://huggingface.co/boltzgen/boltzgen-1/resolve/main/boltzgen1_adherence.ckpt",
        packer="boltzgen",
        needs_torch=True,
        approx_size_mb=1990,
        license_note="MIT (BoltzGen)",
        license_url="https://github.com/HannesStark/boltzgen/blob/main/LICENSE",
    ),
    WeightSpec(
        id="boltzgen_mols",
        description="BoltzGen chemical component dictionary mols/ (optional, for --yaml)",
        engines=("vprot-boltzgen",),
        required_for=(),
        target_relpath="boltzgen/mols",
        raw_relpath="boltzgen/mols.zip",
        url="https://huggingface.co/datasets/boltzgen/inference-data/resolve/main/mols.zip",
        packer="zip_extract",
        is_dir=True,
        needs_torch=False,
        approx_size_mb=80,
        license_note="MIT (BoltzGen inference data)",
        license_url="https://github.com/HannesStark/boltzgen/blob/main/LICENSE",
    ),
    WeightSpec(
        id="alphafold2",
        description="AlphaFold 2 Multimer v3 + PTM parameters (params_model_*.npz)",
        engines=("vprot-bindcraft2", "vprot-germinal", "vprot-germinal-multi", "vprot-af2"),
        required_for=("vprot-bindcraft2", "vprot-germinal", "vprot-germinal-multi", "vprot-af2"),
        target_relpath="alphafold",
        raw_relpath="alphafold/alphafold_params_2022-12-06.tar",
        url="https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar",
        packer="alphafold_tar",
        is_dir=True,
        needs_torch=False,
        approx_size_mb=5300,
        license_note="CC BY 4.0 (Google DeepMind AlphaFold 2)",
        license_url="https://github.com/google-deepmind/alphafold/blob/main/WEIGHTS_LICENSE",
    ),
    WeightSpec(
        id="abmpnn",
        description="AbMPNN antibody-finetuned inverse folding (vProt-Germinal / vProt-Germinal-Multi)",
        engines=("vprot-germinal", "vprot-germinal-multi", "vprot-mpnn", "vprot-abmpnn"),
        required_for=("vprot-germinal", "vprot-germinal-multi", "vprot-abmpnn"),
        target_relpath="germinal/abmpnn.cudw",
        raw_relpath="germinal/abmpnn.pkl",
        local_source="third_party/germinal/colabdesign/colabdesign/mpnn/weights_abmpnn/abmpnn.pkl",
        url="https://raw.githubusercontent.com/SantiagoMille/germinal/main/colabdesign/colabdesign/mpnn/weights_abmpnn/abmpnn.pkl",
        packer="mpnn",
        needs_torch=False,
        approx_size_mb=7,
        license_note="CC BY 4.0 (OPIG AbMPNN, Zenodo 8164693)",
        license_url="https://doi.org/10.5281/zenodo.8164693",
    ),
    WeightSpec(
        id="solublempnn",
        description="SolubleMPNN v_48_020 soluble-protein inverse folding",
        engines=("vprot-solublempnn", "vprot-boltzgen"),
        required_for=("vprot-solublempnn",),
        target_relpath="boltzgen/solublempnn_v48_020.cudw",
        raw_relpath="boltzgen/solublempnn_v_48_020.pt",
        url="https://raw.githubusercontent.com/dauparas/ProteinMPNN/main/soluble_model_weights/v_48_020.pt",
        packer="mpnn",
        needs_torch=True,
        approx_size_mb=7,
        license_note="MIT (ProteinMPNN)",
        license_url="https://github.com/dauparas/ProteinMPNN/blob/main/LICENSE",
    ),
    WeightSpec(
        id="boltz2",
        description="Boltz-2 int8 weight blob consumed by cf-af3 --model=boltz2 (sokrypton/af3-any-model format)",
        engines=("vprot-boltz2", "vprot-boltzgen", "vprot-germinal"),
        required_for=("vprot-boltz2",),
        target_relpath="af3am-boltz2/boltz2.int8.bin.zst",
        raw_relpath=None,
        url="https://huggingface.co/sokrypton/af3-any-model/resolve/ba282d31e471ec044458e8653dcbbe22150ff346/boltz2/boltz2.int8.bin.zst",
        packer="af3_blob",
        needs_torch=False,
        approx_size_mb=465,
        license_note="MIT (Boltz-2 weights; int8 blob via sokrypton/af3-any-model)",
        license_url="https://github.com/jwohlwend/boltz/blob/main/LICENSE",
    ),
)

WEIGHT_BY_ID: dict[str, WeightSpec] = {w.id: w for w in WEIGHT_REGISTRY}


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def default_weights_dir(explicit: Path | str | None = None) -> Path:
    if explicit is not None:
        return Path(explicit)
    env_dir = os.environ.get("VPROT_WEIGHTS_DIR") or os.environ.get("CUDESIGN_WEIGHTS_DIR")
    if env_dir:
        return Path(env_dir)
    repo_w = _repo_root() / "weights"
    if repo_w.is_dir():
        return repo_w
    return Path.cwd() / "weights"


def _normalize_engine_filter(engine: str) -> str:
    key = engine.strip().lower()
    if key in ("all", "vprot-mpnn"):
        return key
    return normalize_engine_name(key)


def select_weights(
    *,
    engine: str = "all",
    artifacts: Sequence[str] | None = None,
    include_optional: bool = False,
) -> list[WeightSpec]:
    """Resolve the ordered list of WeightSpecs matching `--engine` and/or `--artifact`."""
    if artifacts:
        out: list[WeightSpec] = []
        seen: set[str] = set()
        for raw in artifacts:
            aid = raw.strip().lower()
            if aid not in WEIGHT_BY_ID:
                valid = ", ".join(sorted(WEIGHT_BY_ID.keys()))
                raise ValueError(f"Unknown weight artifact {raw!r}. Expected one of: {valid}")
            if aid not in seen:
                seen.add(aid)
                out.append(WEIGHT_BY_ID[aid])
        return out

    eng = _normalize_engine_filter(engine)
    selected: list[WeightSpec] = []
    for spec in WEIGHT_REGISTRY:
        if eng == "all":
            if include_optional or spec.required_for:
                selected.append(spec)
        else:
            if include_optional and eng in spec.engines:
                selected.append(spec)
            elif eng in spec.required_for:
                selected.append(spec)
    return selected


def inspect_weight(spec: WeightSpec, weights_dir: Path) -> dict[str, Any]:
    """Inspect on-disk readiness of a single WeightSpec."""
    target = weights_dir / spec.target_relpath
    raw = (weights_dir / spec.raw_relpath) if spec.raw_relpath else None
    local_src = (_repo_root() / spec.local_source) if spec.local_source else None

    ready = False
    detail = "missing"
    size_bytes = 0

    if spec.id == "alphafold2":
        if target.is_dir():
            npzs = sorted(target.glob("params_model_*.npz"))
            if not npzs and (target / "params").is_dir():
                npzs = sorted((target / "params").glob("params_model_*.npz"))
            if npzs:
                ready = True
                size_bytes = sum(p.stat().st_size for p in npzs)
                detail = f"{len(npzs)} .npz files ({size_bytes / (1024**3):.2f} GiB)"
    elif spec.is_dir:
        if target.is_dir():
            files = [p for p in target.iterdir() if not p.name.startswith(".")]
            if files:
                ready = True
                detail = f"{len(files)} entries"
    else:
        if target.is_file() and target.stat().st_size > 0:
            ready = True
            size_bytes = target.stat().st_size
            detail = f"{size_bytes / (1024**2):.1f} MiB"

    raw_present = bool((raw is not None and raw.is_file()) or (local_src is not None and local_src.is_file()))
    raw_path_str = str(local_src) if (local_src is not None and local_src.is_file()) else (str(raw) if raw else None)

    return {
        "id": spec.id,
        "description": spec.description,
        "engines": list(spec.engines),
        "required_for": list(spec.required_for),
        "ready": ready,
        "detail": detail,
        "target_path": str(target),
        "raw_present": raw_present,
        "raw_path": raw_path_str,
        "url": spec.url,
        "needs_torch": spec.needs_torch,
        "approx_size_mb": spec.approx_size_mb,
        "license": spec.license_note,
        "license_url": spec.license_url,
    }


def weights_status(
    *,
    engine: str = "all",
    weights_dir: Path | str | None = None,
    include_optional: bool = True,
) -> list[dict[str, Any]]:
    wdir = default_weights_dir(weights_dir)
    specs = select_weights(engine=engine, include_optional=include_optional)
    return [inspect_weight(s, wdir) for s in specs]


def _download_file(url: str, dest: Path, *, quiet: bool = False) -> Path:
    """Download `url` atomically to `dest` using stdlib urllib (supports HF_TOKEN)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "vprot-weights-cli/0.2"}
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_token and "huggingface.co" in url:
        headers["Authorization"] = f"Bearer {hf_token}"

    req = urllib.request.Request(url, headers=headers)
    tmp_path = dest.with_name(f".{dest.name}.part")
    try:
        with urllib.request.urlopen(req, timeout=300) as resp, tmp_path.open("wb") as out:
            total = resp.headers.get("Content-Length")
            total_bytes = int(total) if total and total.isdigit() else 0
            written = 0
            last_pct = -10
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                written += len(chunk)
                if not quiet and total_bytes > 0:
                    pct = int(100 * written / total_bytes)
                    if pct >= last_pct + 10:
                        print(
                            f"    downloading {dest.name}: {pct:3d}% ({written / (1024**2):.1f} / {total_bytes / (1024**2):.1f} MiB)",
                            flush=True,
                        )
                        last_pct = pct
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return dest


def _safe_extract_tar(archive: Path, dest_dir: Path, *, only_suffix: str | None = None) -> list[Path]:
    """Safely extract regular files from a tar archive (rejecting path traversal and symlinks)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    extracted: list[Path] = []
    with tarfile.open(archive, "r:*") as tf:
        for member in tf.getmembers():
            if member.isdir():
                continue
            if not member.isfile():
                continue
            rel = Path(member.name)
            if rel.is_absolute() or ".." in rel.parts:
                raise RuntimeError(f"Refusing unsafe tar member path: {member.name!r}")
            if only_suffix and not rel.name.endswith(only_suffix):
                continue
            out_path = (dest_dir / rel.name) if only_suffix else (dest_dir / rel)
            if dest_resolved not in out_path.resolve().parents:
                raise RuntimeError(f"Refusing tar member escaping target dir: {member.name!r}")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                continue
            with tempfile.NamedTemporaryFile(dir=str(out_path.parent), delete=False) as tmp:
                shutil.copyfileobj(src, tmp)
                tmp_p = Path(tmp.name)
            os.replace(tmp_p, out_path)
            extracted.append(out_path)
    return extracted


def _safe_extract_zip(archive: Path, dest_dir: Path) -> list[Path]:
    """Safely extract regular files from a zip archive (rejecting path traversal)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    extracted: list[Path] = []
    with zipfile.ZipFile(archive, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = Path(info.filename)
            if rel.is_absolute() or ".." in rel.parts:
                raise RuntimeError(f"Refusing unsafe zip member path: {info.filename!r}")
            # Strip leading `mols/` if extracting into `weights/boltzgen/mols`
            parts = rel.parts[1:] if (len(rel.parts) > 1 and rel.parts[0] == dest_dir.name) else rel.parts
            out_path = dest_dir / Path(*parts)
            if dest_resolved not in out_path.resolve().parents:
                raise RuntimeError(f"Refusing zip member escaping target dir: {info.filename!r}")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, tempfile.NamedTemporaryFile(dir=str(out_path.parent), delete=False) as tmp:
                shutil.copyfileobj(src, tmp)
                tmp_p = Path(tmp.name)
            os.replace(tmp_p, out_path)
            extracted.append(out_path)
    return extracted


def pack_weight(spec: WeightSpec, raw_path: Path, target_path: Path) -> None:
    """Convert raw checkpoint/archive at `raw_path` into cuDesign runtime format at `target_path`."""
    if not raw_path.is_file():
        raise FileNotFoundError(f"Raw checkpoint not found for '{spec.id}': {raw_path}")

    if spec.needs_torch and importlib.util.find_spec("torch") is None:
        raise ImportError(
            f"Packing '{spec.id}' ({raw_path.name} -> {target_path.name}) requires PyTorch (CPU-only is fine). "
            "Install with: `pip install torch --index-url https://download.pytorch.org/whl/cpu` "
            "or run `cudesign weights setup --download-only` first."
        )

    if spec.packer == "mpnn":
        from vprot.design.mpnn.pack_weights import pack_proteinmpnn

        pack_proteinmpnn(raw_path, target_path)
    elif spec.packer == "rfantibody":
        from vprot.design.rfantibody.pack_weights import inspect_and_pack

        inspect_and_pack(raw_path, target_path)
    elif spec.packer == "boltzgen":
        from vprot.design.boltzgen.pack_weights import pack_boltzgen_checkpoint

        pack_boltzgen_checkpoint(raw_path, target_path)
    elif spec.packer == "alphafold_tar":
        extracted = _safe_extract_tar(raw_path, target_path, only_suffix=".npz")
        if not extracted:
            raise RuntimeError(f"No .npz parameter files found inside {raw_path}")
        print(f"    extracted {len(extracted)} AlphaFold 2 .npz files -> {target_path}")
    elif spec.packer == "zip_extract":
        extracted = _safe_extract_zip(raw_path, target_path)
        if not extracted:
            raise RuntimeError(f"No files extracted from {raw_path}")
        print(f"    extracted {len(extracted)} files -> {target_path}")
    elif spec.packer == "none":
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if raw_path.resolve() != target_path.resolve():
            shutil.copy2(raw_path, target_path)
    elif spec.packer == "af3_blob":
        # colabfold-cpp's fetch.h records the pinned source URL beside the blob
        # (``<dest>/.source``) and refetches when it differs. Mirror that layout so
        # ``cf-af3 --model=boltz2`` accepts our downloaded blob as current.
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if raw_path.resolve() != target_path.resolve():
            shutil.copy2(raw_path, target_path)
        (target_path.parent / ".source").write_text(spec.url, encoding="utf-8")
    else:
        raise ValueError(f"Unknown weight packer: {spec.packer!r}")


def setup_weights(
    *,
    engine: str = "all",
    artifacts: Sequence[str] | None = None,
    weights_dir: Path | str | None = None,
    include_optional: bool = False,
    download_only: bool = False,
    pack_only: bool = False,
    keep_raw: bool = True,
    force: bool = False,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Download and/or pack model weights for one or more cuDesign engines."""
    if download_only and pack_only:
        raise ValueError("--download-only and --pack-only are mutually exclusive.")

    wdir = default_weights_dir(weights_dir)
    specs = select_weights(engine=engine, artifacts=artifacts, include_optional=include_optional)
    actions: list[dict[str, Any]] = []
    printed_notice = False

    for spec in specs:
        status = inspect_weight(spec, wdir)
        target = wdir / spec.target_relpath
        raw = (wdir / spec.raw_relpath) if spec.raw_relpath else target
        local_src = (_repo_root() / spec.local_source) if spec.local_source else None

        if status["ready"] and not force and not download_only:
            actions.append(
                {
                    "id": spec.id,
                    "action": "skip_ready",
                    "target": str(target),
                    "detail": status["detail"],
                    "license": spec.license_note,
                    "license_url": spec.license_url,
                }
            )
            continue

        use_local = local_src is not None and local_src.is_file()
        src_path = local_src if use_local else raw
        need_download = (not pack_only) and (not use_local) and (force or not raw.is_file())
        need_pack = not download_only

        plan = {
            "id": spec.id,
            "action": "dry_run" if dry_run else "setup",
            "download": need_download,
            "url": spec.url if need_download else None,
            "source_path": str(src_path),
            "pack": need_pack,
            "packer": spec.packer if need_pack else None,
            "target": str(target),
            "needs_torch": bool(need_pack and spec.needs_torch),
            "license": spec.license_note,
            "license_url": spec.license_url,
        }
        if dry_run:
            actions.append(plan)
            continue

        if not printed_notice:
            print(
                "[weights] Note: model weights are downloaded from upstream hosts and remain governed by "
                "their respective upstream licenses (not vProt's Apache-2.0 code license).",
                flush=True,
            )
            printed_notice = True

        lic_suffix = f" ({spec.license_url})" if spec.license_url else ""
        if need_download:
            print(
                f"[weights] Downloading {spec.id} (~{spec.approx_size_mb} MB) from {spec.url}\n"
                f"          Upstream license: {spec.license_note}{lic_suffix}",
                flush=True,
            )
            _download_file(spec.url, raw)

        if need_pack:
            if not need_download:
                print(f"[weights] Upstream license for {spec.id}: {spec.license_note}{lic_suffix}", flush=True)
            print(f"[weights] Packing {spec.id} ({src_path.name} -> {target})...", flush=True)
            pack_weight(spec, src_path, target)
            if not keep_raw and not use_local and raw.is_file() and raw.resolve() != target.resolve():
                raw.unlink(missing_ok=True)

        actions.append(plan)
    return actions


def weights_cli_main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="vprot weights",
        description="Inspect, download, and pack model weights for all vProt engines.",
    )
    sub = ap.add_subparsers(dest="subcmd")

    p_stat = sub.add_parser("status", help="List model weights and local readiness")
    p_stat.add_argument(
        "--engine",
        "-e",
        type=str,
        default="all",
        help=(
            "Filter by engine (vprot-rfantibody, vprot-boltzgen, vprot-bindcraft2, vprot-germinal, "
            "vprot-germinal-multi, vprot-mpnn, vprot-solublempnn, vprot-abmpnn, vprot-boltzif, "
            "vprot-relax, vprot-rf2, vprot-boltz2, vprot-af2, or all)"
        ),
    )
    p_stat.add_argument("--weights-dir", type=Path, default=None, help="Root weights directory (default: weights/ or $VPROT_WEIGHTS_DIR)")
    p_stat.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output")

    for name, help_text in (
        ("setup", "Download and pack weights into CUDW / .npz runtime layout"),
        ("pack", "Pack already-downloaded raw checkpoints without network access"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--engine", "-e", type=str, default="all", help="vProt engine ID (default: all)")
        p.add_argument("--artifact", "-a", nargs="+", default=None, help="Specific artifact IDs (e.g. abmpnn rf2_ab alphafold2)")
        p.add_argument("--weights-dir", type=Path, default=None, help="Root weights directory")
        p.add_argument("--include-optional", action="store_true", help="Also include optional weights (e.g. boltzgen1_adherence, boltzgen_mols)")
        if name == "setup":
            p.add_argument("--download-only", action="store_true", help="Only download raw checkpoints without packing")
            p.add_argument("--remove-raw", action="store_true", help="Delete downloaded raw .pt/.ckpt/.tar after packing")
        p.add_argument("--force", action="store_true", help="Re-download/re-pack even if target already exists")
        p.add_argument("--dry-run", action="store_true", help="Show planned actions without downloading or writing files")

    args = ap.parse_args(argv)
    if args.subcmd is None or args.subcmd == "status":
        eng = getattr(args, "engine", "all")
        wdir = getattr(args, "weights_dir", None)
        as_json = getattr(args, "as_json", False)
        try:
            rows = weights_status(engine=eng, weights_dir=wdir, include_optional=True)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        if as_json:
            print(json.dumps(rows, indent=2))
            return 0
        print(f"vProt Weights ({default_weights_dir(wdir)}):")
        print("  Note: model weights remain under their upstream licenses (not vProt's Apache-2.0 code license).")
        for r in rows:
            tag = "READY  " if r["ready"] else ("RAW    " if r["raw_present"] else "MISSING")
            engs = ", ".join(r["engines"])
            lic = r.get("license", "")
            print(f"  [{tag}] {r['id']:20s} | {r['detail']:24s} | {lic:40s} | engines: {engs}")
        return 0

    try:
        actions = setup_weights(
            engine=args.engine,
            artifacts=args.artifact,
            weights_dir=args.weights_dir,
            include_optional=args.include_optional,
            download_only=bool(getattr(args, "download_only", False)),
            pack_only=(args.subcmd == "pack"),
            keep_raw=not bool(getattr(args, "remove_raw", False)),
            force=args.force,
            dry_run=args.dry_run,
        )
    except (ValueError, FileNotFoundError, ImportError, RuntimeError, urllib.error.URLError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    for act in actions:
        if act["action"] == "skip_ready":
            print(f"  [READY]   {act['id']:20s} -> {act['target']} ({act['detail']})")
        elif act["action"] == "dry_run":
            dl = f"download({act['url']})" if act["download"] else f"local({act['source_path']})"
            pk = f"pack({act['packer']})" if act["pack"] else "no-pack"
            lic = act.get("license", "")
            print(f"  [DRY-RUN] {act['id']:20s} | {lic} | {dl} -> {pk} -> {act['target']}")
        else:
            print(f"  [DONE]    {act['id']:20s} -> {act['target']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(weights_cli_main())
