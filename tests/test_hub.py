"""Unit tests for the unified cuDesign Hub (`vprot.hub` and `cudesign run` / `cudesign engines`)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import vprot
from vprot.cli import main as cli_main
from vprot.hub import DesignResult, EngineSpec, list_engines, parse_quiver_scores, register_engine


def _make_fake_weights(root: Path) -> Path:
    (root / "rfantibody").mkdir(parents=True, exist_ok=True)
    for name in ("rfdiffusion_ab.cudw", "proteinmpnn_v48_020.cudw", "rf2_ab.cudw"):
        (root / "rfantibody" / name).write_bytes(b"CUDW")
    (root / "boltzgen").mkdir(parents=True, exist_ok=True)
    for name in ("boltzgen1_diverse.cudw", "boltzgen1_ifold.cudw"):
        (root / "boltzgen" / name).write_bytes(b"CUDW")
    (root / "af3am-boltz2").mkdir(parents=True, exist_ok=True)
    (root / "af3am-boltz2" / "boltz2.int8.bin.zst").write_bytes(b"BLOB")
    (root / "alphafold").mkdir(parents=True, exist_ok=True)
    (root / "alphafold" / "params_model_1_multimer_v3.npz").write_bytes(b"NPZ")
    return root


def test_top_level_exports_and_engines_cli(capsys, tmp_path: Path) -> None:
    assert callable(vprot.run)
    assert callable(vprot.list_engines)
    w_dir = _make_fake_weights(tmp_path / "weights")

    engines = list_engines(weights_dir=w_dir)
    assert set(engines.keys()) >= {"vprot-rfantibody", "vprot-boltzgen", "vprot-bindcraft2"}
    assert engines["vprot-rfantibody"]["weights"]["rfdiffusion_ab"] is True
    assert engines["vprot-boltzgen"]["weights"]["boltzgen1_diverse"] is True
    assert engines["vprot-bindcraft2"]["weights"]["alphafold_npz_count"] == 1

    assert cli_main(["engines", "--weights-dir", str(w_dir)]) == 0
    out = capsys.readouterr().out
    assert "vprot-rfantibody [" in out
    assert "vprot-boltzgen [" in out
    assert "vprot-bindcraft2 [" in out

    assert cli_main(["engines", "--weights-dir", str(w_dir), "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert set(parsed.keys()) >= {"vprot-rfantibody", "vprot-boltzgen", "vprot-bindcraft2"}


def test_parse_quiver_scores_ranks_by_plddt_and_ipae(tmp_path: Path) -> None:
    qv = tmp_path / "designs.qv"
    qv.write_text(
        "QV_TAG d0_s0\n"
        "QV_SCORE d0_s0 rfdiff_pLDDT=0.95|RF2_pLDDT=0.81|i_pAE=7.2\n"
        "ATOM      1  N   ALA H   1       0.000   0.000   0.000  1.00  0.00           N\n"
        "QV_TAG d0_s1\n"
        "QV_SCORE d0_s1 rfdiff_pLDDT=0.98|RF2_pLDDT=0.92|i_pAE=4.1\n"
        "QV_TAG d1_s0\n"
        "QV_SCORE d1_s0 rfdiff_pLDDT=0.96|RF2_pLDDT=0.92|i_pAE=3.5\n"
    )
    cands = parse_quiver_scores(qv)
    assert [c["design_id"] for c in cands] == ["d1_s0", "d0_s1", "d0_s0"]
    assert cands[0]["scores"]["RF2_pLDDT"] == pytest.approx(0.92)
    assert cands[0]["scores"]["i_pAE"] == pytest.approx(3.5)


def test_hub_rfantibody_run_and_dry_run(tmp_path: Path, monkeypatch) -> None:
    from vprot import hub

    w_dir = _make_fake_weights(tmp_path / "weights")
    out_dir = tmp_path / "out_rfab"
    captured: list[list[str]] = []

    def fake_run(cmd, check=False, **kw):
        captured.append(list(cmd))
        qv_path = Path(cmd[cmd.index("--out-quiver") + 1])
        qv_path.write_text(
            "QV_TAG ab_0\n"
            "QV_SCORE ab_0 RF2_pLDDT=0.895|i_pAE=4.8\n"
        )
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(hub, "find_native_binary", lambda _n: tmp_path / "vprot-rfab")
    monkeypatch.setattr(hub.subprocess, "run", fake_run)

    # Dry-run defaults to --fast and resolves weights automatically without running subprocess
    dry = vprot.run(
        "vprot-rfantibody",
        out_dir=out_dir,
        weights_dir=w_dir,
        target=tmp_path / "tgt.pdb",
        framework=tmp_path / "fw.pdb",
        design_loops="H1:7,H2:6,H3:5-13",
        hotspots="T305,T456",
        num_designs=2,
        dry_run=True,
    )
    assert dry.dry_run is True
    assert dry.engine == "vprot-rfantibody"
    assert dry.precision == "fast"
    assert "--fast" in dry.command
    assert "--exact" not in dry.command
    assert captured == []

    # Live mocked execution with --exact
    res = vprot.run(
        "vprot-rfantibody",
        out_dir=out_dir,
        precision="exact",
        weights_dir=w_dir,
        target=tmp_path / "tgt.pdb",
        framework=tmp_path / "fw.pdb",
        design_loops="H1:7,H2:6,H3:5-13",
        num_designs=2,
        seqs_per_design=3,
        steps=50,
        recycles=10,
    )
    assert res.exit_code == 0
    assert res.precision == "exact"
    assert "--exact" in captured[-1]
    assert "--fast" not in captured[-1]
    assert captured[-1][captured[-1].index("--num-designs") + 1] == "2"
    assert captured[-1][captured[-1].index("--seqs-per-design") + 1] == "3"
    assert len(res.candidates) == 1
    assert res.candidates[0]["design_id"] == "ab_0"
    assert (out_dir / "vprot_run.json").is_file()


def test_hub_boltzgen_run_and_cli_config_override(tmp_path: Path, monkeypatch, capsys) -> None:
    from vprot.design.boltzgen import pipeline as bg_pipe

    w_dir = _make_fake_weights(tmp_path / "weights")
    fixture = tmp_path / "fix_3ivq"
    fixture.mkdir()
    out_dir = tmp_path / "out_bg"
    calls: list[dict] = []

    def fake_pipeline(**kwargs):
        calls.append(kwargs)
        return {
            "mode": "bf16-fast" if kwargs["fast_mode"] else "fp32-exact",
            "timing_ms": {"total": 1200.0},
            "gpu_used_mib": 4500.0,
            "candidates": [{"design_id": "d0000_s00", "chains": {"0": "ACDE"}}],
        }

    monkeypatch.setattr(bg_pipe, "run_boltzgen_pipeline", fake_pipeline)

    cfg_path = tmp_path / "job.json"
    cfg_path.write_text(
        json.dumps(
            {
                "engine": "vprot-boltzgen",
                "out_dir": str(out_dir),
                "weights_dir": str(w_dir),
                "fixture": str(fixture),
                "num_designs": 4,
                "batch_size": 4,
                "steps": 50,
                "refold": True,
            }
        )
    )

    # CLI overrides --exact and --num-designs 8 on top of job.json
    rc = cli_main(["run", "--config", str(cfg_path), "--exact", "--num-designs", "8"])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "engine=vprot-boltzgen" in stdout and "precision=exact" in stdout
    assert len(calls) == 1
    assert calls[0]["fast_mode"] is False
    assert calls[0]["num_designs"] == 8
    assert calls[0]["batch_size"] == 4
    assert calls[0]["refold"] is True
    assert calls[0]["boltz2_weights"] == w_dir
    summary = json.loads((out_dir / "vprot_run.json").read_text())
    assert summary["engine"] == "vprot-boltzgen"
    assert summary["precision"] == "exact"
    assert len(summary["candidates"]) == 1


def test_hub_bindcraft2_precision_env_and_csv_parsing(tmp_path: Path, monkeypatch) -> None:
    w_dir = _make_fake_weights(tmp_path / "weights")
    settings = tmp_path / "pdl1.json"
    settings.write_text(json.dumps({"design_path": "/old", "number_of_final_designs": 10, "seed": 1}))
    out_dir = tmp_path / "out_bc2"

    seen: dict[str, object] = {}

    def fake_bc2_main(argv: list[str]) -> int:
        seen["argv"] = list(argv)
        seen["bf16"] = os.environ.get("BC2_CUDA_BF16")
        seen["weights"] = os.environ.get("BINDCRAFT_WEIGHTS")
        eff = Path(argv[argv.index("--settings") + 1])
        seen["eff_cfg"] = json.loads(eff.read_text())
        (out_dir / "final_design_stats.csv").write_text(
            "Design,Sequence,Average_i_pTM,Average_pLDDT\n"
            "bc_0,ACDEFGH,0.88,0.93\n"
        )
        return 0

    fake_bc2_pkg = SimpleNamespace(cli=SimpleNamespace(main=fake_bc2_main))
    monkeypatch.setitem(sys.modules, "vprot.design.bindcraft2", fake_bc2_pkg)
    monkeypatch.setitem(sys.modules, "vprot.design.bindcraft2.cli", fake_bc2_pkg.cli)
    monkeypatch.delenv("BC2_CUDA_BF16", raising=False)

    res = vprot.run(
        "vprot-bindcraft2",
        out_dir=out_dir,
        precision="exact",
        weights_dir=w_dir,
        settings=settings,
        num_designs=3,
        seed=99,
    )
    assert res.engine == "vprot-bindcraft2"
    assert res.precision == "exact"
    assert seen["bf16"] == "0"
    assert seen["weights"] == str(w_dir)
    assert seen["eff_cfg"]["design_path"] == str(out_dir)
    assert seen["eff_cfg"]["number_of_final_designs"] == 3
    assert seen["eff_cfg"]["seed"] == 99
    assert "BC2_CUDA_BF16" not in os.environ
    assert len(res.candidates) == 1
    assert res.candidates[0]["design_id"] == "bc_0"
    assert res.candidates[0]["scores"]["Average_i_pTM"] == pytest.approx(0.88)


def test_hub_extensible_register_engine_and_error_handling(tmp_path: Path) -> None:
    def dummy_runner(*, out_dir: Path, precision: str, weights_dir, dry_run: bool, tag: str = "ok") -> DesignResult:
        return DesignResult(
            engine="dummy_test",
            out_dir=out_dir,
            precision=precision,
            exit_code=0,
            elapsed_sec=0.01,
            dry_run=dry_run,
            metadata={"tag": tag},
        )

    register_engine(
        EngineSpec(
            name="dummy_test",
            aliases=("dt",),
            description="Test custom engine plugin",
            modalities=("test",),
            runner=dummy_runner,
        )
    )
    try:
        res = vprot.run("dt", out_dir=tmp_path / "dummy", tag="germinal-ready")
        assert res.engine == "dummy_test"
        assert res.precision == "fast"
        assert res.metadata["tag"] == "germinal-ready"
    finally:
        from vprot import hub

        hub._ENGINE_REGISTRY.pop("dummy_test", None)
        hub.ENGINE_ALIASES.pop("dummy_test", None)
        hub.ENGINE_ALIASES.pop("dt", None)

    with pytest.raises(ValueError, match="Unknown engine"):
        vprot.run("nonexistent", out_dir=tmp_path)
    with pytest.raises(ValueError, match="Unknown engine"):
        vprot.run("rfantibody", out_dir=tmp_path)
    with pytest.raises(ValueError, match="precision must be"):
        vprot.run("vprot-rfantibody", out_dir=tmp_path, precision="fp8")
