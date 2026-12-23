"""CPU unit tests for unmodified TurboCraft2 and FreeBindCraft submodule hub integration."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

import vprot
from vprot.cli import main as cli_main
from vprot.design.freebindcraft import (
    find_freebindcraft_root,
    probe_freebindcraft,
    run_freebindcraft,
)
from vprot.design.turbocraft2 import (
    find_turbocraft2_root,
    probe_turbocraft2,
    run_turbocraft2,
)
from vprot.hub import ENGINE_ALIASES, list_engines, normalize_engine_name
from vprot.serve.vram_manager import DEFAULT_MODEL_SPECS
from vprot.weights import select_weights


def _make_fake_af2_weights(root: Path) -> Path:
    af2 = root / "alphafold"
    af2.mkdir(parents=True, exist_ok=True)
    (af2 / "params_model_1_multimer_v3.npz").write_bytes(b"NPZ")
    return root


def _make_fake_turbocraft2(root: Path) -> Path:
    sub = root / "TurboCraft2"
    (sub / "bindcraft").mkdir(parents=True, exist_ok=True)
    (sub / "bindcraft.py").write_text("# stub\n", encoding="utf-8")
    (sub / "examples").mkdir(parents=True, exist_ok=True)
    (sub / "examples" / "pdl1.json").write_text(json.dumps({"target": "hPDL1"}), encoding="utf-8")
    return sub


def _make_fake_freebindcraft(root: Path) -> Path:
    sub = root / "FreeBindCraft"
    (sub / "functions").mkdir(parents=True, exist_ok=True)
    (sub / "bindcraft.py").write_text("# stub\n", encoding="utf-8")
    (sub / "settings_target").mkdir(parents=True, exist_ok=True)
    (sub / "settings_target" / "ubq.json").write_text(
        json.dumps({"design_path": "old", "binder_name": "UBQ", "number_of_final_designs": 5}),
        encoding="utf-8",
    )
    (sub / "settings_advanced").mkdir(parents=True, exist_ok=True)
    (sub / "settings_advanced" / "default_4stage_multimer.json").write_text(
        json.dumps({"af_params_dir": "", "design_algorithm": "4stage"}),
        encoding="utf-8",
    )
    return sub


def test_registration_cli_only_and_weights_mapping(tmp_path: Path, capsys) -> None:
    assert ENGINE_ALIASES["vprot-turbocraft2"] == "vprot-turbocraft2"
    assert ENGINE_ALIASES["vprot-freebindcraft"] == "vprot-freebindcraft"
    assert normalize_engine_name("vprot-turbocraft2") == "vprot-turbocraft2"
    assert normalize_engine_name("vprot-freebindcraft") == "vprot-freebindcraft"

    # Hosting-restricted SAL engines must NOT be registered as hosted HTTP server models
    assert "vprot-turbocraft2" not in DEFAULT_MODEL_SPECS
    assert "vprot-freebindcraft" not in DEFAULT_MODEL_SPECS

    w_dir = _make_fake_af2_weights(tmp_path / "weights")
    engines = list_engines(weights_dir=w_dir)
    assert "vprot-turbocraft2" in engines
    assert "vprot-freebindcraft" in engines
    assert engines["vprot-turbocraft2"]["weights"]["alphafold_npz_count"] == 1
    assert engines["vprot-freebindcraft"]["weights"]["alphafold_npz_count"] == 1
    assert engines["vprot-turbocraft2"]["upstream"] == "https://github.com/cytokineking/TurboCraft2"
    assert engines["vprot-freebindcraft"]["upstream"] == "https://github.com/cytokineking/FreeBindCraft"

    # Shared AF2 weight setup selection
    assert [w.id for w in select_weights(engine="vprot-turbocraft2")] == ["alphafold2"]
    assert [w.id for w in select_weights(engine="vprot-freebindcraft")] == ["alphafold2"]

    assert cli_main(["engines", "--weights-dir", str(w_dir)]) == 0
    out = capsys.readouterr().out
    assert "vprot-turbocraft2 [" in out
    assert "vprot-freebindcraft [" in out


def test_readiness_present_and_missing_hints(tmp_path: Path, monkeypatch) -> None:
    # Actual repo submodules should be initialized and detected
    assert find_turbocraft2_root() is not None
    assert find_freebindcraft_root() is not None

    w_dir = _make_fake_af2_weights(tmp_path / "weights")
    tc_ok = probe_turbocraft2(weights_dir=w_dir)
    fbc_ok = probe_freebindcraft(weights_dir=w_dir)
    assert tc_ok["ready"] is True
    assert fbc_ok["ready"] is True
    assert "hint" not in tc_ok
    assert "hint" not in fbc_ok

    # Simulate missing submodules and verify clear init hints
    empty_repo = tmp_path / "empty_repo"
    empty_repo.mkdir()
    monkeypatch.setattr("vprot.design.turbocraft2.runner._repo_root", lambda: empty_repo)
    monkeypatch.setattr("vprot.design.freebindcraft.runner._repo_root", lambda: empty_repo)
    monkeypatch.delenv("VPROT_TURBOCRAFT2_DIR", raising=False)
    monkeypatch.delenv("VPROT_FREEBINDCRAFT_DIR", raising=False)
    monkeypatch.chdir(empty_repo)

    tc_missing = probe_turbocraft2(weights_dir=w_dir)
    fbc_missing = probe_freebindcraft(weights_dir=w_dir)
    assert tc_missing["ready"] is False
    assert "git submodule update --init third_party/TurboCraft2" in tc_missing["hint"]
    assert fbc_missing["ready"] is False
    assert "git submodule update --init third_party/FreeBindCraft" in fbc_missing["hint"]

    with pytest.raises(FileNotFoundError, match="git submodule update --init third_party/TurboCraft2"):
        run_turbocraft2(out_dir=tmp_path / "o1", settings="examples/pdl1.json", dry_run=False)
    with pytest.raises(FileNotFoundError, match="git submodule update --init third_party/FreeBindCraft"):
        run_freebindcraft(out_dir=tmp_path / "o2", settings="settings_target/ubq.json", dry_run=False)


def test_turbocraft2_dry_run_and_mocked_live_run(tmp_path: Path, monkeypatch, capsys) -> None:
    sub = _make_fake_turbocraft2(tmp_path)
    w_dir = _make_fake_af2_weights(tmp_path / "weights")
    out_dir = tmp_path / "out_tc2"
    monkeypatch.setenv("VPROT_TURBOCRAFT2_DIR", str(sub))

    # Dry-run via `vprot run` CLI
    rc = cli_main(
        [
            "run",
            "--engine",
            "vprot-turbocraft2",
            "--settings",
            "examples/pdl1.json",
            "--modality",
            "VHH",
            "--core",
            "benchmark",
            "--early-exit",
            "safe",
            "--mol1",
            "--num-designs",
            "4",
            "--seed",
            "17",
            "--weights-dir",
            str(w_dir),
            "--out-dir",
            str(out_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "engine=vprot-turbocraft2" in stdout
    assert "design" in stdout
    assert "--modality VHH" in stdout
    assert "--core benchmark" in stdout
    assert "--early-exit safe" in stdout
    assert "--mol1" in stdout
    assert "BINDCRAFT_AF2_PARAMS" in stdout

    # Mocked live run parses ranked CSV and writes vprot_run.json
    captured: dict[str, object] = {}

    def fake_run(cmd, cwd=None, env=None, check=False):
        captured["cmd"] = list(cmd)
        captured["cwd"] = cwd
        captured["env"] = dict(env or {})
        ranked = out_dir / "3_Ranked" / "!_Ranked.csv"
        ranked.parent.mkdir(parents=True, exist_ok=True)
        ranked.write_text("Design,Sequence,i_pTM,i_pDAE\ntc2_0,ACDEFGH,0.89,0.84\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("vprot.design.turbocraft2.runner.subprocess.run", fake_run)
    res = vprot.run(
        "vprot-turbocraft2",
        out_dir=out_dir,
        weights_dir=w_dir,
        settings="examples/pdl1.json",
        modality="VHH",
        num_designs=2,
        seed=7,
    )
    assert res.engine == "vprot-turbocraft2"
    assert res.exit_code == 0
    assert captured["cwd"] == str(sub.resolve())
    assert captured["env"]["BINDCRAFT_AF2_PARAMS"] == str(w_dir / "alphafold")
    assert captured["env"]["BINDCRAFT_WEIGHTS"] == str(w_dir)
    assert "design" in captured["cmd"]
    assert "number_of_final_designs=2" in captured["cmd"]
    assert "campaign_seed=7" in captured["cmd"]
    assert len(res.candidates) == 1
    assert res.candidates[0]["design_id"] == "tc2_0"
    assert res.candidates[0]["scores"]["i_pTM"] == pytest.approx(0.89)
    assert (out_dir / "vprot_run.json").is_file()


def test_freebindcraft_dry_run_and_mocked_live_run(tmp_path: Path, monkeypatch, capsys) -> None:
    sub = _make_fake_freebindcraft(tmp_path)
    w_dir = _make_fake_af2_weights(tmp_path / "weights")
    out_dir = tmp_path / "out_fbc"
    monkeypatch.setenv("VPROT_FREEBINDCRAFT_DIR", str(sub))

    # Dry-run via `vprot run` CLI
    rc = cli_main(
        [
            "run",
            "--engine",
            "vprot-freebindcraft",
            "--settings",
            "settings_target/ubq.json",
            "--backend",
            "tmol",
            "--early-exit",
            "safe",
            "--max-attempts",
            "2",
            "--rank-by",
            "ipSAE",
            "--mol1",
            "--seed",
            "11",
            "--weights-dir",
            str(w_dir),
            "--out-dir",
            str(out_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "engine=vprot-freebindcraft" in stdout
    assert "--backend tmol" in stdout
    assert "--no-pyrosetta" in stdout
    assert "--early-exit safe" in stdout
    assert "--max-attempts 2" in stdout
    assert "--rank-by ipSAE" in stdout
    assert "--mol1" in stdout
    assert not (out_dir / "effective_settings.json").exists()

    # Mocked live run writes effective_settings.json & effective_advanced.json with shared AF2 dir
    captured: dict[str, object] = {}

    def fake_run(cmd, cwd=None, env=None, check=False):
        captured["cmd"] = list(cmd)
        captured["cwd"] = cwd
        captured["env"] = dict(env or {})
        (out_dir / "final_design_stats.csv").write_text(
            "Design,Sequence,Average_i_pTM,ipSAE\nfbc_0,MKTAYI,0.91,0.87\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("vprot.design.freebindcraft.runner.subprocess.run", fake_run)
    res = vprot.run(
        "vprot-freebindcraft",
        out_dir=out_dir,
        weights_dir=w_dir,
        settings="settings_target/ubq.json",
        backend="openmm",
        num_designs=3,
        max_attempts=4,
    )
    assert res.engine == "vprot-freebindcraft"
    assert res.exit_code == 0
    assert captured["cwd"] == str(sub.resolve())
    eff_settings = json.loads((out_dir / "effective_settings.json").read_text(encoding="utf-8"))
    eff_advanced = json.loads((out_dir / "effective_advanced.json").read_text(encoding="utf-8"))
    assert eff_settings["design_path"] == str(out_dir.resolve())
    assert eff_settings["number_of_final_designs"] == 3
    assert eff_advanced["af_params_dir"] == str(w_dir / "alphafold")
    assert len(res.candidates) == 1
    assert res.candidates[0]["design_id"] == "fbc_0"
    assert res.candidates[0]["scores"]["ipSAE"] == pytest.approx(0.87)
    assert (out_dir / "vprot_run.json").is_file()


def test_cli_direct_passthrough(tmp_path: Path, monkeypatch) -> None:
    sub_tc = _make_fake_turbocraft2(tmp_path)
    sub_fbc = _make_fake_freebindcraft(tmp_path)
    monkeypatch.setenv("VPROT_TURBOCRAFT2_DIR", str(sub_tc))
    monkeypatch.setenv("VPROT_FREEBINDCRAFT_DIR", str(sub_fbc))

    calls: list[tuple[list[str], str]] = []

    def fake_run(cmd, cwd=None, env=None, check=False):
        calls.append((list(cmd), str(cwd)))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("vprot.design.turbocraft2.runner.subprocess.run", fake_run)
    monkeypatch.setattr("vprot.design.freebindcraft.runner.subprocess.run", fake_run)

    assert cli_main(["turbocraft2", "design", "--help"]) == 0
    assert cli_main(["freebindcraft", "--help"]) == 0
    assert calls[0][0][-2:] == ["design", "--help"]
    assert calls[0][1] == str(sub_tc.resolve())
    assert calls[1][0][-1] == "--help"
    assert calls[1][1] == str(sub_fbc.resolve())


def test_submodules_and_license_notices_present() -> None:
    repo = Path(__file__).resolve().parents[1]
    gitmodules = (repo / ".gitmodules").read_text(encoding="utf-8")
    assert "https://github.com/cytokineking/TurboCraft2.git" in gitmodules
    assert "https://github.com/cytokineking/FreeBindCraft.git" in gitmodules
    assert "third_party/TurboCraft2" in gitmodules
    assert "third_party/FreeBindCraft" in gitmodules

    notice = (repo / "NOTICE").read_text(encoding="utf-8")
    assert "https://github.com/cytokineking/TurboCraft2" in notice
    assert "https://github.com/cytokineking/FreeBindCraft" in notice
    assert "Ariax Bio Source-Available License 1.0" in notice
    assert "third_party/TurboCraft2" in notice
    assert "third_party/FreeBindCraft" in notice

    licensing = (repo / "docs" / "licensing.md").read_text(encoding="utf-8")
    assert "cytokineking/TurboCraft2" in licensing
    assert "cytokineking/FreeBindCraft" in licensing
    assert "Ariax Bio Source-Available License 1.0" in licensing

    readme = (repo / "README.md").read_text(encoding="utf-8")
    assert "vprot-turbocraft2" in readme
    assert "vprot-freebindcraft" in readme
    assert "https://github.com/cytokineking/TurboCraft2" in readme
    assert "https://github.com/cytokineking/FreeBindCraft" in readme
