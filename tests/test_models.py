"""Tests for the expanded vProt model families exposed through the unified Hub."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import vprot
from vprot import hub
from vprot.cli import main as cli_main
from vprot.hub import list_engines, normalize_engine_name
from vprot.weights import WEIGHT_BY_ID, select_weights

NEW_ENGINES = (
    "vprot-mpnn",
    "vprot-solublempnn",
    "vprot-abmpnn",
    "vprot-boltzif",
    "vprot-relax",
    "vprot-rf2",
    "vprot-af2",
    "vprot-boltz2",
)


def _make_weights(root: Path) -> Path:
    files = {
        "rfantibody/rfdiffusion_ab.cudw": b"CUDW",
        "rfantibody/proteinmpnn_v48_020.cudw": b"CUDW",
        "rfantibody/rf2_ab.cudw": b"CUDW",
        "boltzgen/boltzgen1_diverse.cudw": b"CUDW",
        "boltzgen/boltzgen1_ifold.cudw": b"CUDW",
        "boltzgen/solublempnn_v48_020.cudw": b"CUDW",
        "germinal/abmpnn.cudw": b"CUDW",
        "af3am-boltz2/boltz2.int8.bin.zst": b"BLOB",
        "alphafold/params_model_1_multimer_v3.npz": b"NPZ",
    }
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return root


def test_new_engines_registered_and_listed(tmp_path: Path) -> None:
    w_dir = _make_weights(tmp_path / "weights")
    engines = list_engines(weights_dir=w_dir)
    for name in NEW_ENGINES:
        assert name in engines, f"{name} missing from engine registry"
        assert normalize_engine_name(name) == name
    # Aliases work too
    assert normalize_engine_name("mpnn") == "vprot-mpnn"
    assert normalize_engine_name("solublempnn") == "vprot-solublempnn"
    assert normalize_engine_name("abmpnn") == "vprot-abmpnn"
    assert normalize_engine_name("boltzif") == "vprot-boltzif"
    assert normalize_engine_name("relax") == "vprot-relax"
    assert normalize_engine_name("rf2") == "vprot-rf2"
    assert normalize_engine_name("af2") == "vprot-af2"
    assert normalize_engine_name("boltz2") == "vprot-boltz2"


def test_weights_registry_covers_new_models() -> None:
    assert "solublempnn" in WEIGHT_BY_ID
    assert "boltz2" in WEIGHT_BY_ID
    assert WEIGHT_BY_ID["boltz2"].target_relpath == "af3am-boltz2/boltz2.int8.bin.zst"
    assert WEIGHT_BY_ID["boltz2"].url.endswith("/boltz2/boltz2.int8.bin.zst")
    for spec in WEIGHT_BY_ID.values():
        assert spec.license_note and spec.license_url
        assert spec.url

    assert [w.id for w in select_weights(engine="vprot-solublempnn")] == ["solublempnn"]
    assert [w.id for w in select_weights(engine="vprot-abmpnn")] == ["abmpnn"]
    assert [w.id for w in select_weights(engine="vprot-boltzif")] == ["boltzgen1_ifold"]
    assert [w.id for w in select_weights(engine="vprot-rf2")] == ["rf2_ab"]
    assert [w.id for w in select_weights(engine="vprot-af2")] == ["alphafold2"]
    assert [w.id for w in select_weights(engine="vprot-boltz2")] == ["boltz2"]


def test_dry_run_commands_for_every_new_engine(tmp_path: Path) -> None:
    w_dir = _make_weights(tmp_path / "weights")
    pdb = tmp_path / "input.pdb"
    pdb.write_text("ATOM\n")
    cases = {
        "vprot-mpnn": {"pdb": pdb, "num_seqs": 4},
        "vprot-solublempnn": {"pdb": pdb, "num_seqs": 4},
        "vprot-abmpnn": {
            "pdbs": [pdb, pdb],
            "design_positions": "26-36",
            "binder_chain": "B",
        },
        "vprot-boltzif": {"fixture": tmp_path / "fixture", "M": 160, "N": 10},
        "vprot-relax": {"pdb": pdb, "out_pdb": tmp_path / "relaxed.pdb", "score": True},
        "vprot-rf2": {"pdb": pdb, "out_pdb": tmp_path / "rf2.pdb"},
        "vprot-af2": {"sequences": ["ACDE", "FGHI"]},
        "vprot-boltz2": {"sequences": ["ACDE"]},
    }
    for engine, kwargs in cases.items():
        precision = "fast" if engine == "vprot-relax" else "exact"
        res = vprot.run(
            engine,
            out_dir=tmp_path / f"out_{engine}",
            weights_dir=w_dir,
            precision=precision,
            dry_run=True,
            **kwargs,
        )
        assert res.engine == engine
        assert res.dry_run is True
        assert res.exit_code == 0
        assert res.command


def test_cli_dry_run_new_engines(tmp_path: Path, capsys) -> None:
    w_dir = _make_weights(tmp_path / "weights")
    pdb = tmp_path / "input.pdb"
    pdb.write_text("ATOM\n")

    rc = cli_main(
        [
            "run",
            "--engine",
            "vprot-mpnn",
            "--pdb",
            str(pdb),
            "--num-seqs",
            "3",
            "--out-dir",
            str(tmp_path / "out"),
            "--weights-dir",
            str(w_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "engine=vprot-mpnn" in out
    assert "vprot-mpnn serve" in out

    rc = cli_main(
        [
            "run",
            "--engine",
            "vprot-relax",
            "--pdb",
            str(pdb),
            "--out-pdb",
            str(tmp_path / "relaxed.pdb"),
            "--score",
            "--amber-de",
            "--out-dir",
            str(tmp_path / "out_relax"),
            "--weights-dir",
            str(w_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "engine=vprot-relax" in out
    assert "--pdb=" in out

    rc = cli_main(
        [
            "run",
            "--engine",
            "vprot-boltz2",
            "--sequences",
            json.dumps(["ACDE"]),
            "--out-dir",
            str(tmp_path / "out_b2"),
            "--weights-dir",
            str(w_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "engine=vprot-boltz2" in out
    assert "--model=boltz2" in out


def test_mpnn_live_request_and_candidates(tmp_path: Path, monkeypatch) -> None:
    w_dir = _make_weights(tmp_path / "weights")
    pdb = tmp_path / "state.pdb"
    pdb.write_text("ATOM\n")
    captured: dict[str, object] = {}

    monkeypatch.setattr(hub, "find_native_binary", lambda _name: tmp_path / "vprot-mpnn")

    def fake_daemon(cmd, request, **_kw):
        captured["cmd"] = list(cmd)
        captured["request"] = dict(request)
        return {
            "id": "hub-1",
            "ok": True,
            "num_states": 2,
            "binder_len": 11,
            "num_seqs": 2,
            "elapsed_ms": 12.5,
            "native_seq": "AAAAAAAAAAA",
            "sequences": [
                {"sample": 0, "seq": "ACDEFGHIKLM", "score": 0.25, "seqid": 0.5, "state_scores": [0.3, 0.2]},
                {"sample": 1, "seq": "ACDEFGHIKLN", "score": 0.35, "seqid": 0.4, "state_scores": [0.4, 0.3]},
            ],
        }

    monkeypatch.setattr(hub, "_run_native_daemon", fake_daemon)

    res = vprot.run(
        "vprot-abmpnn",
        out_dir=tmp_path / "out_ab",
        weights_dir=w_dir,
        pdbs=[pdb, pdb],
        design_positions="26-36",
        binder_chain="B",
        num_seqs=2,
        temp=0.1,
        seed=7,
    )
    req = captured["request"]
    assert req["op"] == "multistate"
    assert req["pdbs"] == [str(pdb), str(pdb)]
    assert req["design_positions"] == "26-36"
    assert req["binder_chain"] == "B"
    assert req["num_seqs"] == 2
    assert req["seed"] == 7
    assert res.engine == "vprot-abmpnn"
    assert len(res.candidates) == 2
    assert res.candidates[0]["sequence"] == "ACDEFGHIKLM"
    assert res.candidates[0]["scores"]["score"] == pytest.approx(0.25)
    assert (tmp_path / "out_ab" / "designs.json").is_file()
    assert (tmp_path / "out_ab" / "vprot_run.json").is_file()


def test_boltzif_and_rf2_live_requests(tmp_path: Path, monkeypatch) -> None:
    w_dir = _make_weights(tmp_path / "weights")
    pdb = tmp_path / "complex.pdb"
    pdb.write_text("ATOM\n")
    requests: list[dict] = []

    monkeypatch.setattr(hub, "find_native_binary", lambda _name: tmp_path / "bin")

    def fake_daemon(cmd, request, **_kw):
        requests.append(dict(request))
        if request["op"] == "ifold":
            return {
                "id": "hub-1",
                "ok": True,
                "M": 160,
                "N": 10,
                "elapsed_ms": 5.0,
                "sequences": [{"sample": 0, "seq": "ACDEFGHIKL"}, {"sample": 1, "seq": "ACDEFGHIKM"}],
            }
        return {
            "id": "hub-1",
            "ok": True,
            "L": 100,
            "plddt": 0.91,
            "i_pae": 4.2,
            "best_cycle": 1,
            "elapsed_ms": 80.0,
            "rf2_graph_hits": 2,
        }

    monkeypatch.setattr(hub, "_run_native_daemon", fake_daemon)

    ifold = vprot.run(
        "vprot-boltzif",
        out_dir=tmp_path / "out_if",
        weights_dir=w_dir,
        fixture=tmp_path / "fixture",
        M=160,
        N=10,
        num_seqs=2,
        greedy=True,
    )
    assert requests[-1]["op"] == "ifold"
    assert requests[-1]["M"] == 160 and requests[-1]["N"] == 10
    assert requests[-1]["greedy"] is True
    assert len(ifold.candidates) == 2

    rf2 = vprot.run(
        "vprot-rf2",
        out_dir=tmp_path / "out_rf2",
        weights_dir=w_dir,
        pdb=pdb,
        out_pdb=tmp_path / "rf2.pdb",
        recycles=4,
    )
    assert requests[-1]["op"] == "rf2"
    assert requests[-1]["recycles"] == 4
    assert rf2.candidates[0]["scores"]["plddt"] == pytest.approx(0.91)
    assert rf2.artifacts["pdb"] == str(tmp_path / "rf2.pdb")


def test_relax_live_uses_biophysics(tmp_path: Path, monkeypatch) -> None:
    w_dir = _make_weights(tmp_path / "weights")
    pdb = tmp_path / "complex.pdb"
    pdb.write_text("ATOM\n")
    out_pdb = tmp_path / "relaxed.pdb"

    from vprot.design.relax import biophysics

    monkeypatch.setattr(biophysics, "find_relax_binary", lambda: tmp_path / "vprot-relax")

    def fake_relax(src, dst, **kwargs):
        Path(dst).write_text("RELAXED\n")
        return SimpleNamespace(
            to_dict=lambda: {
                "out_pdb": str(dst),
                "initial_energy": -100.0,
                "final_energy": -120.0,
                "rmsd": 0.4,
            }
        )

    monkeypatch.setattr(biophysics, "relax_structure", fake_relax)
    res = vprot.run(
        "vprot-relax",
        out_dir=tmp_path / "out_relax",
        weights_dir=w_dir,
        pdb=pdb,
        out_pdb=out_pdb,
        n_relax=2,
        seed=5,
    )
    assert res.engine == "vprot-relax"
    assert out_pdb.is_file()
    assert res.candidates[0]["scores"]["final_energy"] == pytest.approx(-120.0)
    assert res.metadata["relax"]["final_energy"] == pytest.approx(-120.0)
    with pytest.raises(ValueError, match="only precision='fast'"):
        vprot.run(
            "vprot-relax",
            out_dir=tmp_path / "out_relax_exact",
            weights_dir=w_dir,
            pdb=pdb,
            out_pdb=out_pdb,
            precision="exact",
        )


def test_relax_accepts_compute_amber_de_alias(tmp_path: Path, monkeypatch) -> None:
    w_dir = _make_weights(tmp_path / "weights")
    pdb = tmp_path / "complex.pdb"
    pdb.write_text("ATOM\n")
    out_pdb = tmp_path / "relaxed.pdb"

    from vprot.design.relax import biophysics

    monkeypatch.setattr(biophysics, "find_relax_binary", lambda: tmp_path / "vprot-relax")
    seen: dict[str, object] = {}

    def fake_score(src, **kwargs):
        seen.update(kwargs)
        return {"interface": {"dG": -4.2}, "relax": {"out_pdb": str(kwargs.get("relaxed_out_pdb"))}}

    monkeypatch.setattr(biophysics, "score_interface_pyrosetta_free", fake_score)
    res = vprot.run(
        "vprot-relax",
        out_dir=tmp_path / "out_relax_score",
        weights_dir=w_dir,
        pdb=pdb,
        out_pdb=out_pdb,
        score=True,
        compute_amber_dE=True,
    )
    assert seen["compute_amber_dE"] is True
    assert seen["relax"] is True
    assert res.candidates[0]["scores"]["dG"] == pytest.approx(-4.2)


def test_boltz2_live_uses_refold_bridge(tmp_path: Path, monkeypatch) -> None:
    w_dir = _make_weights(tmp_path / "weights")
    out_cif = tmp_path / "out" / "design.cif"

    from vprot.design.boltzgen import refold_bridge

    captured: dict[str, object] = {}

    def fake_oneshot(job_spec, out_path, **kwargs):
        captured["job_spec"] = job_spec
        captured["kwargs"] = kwargs
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text("data_design\n")
        return SimpleNamespace(
            ok=True,
            exit_code=0,
            output_path=Path(out_path),
            confidences={"iptm": 0.82, "ptm": 0.77, "ranking_score": 0.85},
            iptm=0.82,
            ptm=0.77,
            ranking_score=0.85,
        )

    monkeypatch.setattr(refold_bridge, "refold_oneshot", fake_oneshot)
    res = vprot.run(
        "vprot-boltz2",
        out_dir=tmp_path / "out_b2",
        weights_dir=w_dir,
        sequences=[{"id": "A", "sequence": "ACDE"}, {"id": "B", "sequence": "FGHI"}],
        name="my_design",
        out_path=out_cif,
        recycles=2,
        steps=10,
        seed=11,
        precision="exact",
    )
    assert res.engine == "vprot-boltz2"
    job_spec = captured["job_spec"]
    assert job_spec["name"] == "my_design"
    assert len(job_spec["sequences"]) == 2
    assert job_spec["sequences"][0]["protein"]["sequence"] == "ACDE"
    assert job_spec["sequences"][1]["protein"]["sequence"] == "FGHI"
    assert captured["kwargs"]["exact_fp32"] is True
    assert res.candidates[0]["scores"]["iptm"] == pytest.approx(0.82)
    assert res.artifacts["structure"] == str(out_cif)
    assert out_cif.is_file()
    assert captured["kwargs"]["weights_dir"] == w_dir


def test_boltz2_weight_setup_writes_cf_af3_blob_layout(tmp_path: Path, monkeypatch) -> None:
    from vprot import weights as weights_mod

    monkeypatch.setattr(
        weights_mod,
        "_download_file",
        lambda url, dest, **_kw: (dest.parent.mkdir(parents=True, exist_ok=True), dest.write_bytes(b"BLOB"))[1],
    )
    actions = weights_mod.setup_weights(artifacts=["boltz2"], weights_dir=tmp_path, keep_raw=True)
    target = tmp_path / "af3am-boltz2" / "boltz2.int8.bin.zst"
    assert target.is_file()
    assert target.read_bytes() == b"BLOB"
    assert (target.parent / ".source").read_text(encoding="utf-8") == WEIGHT_BY_ID["boltz2"].url
    assert actions[0]["id"] == "boltz2"


def test_af2_live_delegates_to_predictor(tmp_path: Path, monkeypatch) -> None:
    w_dir = _make_weights(tmp_path / "weights")
    out_pdb = tmp_path / "out" / "af2.pdb"
    captured: dict[str, object] = {}

    from vprot.design.bindcraft2 import cf_af2_predictor

    def fake_predict(chain_seqs, **kwargs):
        captured["chain_seqs"] = list(chain_seqs)
        captured["kwargs"] = kwargs
        Path(kwargs["out_pdb"]).parent.mkdir(parents=True, exist_ok=True)
        Path(kwargs["out_pdb"]).write_text("ATOM\n")
        return {"plddt": 88.5, "num_residues": 8}

    monkeypatch.setattr(cf_af2_predictor, "predict_complex_cf_af2", fake_predict)

    res = vprot.run(
        "vprot-af2",
        out_dir=tmp_path / "out_af2",
        weights_dir=w_dir,
        sequences=["ACDE", "FGHI"],
        out_pdb=out_pdb,
        recycles=2,
        precision="exact",
    )
    assert res.engine == "vprot-af2"
    assert captured["chain_seqs"] == ["ACDE", "FGHI"]
    assert captured["kwargs"]["model_name"] == "model_1_multimer_v3"
    assert captured["kwargs"]["num_recycles"] == 2
    assert captured["kwargs"]["precision"] == "exact"
    assert res.candidates[0]["scores"]["plddt"] == pytest.approx(88.5)
    assert out_pdb.is_file()
    assert "--exact" in res.command


def test_native_daemon_protocol(tmp_path: Path) -> None:
    script = tmp_path / "fake_daemon.py"
    script.write_text(
        "import json, sys\n"
        "print(json.dumps({'event': 'ready', 'model': 'fake'}), flush=True)\n"
        "line = sys.stdin.readline()\n"
        "req = json.loads(line)\n"
        "print(json.dumps({'id': req.get('id', ''), 'ok': True, 'echo': req.get('value')}), flush=True)\n"
        "sys.stdin.readline()\n"
    )
    reply = hub._run_native_daemon(
        [sys.executable, str(script)],
        {"id": "r1", "op": "echo", "value": 42},
    )
    assert reply["ok"] is True
    assert reply["id"] == "r1"
    assert reply["echo"] == 42

    stalled = tmp_path / "stalled_daemon.py"
    stalled.write_text(
        "import json, time\n"
        "print(json.dumps({'event': 'ready', 'model': 'stalled'}), flush=True)\n"
        "time.sleep(30)\n"
    )
    with pytest.raises(TimeoutError, match="timed out"):
        hub._run_native_daemon(
            [sys.executable, str(stalled)],
            {"id": "r2", "op": "echo"},
            timeout_s=0.2,
        )


def _fake_cf_af2_manager(captured: dict, *, pos37: np.ndarray, mask37: np.ndarray, logits: np.ndarray):
    class FakeManager:
        def register_models(self, weights_dir, models):
            captured["weights_dir"] = weights_dir
            captured["models"] = tuple(models)

        def fold_raw(self, model_name, **kwargs):
            captured["model_name"] = model_name
            captured["fold_kwargs"] = kwargs
            captured["precision_env"] = os.environ.get("BC2_CF_AF2_PRECISION")
            return pos37, mask37, logits, np.zeros((pos37.shape[0], pos37.shape[0], 64), dtype=np.float32)

    return FakeManager()


def test_predict_complex_cf_af2_features_plddt_and_pdb(tmp_path: Path, monkeypatch) -> None:
    import numpy as np

    from vprot.design.bindcraft2 import cf_af2_predictor

    # L=3: 50 pLDDT bins, logits strongly favour bin 24 -> center 24.5/50 * 100 = 49.0
    logits = np.full((3, 50), -1000.0, dtype=np.float32)
    logits[:, 24] = 0.0
    pos37 = np.zeros((3, 37, 3), dtype=np.float32)
    mask37 = np.zeros((3, 37), dtype=bool)
    # Fill 6 heavy atoms for residue 0 and all 37 for residue 1
    mask37[0, :6] = True
    mask37[1, :] = True
    for res in range(3):
        for atom in range(37):
            pos37[res, atom] = [res, atom, res + atom]

    captured: dict = {}
    fake_manager = _fake_cf_af2_manager(captured, pos37=pos37, mask37=mask37, logits=logits)
    monkeypatch.setattr(cf_af2_predictor, "get_cf_af2_manager", lambda: fake_manager)

    out_pdb = tmp_path / "af2.pdb"
    res = cf_af2_predictor.predict_complex_cf_af2(
        ["ACX"],
        weights_dir=tmp_path / "weights",
        model_name="model_1_multimer_v3",
        num_recycles=2,
        out_pdb=out_pdb,
        precision="exact",
    )

    assert res["plddt"] == pytest.approx(49.0)
    assert res["plddt_per_residue"] == pytest.approx([49.0, 49.0, 49.0])
    assert res["chain_lengths"] == [3]
    assert captured["models"] == ("model_1_multimer_v3",)
    assert captured["precision_env"] == "exact"
    assert os.environ.get("BC2_CF_AF2_PRECISION") in (None, "fp16")

    fk = captured["fold_kwargs"]
    aatype = fk["aatype"]
    assert aatype.tolist() == [0, 4, 20]  # A, C, X(UNK=20)
    assert fk["residue_index"].tolist() == [1, 2, 3]
    msa_feat = fk["msa_feat"]
    assert msa_feat.shape == (1, 3, 49)
    # X/UNK (index 20) is represented in both one-hot blocks
    assert msa_feat[0, 2, 20] == pytest.approx(1.0)
    assert msa_feat[0, 2, 45] == pytest.approx(1.0)
    assert fk["template_aatype"] is None

    text = out_pdb.read_text()
    atom_lines = [line for line in text.splitlines() if line.startswith("ATOM")]
    assert len(atom_lines) == 6 + 37
    assert any(" CG " in line or line[12:16].strip() == "CG" for line in atom_lines)
    assert any(line[12:16].strip() == "OXT" for line in atom_lines)
    assert sum(1 for line in text.splitlines() if line.startswith("TER")) == 1
    assert text.rstrip().endswith("END")
    assert " CYS " in atom_lines[0] or " CYS " in text


def test_predict_complex_cf_af2_monomer_chain_break_offset(tmp_path: Path, monkeypatch) -> None:
    import numpy as np

    from vprot.design.bindcraft2 import cf_af2_predictor

    logits = np.zeros((4, 50), dtype=np.float32)
    captured: dict = {}
    fake_manager = _fake_cf_af2_manager(
        captured,
        pos37=np.zeros((4, 37, 3), dtype=np.float32),
        mask37=np.zeros((4, 37), dtype=bool),
        logits=logits,
    )
    monkeypatch.setattr(cf_af2_predictor, "get_cf_af2_manager", lambda: fake_manager)
    cf_af2_predictor.predict_complex_cf_af2(
        ["AC", "DE"],
        weights_dir=tmp_path / "weights",
        model_name="model_1_ptm",
    )
    fk = captured["fold_kwargs"]
    assert fk["residue_index"].tolist() == [1, 2, 201, 202]
    assert fk["asym_id"].tolist() == [1, 1, 2, 2]
    # One-hot blocks still carry the X/UNK row for every residue
    assert fk["msa_feat"][0, 0, 0] == pytest.approx(1.0)
    assert fk["msa_feat"][0, 0, 25] == pytest.approx(1.0)
