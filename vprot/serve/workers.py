"""Persistent resident GPU daemon wrappers for `vprot serve`."""
from __future__ import annotations

import asyncio
import collections
import json
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from vprot.design.boltzgen.refold_bridge import Boltz2RefoldServer, build_af3_job_spec
from vprot.design.boltzgen.runner import find_colabfold_cuda_binary
from vprot.hub import resolve_boltz2_weights_root, resolve_weight_path
from vprot.design.rfantibody.runner import find_native_binary
from vprot.runtime import native_library_env


class WorkerError(RuntimeError):
    """Raised when a resident native GPU daemon fails or returns an error."""


class JsonStdioWorker:
    """Manages a persistent native C++/CUDA binary speaking newline-delimited JSON over stdio."""

    def __init__(
        self,
        model_name: str,
        cmd: list[str],
        *,
        env: dict[str, str] | None = None,
        startup_timeout_s: float = 120.0,
        stream_limit: int = 64 * 1024 * 1024,
    ) -> None:
        self.model_name = model_name
        self.cmd = list(cmd)
        self.env = env
        self.startup_timeout_s = startup_timeout_s
        self.stream_limit = stream_limit
        self._proc: asyncio.subprocess.Process | None = None
        self._io_lock = asyncio.Lock()
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=120)
        self._stderr_task: asyncio.Task[None] | None = None
        self.vram_footprint_mb: float = 0.0
        self.ready_info: dict[str, Any] = {}

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    def _stderr_summary(self) -> str:
        return "\n".join(self._stderr_tail)

    async def _drain_stderr(self) -> None:
        if self._proc is None or self._proc.stderr is None:
            return
        buf = ""
        try:
            while True:
                chunk = await self._proc.stderr.read(65536)
                if not chunk:
                    if buf.strip():
                        self._stderr_tail.append(buf.strip()[-4096:])
                    break
                text = chunk.decode("utf-8", errors="replace")
                buf += text
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    self._stderr_tail.append(line.rstrip()[-4096:])
                if len(buf) > 8192:
                    self._stderr_tail.append(buf[-4096:])
                    buf = ""
        except asyncio.CancelledError:
            pass
        except Exception:
            pass

    async def start(self) -> dict[str, Any]:
        if self.is_running:
            return dict(self.ready_info)

        proc_env = self.env if self.env is not None else native_library_env()
        self._stderr_tail.clear()
        try:
            self._proc = await asyncio.create_subprocess_exec(
                *self.cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=proc_env,
                limit=self.stream_limit,
            )
            self._stderr_task = asyncio.create_task(self._drain_stderr())

            assert self._proc.stdout is not None
            try:
                raw = await asyncio.wait_for(self._proc.stdout.readline(), timeout=self.startup_timeout_s)
            except asyncio.TimeoutError as exc:
                raise WorkerError(
                    f"Resident daemon '{self.model_name}' timed out after {self.startup_timeout_s:.1f}s "
                    f"waiting for ready banner.\nstderr:\n{self._stderr_summary()}"
                ) from exc

            if not raw:
                rc = await self._proc.wait()
                raise WorkerError(
                    f"Resident daemon '{self.model_name}' exited before ready (rc={rc}).\n"
                    f"cmd: {' '.join(self.cmd)}\nstderr:\n{self._stderr_summary()}"
                )

            line = raw.decode("utf-8", errors="replace").strip()
            try:
                info = json.loads(line)
            except json.JSONDecodeError as exc:
                raise WorkerError(
                    f"Resident daemon '{self.model_name}' emitted non-JSON startup line: {line!r}\n"
                    f"stderr:\n{self._stderr_summary()}"
                ) from exc

            if info.get("event") != "ready":
                raise WorkerError(f"Unexpected startup banner from '{self.model_name}': {info}")

            self.ready_info = info
            return dict(info)
        except BaseException:
            await self.stop()
            raise

    async def call(self, payload: dict[str, Any], timeout_s: float = 300.0) -> dict[str, Any]:
        desynced = False
        async with self._io_lock:
            if not self.is_running:
                raise WorkerError(f"Resident daemon '{self.model_name}' is not running")
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None

            req = dict(payload)
            req_id = str(req.setdefault("id", uuid.uuid4().hex[:12]))
            wire = (json.dumps(req, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
            try:
                self._proc.stdin.write(wire)
                await asyncio.wait_for(self._proc.stdin.drain(), timeout=min(15.0, max(1.0, timeout_s)))
                raw = await asyncio.wait_for(self._proc.stdout.readline(), timeout=timeout_s)
            except asyncio.TimeoutError as exc:
                desynced = True
                err = WorkerError(
                    f"Resident daemon '{self.model_name}' timed out after {timeout_s:.1f}s on op={req.get('op')}"
                )
                await self._terminate_locked()
                raise err from exc
            except (asyncio.CancelledError, ValueError, asyncio.LimitOverrunError, BrokenPipeError, ConnectionResetError) as exc:
                desynced = True
                await self._terminate_locked()
                if isinstance(exc, asyncio.CancelledError):
                    raise
                raise WorkerError(f"Resident daemon '{self.model_name}' stdio error: {exc}") from exc

            if not raw:
                rc = await self._proc.wait()
                await self._terminate_locked()
                raise WorkerError(
                    f"Resident daemon '{self.model_name}' exited unexpectedly (rc={rc}) during op={req.get('op')}.\n"
                    f"stderr:\n{self._stderr_summary()}"
                )

            line = raw.decode("utf-8", errors="replace").strip()
            try:
                resp = json.loads(line)
            except json.JSONDecodeError as exc:
                await self._terminate_locked()
                raise WorkerError(f"Malformed JSON reply from '{self.model_name}': {line[:200]!r}") from exc

            if resp.get("id") != req_id:
                await self._terminate_locked()
                raise WorkerError(
                    f"Mismatched response id from '{self.model_name}': expected {req_id!r}, got {resp.get('id')!r}"
                )
            if not resp.get("ok", False):
                raise WorkerError(str(resp.get("error", f"Daemon '{self.model_name}' returned ok=false")))
            return resp
        assert not desynced

    async def ping(self) -> dict[str, Any]:
        return await self.call({"op": "ping"}, timeout_s=15.0)

    async def trim(self) -> float:
        if not self.is_running:
            return 0.0
        resp = await self.call({"op": "trim"}, timeout_s=30.0)
        return float(resp.get("reclaimed_mb", 0.0))

    async def _terminate_locked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.returncode is None:
            try:
                if proc.stdin is not None and not proc.stdin.is_closing():
                    proc.stdin.write(b'{"op":"quit"}\n')
                    await asyncio.wait_for(proc.stdin.drain(), timeout=2.0)
                    proc.stdin.close()
                await asyncio.wait_for(proc.wait(), timeout=4.0)
            except Exception:
                try:
                    proc.terminate()
                    await asyncio.wait_for(proc.wait(), timeout=3.0)
                except Exception:
                    try:
                        proc.kill()
                        await proc.wait()
                    except Exception:
                        pass
        if self._stderr_task is not None and not self._stderr_task.done():
            self._stderr_task.cancel()
            try:
                await self._stderr_task
            except Exception:
                pass
        self._stderr_task = None

    async def stop(self) -> None:
        proc = self._proc
        if proc is not None and proc.returncode is None:
            # Try polite shutdown under lock with bounded wait; if lock is busy, terminate directly
            try:
                await asyncio.wait_for(self._io_lock.acquire(), timeout=2.0)
            except asyncio.TimeoutError:
                try:
                    proc.terminate()
                except Exception:
                    pass
                async with self._io_lock:
                    await self._terminate_locked()
                return
            try:
                await self._terminate_locked()
            finally:
                self._io_lock.release()
        else:
            async with self._io_lock:
                await self._terminate_locked()


class Boltz2Worker:
    """Resident Boltz-2 folding worker wrapping `Boltz2RefoldServer` (`cf-af3 --model=boltz2 --serve`)."""

    def __init__(
        self,
        *,
        weights_dir: Path | None = None,
        recycles: int = 3,
        samples: int = 1,
        steps: int = 200,
        exact_fp32: bool = False,
        work_root: Path | None = None,
    ) -> None:
        self.model_name = "vprot-boltz2"
        self.weights_dir = weights_dir
        self.recycles = recycles
        self.samples = samples
        self.steps = steps
        self.exact_fp32 = exact_fp32
        self._work_root = work_root
        self._tmp_dir: Path | None = None
        self._server: Boltz2RefoldServer | None = None
        self._lock = asyncio.Lock()
        self.vram_footprint_mb: float = 3600.0

    @property
    def is_running(self) -> bool:
        return self._server is not None and self._server._proc is not None and self._server._proc.poll() is None

    async def start(self) -> dict[str, Any]:
        if self.is_running:
            return {"event": "ready", "model": "vprot-boltz2"}
        base_tmp = self._work_root or (Path.cwd() / "tmp" / "vprot_serve")
        base_tmp.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(prefix="boltz2_serve_", dir=str(base_tmp)))
        srv = Boltz2RefoldServer(
            tmp_dir / "ipc",
            weights_dir=self.weights_dir,
            recycles=self.recycles,
            samples=self.samples,
            steps=self.steps,
            exact_fp32=self.exact_fp32,
        )
        try:
            await asyncio.to_thread(srv.start)
        except BaseException:
            try:
                await asyncio.to_thread(srv.stop)
            except Exception:
                pass
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
        self._tmp_dir = tmp_dir
        self._server = srv
        return {"event": "ready", "model": "vprot-boltz2", "vmm_active": False}

    async def ping(self) -> dict[str, Any]:
        return {"ok": self.is_running, "model": "vprot-boltz2"}

    async def trim(self) -> float:
        return 0.0

    async def call(self, payload: dict[str, Any], timeout_s: float = 600.0) -> dict[str, Any]:
        async with self._lock:
            if not self.is_running or self._server is None or self._tmp_dir is None:
                raise WorkerError("Boltz2 resident server is not running")
            t0 = time.monotonic()
            name = str(payload.get("name") or f"fold_{uuid.uuid4().hex[:8]}")
            chains = payload.get("sequences") or payload.get("chains")
            if not chains or not isinstance(chains, list):
                raise WorkerError("boltz2 fold requires non-empty 'sequences' list")
            seeds = payload.get("seeds") or [int(payload.get("seed", 42))]
            user_out = payload.get("out_path")
            out_path = Path(user_out) if user_out else (self._tmp_dir / f"{name}.cif")
            job_spec = build_af3_job_spec(name=name, chains=chains, seeds=seeds)
            try:
                res = await asyncio.to_thread(
                    self._server.refold_job_spec,
                    job_spec,
                    out_path,
                    recycles=payload.get("recycles"),
                    samples=payload.get("samples"),
                    steps=payload.get("steps"),
                    seed=payload.get("seed"),
                    timeout_s=timeout_s,
                )
                if not res.ok:
                    raise WorkerError(f"Boltz-2 refolding failed (rc={res.exit_code}) for {name}")
                return_structure = bool(payload.get("return_structure", not user_out))
                out: dict[str, Any] = {
                    "ok": True,
                    "model": "vprot-boltz2",
                    "name": name,
                    "out_path": str(res.output_path),
                    "confidences": res.confidences,
                    "iptm": res.iptm,
                    "ptm": res.ptm,
                    "ranking_score": res.ranking_score,
                    "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
                }
                if return_structure and res.output_path.is_file():
                    out["structure"] = res.output_path.read_text(encoding="utf-8", errors="replace")
                    out["format"] = res.output_path.suffix.lstrip(".") or "cif"
                return out
            finally:
                # Reclaim per-request featurised work dir & temp output file to prevent unbounded disk growth
                work_sub = self._tmp_dir / "ipc" / "work" / name
                if work_sub.is_dir():
                    shutil.rmtree(work_sub, ignore_errors=True)
                if not user_out:
                    out_path.unlink(missing_ok=True)
                    Path(f"{out_path.with_suffix('')}_summary_confidences.json").unlink(missing_ok=True)

    async def stop(self) -> None:
        async with self._lock:
            srv = self._server
            self._server = None
            tmp_dir = self._tmp_dir
            self._tmp_dir = None
            if srv is not None:
                await asyncio.to_thread(srv.stop)
            if tmp_dir is not None:
                shutil.rmtree(tmp_dir, ignore_errors=True)


class Af2Worker:
    """Resident AlphaFold2 folding worker wrapping `third_party/colabfold-cuda/cf-af2`."""

    def __init__(
        self,
        *,
        weights_dir: Path | None = None,
        model_name_af2: str = "model_1_multimer_v3",
        work_root: Path | None = None,
    ) -> None:
        self.model_name = "vprot-af2"
        self.weights_dir = weights_dir
        self.model_name_af2 = model_name_af2
        self._work_root = work_root
        self._cf_bin: Path | None = None
        self._af2_weights: Path | None = None
        self._running = False
        self._lock = asyncio.Lock()
        self.vram_footprint_mb: float = 2600.0

    @property
    def is_running(self) -> bool:
        return self._running

    async def start(self) -> dict[str, Any]:
        cf = find_colabfold_cuda_binary("cf-af2")
        if cf is None:
            raise WorkerError("cf-af2 binary not found; build third_party/colabfold-cuda/cf-af2 first.")
        try:
            import vprot.design.bindcraft2.cf_af2_predictor  # type: ignore[import-not-found]  # noqa: F401
        except ImportError as exc:
            raise WorkerError(
                "Resident AF2 folding requires vprot.design.bindcraft2 (install optional cuda12/cuda13 deps).",
            ) from exc
        af2_weights = self.weights_dir or resolve_weight_path(
            None,
            ("alphafold", "af2"),
            label="AlphaFold2 weights directory",
            expect_dir=True,
        )
        self._cf_bin = cf
        self._af2_weights = af2_weights
        self._running = True
        return {"event": "ready", "model": "vprot-af2", "binary": str(cf), "vmm_active": False}

    async def ping(self) -> dict[str, Any]:
        return {"ok": self._running, "model": "vprot-af2"}

    async def trim(self) -> float:
        return 0.0

    async def call(self, payload: dict[str, Any], timeout_s: float = 600.0) -> dict[str, Any]:
        async with self._lock:
            if not self._running or self._cf_bin is None or self._af2_weights is None:
                raise WorkerError("AF2 worker is not running")
            t0 = time.monotonic()
            from vprot.design.bindcraft2.cf_af2_predictor import predict_complex_cf_af2  # type: ignore[import-not-found]

            sequences = payload.get("sequences") or []
            if not sequences:
                raise WorkerError("af2 fold requires non-empty 'sequences' list")
            chain_seqs = [str(s["sequence"]) for s in sequences if isinstance(s, dict) and s.get("sequence")]
            if not chain_seqs:
                raise WorkerError("af2 fold requires at least one protein sequence")
            model_ckpt = str(payload.get("checkpoint", self.model_name_af2))
            num_recycles = int(payload.get("recycles", 3))
            base_tmp = self._work_root or (Path.cwd() / "tmp" / "vprot_serve")
            base_tmp.mkdir(parents=True, exist_ok=True)
            user_out = payload.get("out_path")
            out_pdb = Path(user_out) if user_out else (base_tmp / f"af2_{uuid.uuid4().hex[:8]}.pdb")
            try:
                res = await asyncio.wait_for(
                    asyncio.to_thread(
                        predict_complex_cf_af2,
                        chain_seqs,
                        weights_dir=self._af2_weights,
                        model_name=model_ckpt,
                        num_recycles=num_recycles,
                        out_pdb=out_pdb,
                    ),
                    timeout=timeout_s,
                )
                out: dict[str, Any] = {
                    "ok": True,
                    "model": "vprot-af2",
                    "checkpoint": model_ckpt,
                    "out_path": str(out_pdb),
                    "metrics": res if isinstance(res, dict) else {},
                    "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
                }
                if bool(payload.get("return_structure", not user_out)) and out_pdb.is_file():
                    out["structure"] = out_pdb.read_text(encoding="utf-8", errors="replace")
                    out["format"] = "pdb"
                return out
            finally:
                if not user_out:
                    out_pdb.unlink(missing_ok=True)

    async def stop(self) -> None:
        async with self._lock:
            self._running = False
            try:
                from vprot.design.bindcraft2.cf_af2_predictor import shutdown_cf_af2_server  # type: ignore[import-not-found]

                await asyncio.to_thread(shutdown_cf_af2_server)
            except Exception:
                pass


def build_default_worker_factory(
    *,
    weights_dir: Path | str | None = None,
    precision: str = "fast",
    work_root: Path | str | None = None,
) -> Callable[[str], Any]:
    """Return a factory `(canonical_model_name) -> ResidentWorker` backed by native binaries."""
    wdir = Path(weights_dir) if weights_dir is not None else None
    wroot = Path(work_root) if work_root is not None else None
    prec_flag = "--exact" if precision == "exact" else "--fast"

    def _need_bin(name: str) -> str:
        p = find_native_binary(name)
        if p is None:
            raise FileNotFoundError(
                f"Native CUDA binary '{name}' not found. Build with CMake or run `vprot fetch --all`."
            )
        return str(p)

    def factory(model_name: str) -> Any:
        if model_name == "vprot-relax":
            return JsonStdioWorker("vprot-relax", [_need_bin("vprot-relax"), "--serve"])

        if model_name == "vprot-mpnn":
            w = resolve_weight_path(
                None,
                ("rfantibody/proteinmpnn_v48_020.cudw", "proteinmpnn_v48_020.cudw"),
                weights_dir=wdir,
                label="ProteinMPNN weights",
                hint="Run `vprot weights setup`.",
            )
            return JsonStdioWorker(
                "vprot-mpnn",
                [_need_bin("vprot-mpnn"), "serve", "--weights", str(w), "--model-name", "vprot-mpnn"],
            )

        if model_name == "vprot-solublempnn":
            w = resolve_weight_path(
                None,
                (
                    "boltzgen/solublempnn_v48_020.cudw",
                    "solublempnn/solublempnn_v48_020.cudw",
                    "rfantibody/solublempnn_v48_020.cudw",
                    "solublempnn_v48_020.cudw",
                ),
                weights_dir=wdir,
                label="SolubleMPNN weights",
            )
            return JsonStdioWorker(
                "vprot-solublempnn",
                [_need_bin("vprot-mpnn"), "serve", "--weights", str(w), "--model-name", "vprot-solublempnn"],
            )

        if model_name == "vprot-abmpnn":
            w = resolve_weight_path(
                None,
                ("germinal/abmpnn.cudw", "abmpnn.cudw", "rfantibody/proteinmpnn_v48_020.cudw"),
                weights_dir=wdir,
                label="AbMPNN weights",
            )
            return JsonStdioWorker(
                "vprot-abmpnn",
                [_need_bin("vprot-mpnn"), "serve", "--weights", str(w), "--model-name", "vprot-abmpnn"],
            )

        if model_name == "vprot-boltzif":
            w = resolve_weight_path(
                None,
                ("boltzgen/boltzgen1_ifold.cudw", "boltzgen1_ifold.cudw"),
                weights_dir=wdir,
                label="BoltzIF weights",
            )
            return JsonStdioWorker("vprot-boltzif", [_need_bin("vprot-boltzif"), "serve", "--weights", str(w)])

        if model_name == "vprot-rf2":
            rf2_w = resolve_weight_path(
                None,
                ("rfantibody/rf2_ab.cudw", "rf2_ab.cudw"),
                weights_dir=wdir,
                label="RF2_Ab weights",
            )
            return JsonStdioWorker("vprot-rf2", [_need_bin("vprot-rfab"), "serve", "--rf2-weights", str(rf2_w), prec_flag])

        if model_name == "vprot-rfantibody":
            rfd_w = resolve_weight_path(
                None,
                ("rfantibody/rfdiffusion_ab.cudw", "rfdiffusion_ab.cudw"),
                weights_dir=wdir,
                label="RFdiffusion_Ab weights",
            )
            mpnn_w = resolve_weight_path(
                None,
                ("rfantibody/proteinmpnn_v48_020.cudw", "proteinmpnn_v48_020.cudw"),
                weights_dir=wdir,
                label="ProteinMPNN weights",
            )
            rf2_w = resolve_weight_path(
                None,
                ("rfantibody/rf2_ab.cudw", "rf2_ab.cudw"),
                weights_dir=wdir,
                label="RF2_Ab weights",
            )
            return JsonStdioWorker(
                "vprot-rfantibody",
                [
                    _need_bin("vprot-rfab"),
                    "serve",
                    "--rfdiff-weights",
                    str(rfd_w),
                    "--mpnn-weights",
                    str(mpnn_w),
                    "--rf2-weights",
                    str(rf2_w),
                    prec_flag,
                ],
            )

        if model_name == "vprot-boltzgen":
            bg_w = resolve_weight_path(
                None,
                ("boltzgen/boltzgen1_diverse.cudw", "boltzgen1_diverse.cudw"),
                weights_dir=wdir,
                label="BoltzGen-1 weights",
            )
            if_w = resolve_weight_path(
                None,
                ("boltzgen/boltzgen1_ifold.cudw", "boltzgen1_ifold.cudw"),
                weights_dir=wdir,
                label="BoltzIF weights",
                required=False,
            )
            cmd = [_need_bin("vprot-boltzgen"), "serve", "--weights", str(bg_w), prec_flag]
            if if_w is not None:
                cmd.extend(["--if-weights", str(if_w)])
            return JsonStdioWorker("vprot-boltzgen", cmd)

        if model_name == "vprot-boltz2":
            b2_w = resolve_boltz2_weights_root(None, weights_dir=wdir, required=False)
            return Boltz2Worker(
                weights_dir=b2_w,
                exact_fp32=(precision == "exact"),
                work_root=wroot,
            )

        if model_name == "vprot-af2":
            af2_w = resolve_weight_path(
                None,
                ("alphafold", "af2"),
                weights_dir=wdir,
                label="AlphaFold2 weights directory",
                expect_dir=True,
                required=False,
            )
            return Af2Worker(weights_dir=af2_w, work_root=wroot)

        raise KeyError(f"Unsupported resident model: {model_name!r}")

    return factory
