"""Sinphony Paper — Local Minimalist Pink Web GUI & REST API Server.

Zero third-party web framework dependencies (uses Python 3.12 standard library `http.server`),
so it launches in <0.3s and never conflicts with PyTorch / Transformers / Pydantic.

Features:
- Serves the minimalist pink Sinphony Paper SPA (`app/static/index.html`).
- Local `.env` API key management for user-supplied DeepSeek (`DEEPSEEK_API_KEY`) and
  Tencent Zhuque (`MAKERS_MODELS_KEY`) keys (never returns plaintext keys to the browser).
- Upload `.docx` / `.pdf` papers -> run `scripts/release_deaigc.py` (v1.3 anti-rebound engine)
  -> automatically call Tencent Zhuque API and return before/after AIGC rates & interactive diffs.
- Standalone Tencent Zhuque check & one-click re-check on completed runs.
"""

from __future__ import annotations

import argparse
import atexit
import ctypes
import io
import json
import mimetypes
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
import zipfile
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment

configure_environment(PROJECT_ROOT)

from src.deepseek_client import _load_dotenv_key as _load_ds_key
from src.zhuque_client import ZHUQUE_ENDPOINT, _load_dotenv_key as _load_zq_key
from src.zhuque_eval import evaluate_paper_with_zhuque, get_api_key_status, save_api_keys_to_env

APP_NAME = "Sinphony Paper"
APP_VERSION = "v1.6.2"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB
MAX_DOCX_UNCOMPRESSED_BYTES = 300 * 1024 * 1024  # 300 MB zip-bomb cap
ALLOWED_EXTENSIONS = {".docx", ".pdf"}
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
WILDCARD_BIND_HOSTS = {"0.0.0.0", "::", ""}
RUN_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")
LOCAL_PHASE3_PROGRESS_RE = re.compile(r"processed\s+(\d+)/(\d+)\s+paras")
DOWNLOAD_TICKET_TTL_SEC = 120.0


def _discover_local_interface_hosts() -> set[str]:
    """Enumerate concrete non-wildcard local hostnames/IPs for explicit --allow-remote 0.0.0.0 binds."""
    hosts: set[str] = set(LOOPBACK_HOSTS)
    try:
        hn = socket.gethostname().strip().lower()
        if hn:
            hosts.add(hn)
        fqdn = socket.getfqdn().strip().lower()
        if fqdn:
            hosts.add(fqdn)
        for info in socket.getaddrinfo(hn or None, None):
            ip = str(info[4][0]).strip().lower().split("%", 1)[0]
            if ip and ip not in WILDCARD_BIND_HOSTS:
                hosts.add(ip)
    except Exception:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ip = str(s.getsockname()[0]).strip().lower()
            if ip and ip not in WILDCARD_BIND_HOSTS:
                hosts.add(ip)
    except Exception:
        pass
    hosts.difference_update(WILDCARD_BIND_HOSTS)
    return hosts


def _attach_windows_kill_on_close_job(proc: subprocess.Popen[Any]) -> int | None:
    """Attach a Windows Job Object with KILL_ON_JOB_CLOSE so child trees (e.g. llama-server) die with parent."""
    if os.name != "nt":
        return None
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
        kernel32.CreateJobObjectW.restype = ctypes.c_void_p
        kernel32.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
        kernel32.SetInformationJobObject.restype = ctypes.c_int
        kernel32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        kernel32.AssignProcessToJobObject.restype = ctypes.c_int
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = ctypes.c_int

        class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32),
            ]

        class _IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
        info.BasicLimitInformation.LimitFlags = 0x2000
        # JobObjectExtendedLimitInformation = 9
        ok_set = kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
        proc_handle = getattr(proc, "_handle", None)
        if not ok_set or not proc_handle:
            kernel32.CloseHandle(job)
            return None
        ok_assign = kernel32.AssignProcessToJobObject(job, ctypes.c_void_p(int(proc_handle)))
        if not ok_assign:
            kernel32.CloseHandle(job)
            return None
        return int(job)
    except Exception:
        return None


def _terminate_process_tree(proc: subprocess.Popen[Any] | None, job_handle: int | None = None) -> None:
    """Terminate a managed subprocess AND all its descendant processes (such as llama-server) cleanly."""
    if os.name == "nt" and job_handle:
        try:
            kernel32 = ctypes.windll.kernel32
            kernel32.TerminateJobObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            kernel32.TerminateJobObject.restype = ctypes.c_int
            kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel32.CloseHandle.restype = ctypes.c_int
            kernel32.TerminateJobObject(ctypes.c_void_p(job_handle), 1)
            kernel32.CloseHandle(ctypes.c_void_p(job_handle))
        except Exception:
            pass
    if proc is None:
        return
    try:
        if proc.poll() is None:
            if os.name == "nt":
                # Guarantee grandchildren (e.g. llama-server.exe) are reaped even if Job Object assignment failed
                try:
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        capture_output=True,
                        timeout=5,
                        check=False,
                    )
                except Exception:
                    pass
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
            else:
                try:
                    pgid = os.getpgid(proc.pid)
                    os.killpg(pgid, signal.SIGTERM)
                except Exception:
                    proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except Exception:
                        proc.kill()
        try:
            proc.wait(timeout=2)
        except Exception:
            pass
    except Exception:
        pass


def _validate_upload_bytes(ext: str, raw_bytes: bytes) -> None:
    """Verify uploaded file magic bytes & OOXML archive safety (prevents spoofed files & zip bombs)."""
    if ext == ".pdf":
        if not raw_bytes.startswith(b"%PDF-"):
            raise ValueError("上传的 PDF 文件格式无效（缺少 %PDF- 文件头）")
        return
    if ext == ".docx":
        if not raw_bytes.startswith(b"PK\x03\x04"):
            raise ValueError("上传的 Word (.docx) 文件格式无效（不是合法的 OOXML ZIP 文档）")
        try:
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                names = zf.namelist()
                if "word/document.xml" not in names:
                    raise ValueError("上传的 .docx 缺少核心正文结构 word/document.xml")
                total_uncompressed = sum(info.file_size for info in zf.infolist())
                if total_uncompressed > MAX_DOCX_UNCOMPRESSED_BYTES:
                    raise ValueError("上传的 .docx 解压后体积异常过大，已拒绝处理")
        except zipfile.BadZipFile as exc:
            raise ValueError("上传的 .docx 文件已损坏，无法解析 ZIP 结构") from exc


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _sanitize_filename(raw_name: str) -> str:
    decoded = urllib.parse.unquote(raw_name or "").strip()
    base = Path(decoded.replace("\\", "/")).name
    base = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", base).strip(" .")
    if not base:
        base = "paper.docx"
    return base[:160]


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 1)


def _probe_gpu_info() -> dict[str, Any]:
    """Fast GPU check via nvidia-smi without importing PyTorch."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first.split(",")]
            return {
                "available": True,
                "name": parts[0],
                "vram": parts[1] if len(parts) > 1 else "",
            }
    except Exception:
        pass
    return {"available": False, "name": "未检测到 NVIDIA GPU（仅支持 API 模式或 CPU）", "vram": ""}


def _test_deepseek_key(api_key: str) -> dict[str, Any]:
    key = (api_key or "").strip()
    if not key:
        return {"ok": False, "status_code": 0, "message": "未提供 DeepSeek API Key"}
    req = urllib.request.Request(
        "https://api.deepseek.com/models",
        method="GET",
        headers={"Authorization": f"Bearer {key}", "User-Agent": "SinphonyPaper/1.3"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            code = int(getattr(resp, "status", 200))
            return {"ok": True, "status_code": code, "message": "DeepSeek API Key 连接正常（0 Token 消耗）"}
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            return {"ok": False, "status_code": exc.code, "message": "DeepSeek API Key 无效或无权限（HTTP 401/403）"}
        if exc.code == 402:
            return {"ok": False, "status_code": 402, "message": "DeepSeek 账户余额不足（HTTP 402）"}
        return {"ok": False, "status_code": exc.code, "message": f"DeepSeek 返回 HTTP {exc.code}"}
    except Exception as exc:
        return {"ok": False, "status_code": 0, "message": f"无法连接 DeepSeek：{str(exc)[:140]}"}


def _test_zhuque_key(api_key: str) -> dict[str, Any]:
    key = (api_key or "").strip()
    if not key:
        return {"ok": False, "status_code": 0, "message": "未提供腾讯朱雀 API Key（MAKERS_MODELS_KEY）"}
    payload = json.dumps(
        {
            "text": "近年来，随着高分辨率遥感与统计建模方法的发展，区域农业生产效率研究逐渐由定性描述转向多源实证分析。",
            "is_merge": False,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        ZHUQUE_ENDPOINT,
        data=payload,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
            "User-Agent": "SinphonyPaper/1.4",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw)
            if data.get("status") != "success":
                return {
                    "ok": False,
                    "status_code": int(getattr(resp, "status", 200)),
                    "message": f"腾讯朱雀返回异常状态：{data.get('status')} | {data.get('msg', '')}",
                }
            conf = float(data.get("softmax_confidence", 0.0) or 0.0)
            return {
                "ok": True,
                "status_code": int(getattr(resp, "status", 200)),
                "message": f"腾讯朱雀 API 连接正常（探针置信度 {conf:.3f}）",
            }
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            return {"ok": False, "status_code": exc.code, "message": "腾讯朱雀 API Key 无效或无权限（HTTP 401/403）"}
        if exc.code == 402:
            return {"ok": False, "status_code": 402, "message": "腾讯朱雀 Key 已识别，但剩余额度已耗尽（HTTP 402），请更换或充值"}
        return {"ok": False, "status_code": exc.code, "message": f"腾讯朱雀网关返回 HTTP {exc.code}"}
    except Exception as exc:
        return {"ok": False, "status_code": 0, "message": f"无法连接腾讯朱雀接口：{str(exc)[:140]}"}


def _extract_body_paragraphs_from_file(file_path: Path, work_dir: Path) -> list[str]:
    """Extract editable academic body paragraphs from `.docx` or `.pdf` for standalone Zhuque checks."""
    from docx import Document

    from scripts.release_deaigc import (
        _count_fldchar_depth_delta,
        _is_editable_body,
        _is_heading_paragraph,
        _is_ref_section_header,
    )

    docx_path = file_path
    if file_path.suffix.lower() == ".pdf":
        from scripts.pdf_to_clean_docx import convert_pdf_to_docx

        docx_path = work_dir / f"{file_path.stem}_preview.docx"
        if not docx_path.exists():
            convert_pdf_to_docx(file_path, docx_path)

    doc = Document(str(docx_path))
    paras: list[str] = []
    in_refs = False
    open_field_depth = 0
    for p in doc.paragraphs:
        fld_delta = _count_fldchar_depth_delta(p)
        in_cross_field = open_field_depth > 0
        open_field_depth = max(0, open_field_depth + fld_delta)
        txt = (p.text or "").strip()
        if not txt:
            continue
        if _is_ref_section_header(txt):
            in_refs = True
            continue
        if _is_heading_paragraph(p):
            continue
        if _is_editable_body(p, in_references=in_refs, in_cross_para_field=in_cross_field):
            paras.append(txt)
    if not paras:
        # Fallback for short non-standard documents so standalone check still works
        paras = [(p.text or "").strip() for p in doc.paragraphs if len((p.text or "").strip()) >= 20]
    return paras


class SinphonyApp:
    """Core state manager for Sinphony Paper runs, uploads, settings, and background jobs.

    Locking discipline (deadlock-free by construction):
    - `self._registry_lock` protects ONLY fast in-memory dicts/sets (`_run_locks`, `_run_gen`, `_processes`,
      `_job_handles`, `_launching_gens`, `_cancelled_gens`, `_active_run_id`, `_zhuque_jobs`,
      `_active_zhuque_by_run`, `_download_tickets`). Never hold `_registry_lock` while acquiring
      a per-run lock or doing disk/network I/O.
    - Per-run locks from `_get_run_lock(run_id)` protect ONLY disk read/modify/write on that
      run's `meta.json` / report files. Never hold a per-run lock across external API calls.
    """

    def __init__(
        self,
        project_root: Path = PROJECT_ROOT,
        runs_dir: Path | None = None,
        env_path: Path | None = None,
        static_dir: Path | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        self.project_root = Path(project_root)
        self.runs_dir = Path(runs_dir) if runs_dir else self.project_root / "runs"
        self.env_path = Path(env_path) if env_path else self.project_root / ".env"
        self.static_dir = Path(static_dir) if static_dir else self.project_root / "app" / "static"
        self.cache_dir = Path(cache_dir) if cache_dir else self.project_root / "reports"
        self.runs_dir.mkdir(parents=True, exist_ok=True)

        self._registry_lock = threading.Lock()
        self._run_locks: dict[str, threading.Lock] = {}
        self._run_gen: dict[str, int] = {}
        self._processes: dict[str, tuple[int, subprocess.Popen[str]]] = {}
        self._job_handles: dict[str, tuple[int, int]] = {}
        self._launching_gens: dict[str, int] = {}
        self._cancelled_gens: set[tuple[str, int]] = set()
        self._active_run_id: str | None = None
        self._active_run_gen: int = 0
        self._zhuque_jobs: dict[str, dict[str, Any]] = {}
        self._active_zhuque_by_run: dict[str, str] = {}
        self._download_tickets: dict[str, dict[str, Any]] = {}
        self._gpu_cache: dict[str, Any] | None = None

        self._reconcile_orphaned_runs_on_startup()

    def _get_run_lock(self, run_id: str) -> threading.Lock:
        with self._registry_lock:
            lk = self._run_locks.get(run_id)
            if lk is None:
                lk = threading.Lock()
                self._run_locks[run_id] = lk
            return lk

    def _is_run_live(self, run_id: str) -> bool:
        with self._registry_lock:
            return (
                self._active_run_id == run_id
                or run_id in self._processes
                or run_id in self._launching_gens
            )

    def _reconcile_orphaned_runs_on_startup(self) -> None:
        """One-time startup reconciliation: mark runs left in active state by a prior process exit as interrupted."""
        if not self.runs_dir.exists():
            return
        for sub in self.runs_dir.iterdir():
            if not sub.is_dir() or not RUN_ID_RE.match(sub.name):
                continue
            run_id = sub.name
            if not self._meta_path(run_id).exists():
                continue

            def _mark_interrupted(cur: dict[str, Any]) -> bool:
                if cur.get("status") not in ("launching", "running", "queued"):
                    return False
                cur["status"] = "failed"
                cur["stage"] = "服务重启导致任务中断"
                cur["error"] = "上次服务退出导致后台进程中止，可重新启动（支持断点续传）"
                cur["finished_at"] = cur.get("finished_at") or _now_iso()
                return True

            self._update_meta(run_id, _mark_interrupted)

    def shutdown_all_processes(self) -> None:
        """Terminate any active background engine process trees cleanly on server exit (prevents orphan GPU/API spend)."""
        with self._registry_lock:
            procs = [(rid, gen, proc) for rid, (gen, proc) in self._processes.items()]
            jobs = {rid: jh for rid, (_, jh) in self._job_handles.items()}
            for rid, gen in self._launching_gens.items():
                self._cancelled_gens.add((rid, gen))
            for rid, gen, _ in procs:
                self._cancelled_gens.add((rid, gen))
            self._processes.clear()
            self._job_handles.clear()
            self._launching_gens.clear()
            self._active_run_id = None
            self._active_run_gen = 0
        for rid, _, proc in procs:
            _terminate_process_tree(proc, jobs.pop(rid, None))
        for jh in jobs.values():
            _terminate_process_tree(None, jh)

    def _run_dir(self, run_id: str) -> Path:
        if not RUN_ID_RE.match(run_id):
            raise ValueError("非法的任务编号")
        return self.runs_dir / run_id

    def _meta_path(self, run_id: str) -> Path:
        return self._run_dir(run_id) / "meta.json"

    def _read_meta_unlocked(self, run_id: str) -> dict[str, Any] | None:
        p = self._meta_path(run_id)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _write_meta_unlocked(self, run_id: str, meta: dict[str, Any]) -> None:
        meta["updated_at"] = _now_iso()
        p = self._meta_path(run_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"meta.{uuid.uuid4().hex[:8]}.tmp")
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(p)

    def _read_meta(self, run_id: str) -> dict[str, Any] | None:
        with self._get_run_lock(run_id):
            return self._read_meta_unlocked(run_id)

    def _write_meta(self, run_id: str, meta: dict[str, Any]) -> None:
        with self._get_run_lock(run_id):
            self._write_meta_unlocked(run_id, meta)

    def _update_meta(
        self,
        run_id: str,
        mutate_fn: Callable[[dict[str, Any]], bool | None],
    ) -> dict[str, Any] | None:
        """Atomic per-run read->modify->write under that run's lock only (never nests _registry_lock)."""
        with self._get_run_lock(run_id):
            cur = self._read_meta_unlocked(run_id)
            if cur is None:
                return None
            should_write = mutate_fn(cur)
            if should_write is not False:
                self._write_meta_unlocked(run_id, cur)
            return dict(cur)

    def issue_download_ticket(self, run_id: str, allowed_path: str) -> dict[str, Any]:
        """Issue a short-lived scoped ticket for browser download / HTML preview without exposing master token in URL."""
        if not self._read_meta(run_id):
            raise FileNotFoundError("未找到指定任务")
        now = time.monotonic()
        ticket = secrets.token_urlsafe(24)
        with self._registry_lock:
            # Prune expired tickets opportunistically
            expired = [k for k, v in self._download_tickets.items() if v["expires_at"] <= now]
            for k in expired:
                self._download_tickets.pop(k, None)
            self._download_tickets[ticket] = {
                "run_id": run_id,
                "path": allowed_path,
                "expires_at": now + DOWNLOAD_TICKET_TTL_SEC,
            }
        return {"ticket": ticket, "expires_in_sec": int(DOWNLOAD_TICKET_TTL_SEC)}

    def validate_download_ticket(self, ticket: str, path: str) -> bool:
        if not ticket:
            return False
        now = time.monotonic()
        with self._registry_lock:
            rec = self._download_tickets.get(ticket)
            if not rec:
                return False
            if rec["expires_at"] <= now:
                self._download_tickets.pop(ticket, None)
                return False
            return bool(rec["path"] == path)

    def get_model_status(self) -> dict[str, Any]:
        from src.local_llm_backend import find_llama_server_binary, find_v5_gguf_model

        def _has_lora(d: Path) -> bool:
            return (d / "adapter_model.safetensors").exists() or (d / "adapter_model.bin").exists()

        def _has_proxy(d: Path) -> bool:
            return (d / "model.safetensors").exists() or (d / "pytorch_model.bin").exists()

        v5_lora_rel = "checkpoints/dpo_qwen3_4b_v5_clean/final_lora"
        v5_proxy_rel = "checkpoints/vip_proxy_qwen05b_v5_clean/best"
        v5_gguf_dir = self.project_root / "checkpoints" / "gguf_v5_clean"
        exp_lora_rel = "checkpoints/dpo_qwen3_4b_v64_ckpt50/final_lora"
        exp_proxy_rel = "checkpoints/vip_proxy_qwen05b_v6/best"

        lora_rel = v5_lora_rel
        proxy_rel = v5_proxy_rel
        lora_dir = self.project_root / lora_rel
        proxy_dir = self.project_root / proxy_rel
        gguf_best = find_v5_gguf_model(gguf_dir=v5_gguf_dir)
        gguf_dir = gguf_best.parent if gguf_best is not None else v5_gguf_dir
        gguf_files = sorted(gguf_dir.glob("*.gguf")) if gguf_dir.exists() else []
        llama_bin = find_llama_server_binary()
        lora_ok = _has_lora(lora_dir)
        proxy_ok = _has_proxy(proxy_dir)
        llama_ready = bool(gguf_best is not None and llama_bin is not None)
        exp_v64_ready = bool(_has_lora(self.project_root / exp_lora_rel) and _has_proxy(self.project_root / exp_proxy_rel))
        return {
            "model_tier": "v5_clean" if (lora_ok or llama_ready) else "missing",
            "experimental_v64_available": exp_v64_ready,
            "lora_ready": lora_ok,
            "lora_path": lora_rel,
            "lora_size_mb": _dir_size_mb(lora_dir) if lora_ok else 0.0,
            "proxy_ready": proxy_ok,
            "proxy_path": proxy_rel,
            "proxy_size_mb": _dir_size_mb(proxy_dir) if proxy_ok else 0.0,
            "gguf_ready": bool(gguf_best is not None),
            "gguf_files": [f.name for f in gguf_files],
            "gguf_selected": gguf_best.name if gguf_best else None,
            "llama_server_ready": bool(llama_bin is not None),
            "recommended_local_backend": "llama_cpp" if llama_ready else "transformers",
            "all_ready": bool((lora_ok or llama_ready) and proxy_ok),
        }

    def clear_local_caches(
        self,
        *,
        purge_stage_caches: bool = False,
        purge_runs: bool = False,
    ) -> dict[str, Any]:
        """Clear local API response caches safely inside `self.cache_dir` (and optionally stage caches / finished runs)."""
        removed: list[str] = []
        cache_root = self.cache_dir.resolve()
        for fname in ("deepseek_cache.jsonl", "zhuque_cache.jsonl"):
            fp = (cache_root / fname).resolve()
            if not fp.is_relative_to(cache_root):
                raise ValueError(f"安全拦截：缓存路径越界 {fp}")
            if fp.exists() and fp.is_file():
                fp.unlink()
                removed.append(fname)

        with self._registry_lock:
            active_id = self._active_run_id
            active_zq_runs = set(self._active_zhuque_by_run.keys())

        removed_stage_caches = 0
        removed_runs = 0
        if self.runs_dir.exists():
            runs_root = self.runs_dir.resolve()
            for sub in list(self.runs_dir.iterdir()):
                if not sub.is_dir() or not RUN_ID_RE.match(sub.name):
                    continue
                if sub.name == active_id or sub.name in active_zq_runs:
                    continue
                resolved_sub = sub.resolve()
                if not resolved_sub.is_relative_to(runs_root):
                    continue
                if purge_runs:
                    shutil.rmtree(resolved_sub, ignore_errors=True)
                    removed_runs += 1
                elif purge_stage_caches:
                    for sc in resolved_sub.glob("*_stage_cache.json"):
                        if sc.is_file():
                            sc.unlink()
                            removed_stage_caches += 1

        return {
            "ok": True,
            "removed": removed,
            "removed_stage_caches": removed_stage_caches,
            "removed_runs": removed_runs,
        }

    def get_status(self) -> dict[str, Any]:
        if self._gpu_cache is None:
            self._gpu_cache = _probe_gpu_info()
        with self._registry_lock:
            active_id = self._active_run_id
        return {
            "app_name": APP_NAME,
            "version": APP_VERSION,
            "keys": get_api_key_status(env_path=self.env_path),
            "models": self.get_model_status(),
            "gpu": self._gpu_cache,
            "active_run_id": active_id,
        }

    def save_settings(self, deepseek_key: str | None, zhuque_key: str | None) -> dict[str, Any]:
        keys = save_api_keys_to_env(deepseek_key=deepseek_key, zhuque_key=zhuque_key, env_path=self.env_path)
        return {"ok": True, "keys": keys}

    def test_key(self, target: str, candidate_key: str | None = None) -> dict[str, Any]:
        if target == "deepseek":
            key = (candidate_key or "").strip() or (_load_ds_key(env_path=self.env_path) or "")
            return _test_deepseek_key(key)
        if target == "zhuque":
            key = (candidate_key or "").strip() or (_load_zq_key(env_path=self.env_path) or "")
            return _test_zhuque_key(key)
        return {"ok": False, "status_code": 400, "message": f"不支持的测试目标: {target}"}

    def create_upload(self, filename: str, raw_bytes: bytes) -> dict[str, Any]:
        safe_name = _sanitize_filename(filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise ValueError("仅支持上传 .docx 或 .pdf 格式的学术论文")
        if not raw_bytes:
            raise ValueError("上传的文件为空")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise ValueError(f"文件大小超过限制（最大 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB）")
        _validate_upload_bytes(ext, raw_bytes)

        run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        run_dir = self._run_dir(run_id)
        in_dir = run_dir / "input"
        in_dir.mkdir(parents=True, exist_ok=True)
        in_path = in_dir / safe_name
        in_path.write_bytes(raw_bytes)

        meta = {
            "run_id": run_id,
            "filename": safe_name,
            "file_ext": ext,
            "size_bytes": len(raw_bytes),
            "input_path": str(in_path),
            "output_path": "",
            "output_filename": "",
            "report_prefix": str(run_dir / "report"),
            "status": "uploaded",
            "stage": "已上传，等待启动降 AI 处理",
            "percent": 0,
            "config": {},
            "created_at": _now_iso(),
            "updated_at": _now_iso(),
            "finished_at": None,
            "error": "",
            "logs": [f"[{_now_iso()}] 已接收论文文件：{safe_name}（{len(raw_bytes) / 1024:.1f} KB）"],
            "summary_preview": None,
        }
        self._write_meta(run_id, meta)
        return meta

    def start_run(
        self,
        run_id: str,
        mode: str = "deep",
        engine: str = "cascade",
        fact_check: bool = True,
        zhuque_eval: str = "merge",
        zhuque_budget: int = 60_000,
        zhuque_target_pct: float = 30.0,
        zhuque_max_rounds: int = 2,
        local_backend: str = "auto",
    ) -> dict[str, Any]:
        if mode not in ("conservative", "balanced", "deep"):
            raise ValueError("mode 仅支持 conservative / balanced / deep")
        if engine not in ("cascade", "local", "api"):
            raise ValueError("engine 仅支持 cascade / local / api")
        if zhuque_eval not in ("off", "merge", "full"):
            raise ValueError("zhuque_eval 仅支持 off / merge / full")
        if local_backend not in ("auto", "llama_cpp", "transformers"):
            raise ValueError("local_backend 仅支持 auto / llama_cpp / transformers")

        clamped_target = round(max(5.0, min(float(zhuque_target_pct), 80.0)), 1)
        clamped_rounds = int(max(0, min(int(zhuque_max_rounds), 3)))

        meta = self._read_meta(run_id)
        if not meta:
            raise FileNotFoundError("未找到对应的论文上传记录")

        in_path = Path(meta["input_path"])
        if not in_path.exists():
            raise FileNotFoundError("原始论文文件不存在，请重新上传")

        models = self.get_model_status()
        if not models["proxy_ready"]:
            raise RuntimeError(
                "未检测到本地 V5 检测裁判模型（checkpoints/vip_proxy_qwen05b_v5_clean/best）。"
                "请先从 GitHub Release 下载权重并运行 `python scripts/install_models.py`。"
            )
        llama_ready = bool(models["gguf_ready"] and models["llama_server_ready"])
        if engine in ("cascade", "local"):
            if local_backend == "llama_cpp" and not llama_ready:
                raise RuntimeError(
                    "所选后端为 `llama_cpp`，但本地未同时检测到 GGUF 权重与 `llama-server` 可执行文件。"
                    "请先运行 `python scripts/export_v5_gguf.py` 并配置 `.cache/llama_cpp`，或将后端切换为 `auto` / `transformers`。"
                )
            if local_backend == "transformers" and not models["lora_ready"]:
                raise RuntimeError(
                    "所选后端为 `transformers`，但未检测到本地 Qwen3-4B V5 LoRA 权重（checkpoints/dpo_qwen3_4b_v5_clean/final_lora）。"
                    "请先运行 `python scripts/install_models.py`，或切换为 `llama_cpp` / `api`。"
                )
            if not (models["lora_ready"] or llama_ready):
                raise RuntimeError(
                    "未检测到可用的本地 Qwen3-4B V5 洗指纹权重（需要 checkpoints/dpo_qwen3_4b_v5_clean/final_lora，或同时具备 GGUF 与 llama-server）。"
                    "请先运行 `python scripts/install_models.py`，或临时切换为 `api` 引擎。"
                )

        keys = get_api_key_status(env_path=self.env_path)
        if engine in ("cascade", "api") and not keys["deepseek_configured"]:
            raise RuntimeError("当前模式需要 DeepSeek API Key，请先点击右上角「API 密钥配置」填写，或切换为纯本地 `local` 模式。")

        # Step 1: Reserve active execution slot atomically with a monotonic generation token (prevents cancel->restart races).
        with self._registry_lock:
            if (
                self._active_run_id == run_id
                or run_id in self._processes
                or run_id in self._launching_gens
            ):
                raise RuntimeError("该任务已在运行中，请勿重复启动。")
            if self._active_run_id is not None:
                raise RuntimeError("当前已有另一篇论文正在处理中，请等待其完成或先取消后再启动新任务。")
            if run_id in self._active_zhuque_by_run:
                raise RuntimeError("该任务正在后台执行腾讯朱雀检测，请等待检测完成后再启动。")
            exec_gen = self._run_gen.get(run_id, 0) + 1
            self._run_gen[run_id] = exec_gen
            self._active_run_id = run_id
            self._active_run_gen = exec_gen
            self._launching_gens[run_id] = exec_gen

        try:
            out_dir = self._run_dir(run_id) / "output"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_name = f"{in_path.stem}_Sinphony.docx"
            out_path = out_dir / out_name
            rep_prefix = self._run_dir(run_id) / "report"

            def _mark_started(cur: dict[str, Any]) -> bool:
                cur.update(
                    {
                        "exec_gen": exec_gen,
                        "output_path": str(out_path),
                        "output_filename": out_name,
                        "report_prefix": str(rep_prefix),
                        "status": "running",
                        "stage": "正在初始化 Sinphony Paper v1.6.2 引擎…",
                        "percent": 4,
                        "error": "",
                        "finished_at": None,
                        "config": {
                            "mode": mode,
                            "engine": engine,
                            "fact_check": bool(fact_check),
                            "zhuque_eval": zhuque_eval,
                            "zhuque_budget": int(max(2000, min(zhuque_budget, 500_000))),
                            "zhuque_target_pct": clamped_target,
                            "zhuque_max_rounds": clamped_rounds,
                            "local_backend": local_backend,
                            "resume": True,
                        },
                    }
                )
                logs = list(cur.get("logs") or [])
                logs.append(
                    f"[{_now_iso()}] 启动任务：mode={mode}, engine={engine}, backend={local_backend}, "
                    f"fact_check={fact_check}, zhuque_eval={zhuque_eval}, target<={clamped_target}%, max_rounds={clamped_rounds}"
                )
                cur["logs"] = logs[-220:]
                return True

            updated = self._update_meta(run_id, _mark_started)
            if updated is None:
                raise FileNotFoundError("未找到对应的论文上传记录")

            worker = threading.Thread(target=self._run_subprocess_worker, args=(run_id, exec_gen), daemon=True)
            worker.start()
            return updated
        except Exception:
            with self._registry_lock:
                if self._launching_gens.get(run_id) == exec_gen:
                    self._launching_gens.pop(run_id, None)
                if self._active_run_id == run_id and self._active_run_gen == exec_gen:
                    self._active_run_id = None
                    self._active_run_gen = 0
            raise

    def _build_child_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        ds = _load_ds_key(env_path=self.env_path)
        zq = _load_zq_key(env_path=self.env_path)
        if ds:
            env["DEEPSEEK_API_KEY"] = ds
        if zq:
            env["MAKERS_MODELS_KEY"] = zq
        return env

    def _run_subprocess_worker(self, run_id: str, exec_gen: int) -> None:
        proc: subprocess.Popen[str] | None = None
        job_handle: int | None = None

        def _is_stale_or_cancelled_unlocked() -> bool:
            return (self._run_gen.get(run_id) != exec_gen) or ((run_id, exec_gen) in self._cancelled_gens)

        try:
            with self._registry_lock:
                if _is_stale_or_cancelled_unlocked():
                    return

            meta = self._read_meta(run_id)
            if not meta or meta.get("exec_gen") != exec_gen or meta.get("status") == "cancelled":
                return
            cfg = meta.get("config") or {}
            cmd = [
                sys.executable,
                str(self.project_root / "scripts" / "release_deaigc.py"),
                "--input",
                meta["input_path"],
                "--output",
                meta["output_path"],
                "--report-prefix",
                meta["report_prefix"],
                "--mode",
                cfg.get("mode", "deep"),
                "--engine",
                cfg.get("engine", "cascade"),
                "--zhuque-eval",
                cfg.get("zhuque_eval", "merge"),
                "--zhuque-budget",
                str(cfg.get("zhuque_budget", 60_000)),
                "--zhuque-target-pct",
                str(cfg.get("zhuque_target_pct", 30.0)),
                "--zhuque-max-rounds",
                str(cfg.get("zhuque_max_rounds", 2)),
                "--local-backend",
                str(cfg.get("local_backend", "auto")),
            ]
            if cfg.get("resume", True):
                cmd.append("--resume")
            if not cfg.get("fact_check", True):
                cmd.append("--no-fact-check")

            popen_kwargs: dict[str, Any] = {
                "cwd": str(self.project_root),
                "env": self._build_child_env(),
                "stdout": subprocess.PIPE,
                "stderr": subprocess.STDOUT,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "bufsize": 1,
            }
            if os.name == "nt":
                popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                popen_kwargs["start_new_session"] = True

            # Re-check generation & cancellation right before spawning the child process
            with self._registry_lock:
                if _is_stale_or_cancelled_unlocked():
                    return

            proc = subprocess.Popen(cmd, **popen_kwargs)
            job_handle = _attach_windows_kill_on_close_job(proc)

            with self._registry_lock:
                if _is_stale_or_cancelled_unlocked():
                    was_cancelled = True
                else:
                    self._processes[run_id] = (exec_gen, proc)
                    if job_handle is not None:
                        self._job_handles[run_id] = (exec_gen, job_handle)
                    if self._launching_gens.get(run_id) == exec_gen:
                        self._launching_gens.pop(run_id, None)
                    was_cancelled = False

            if was_cancelled:
                _terminate_process_tree(proc, job_handle)
                job_handle = None
                return

            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.rstrip("\r\n")
                if not line:
                    continue

                def _append_log(cur: dict[str, Any], _line: str = line) -> bool:
                    if cur.get("exec_gen") != exec_gen or cur.get("status") == "cancelled":
                        return False
                    logs = list(cur.get("logs") or [])
                    logs.append(_line)
                    cur["logs"] = logs[-220:]
                    stage, pct = self._infer_progress(_line, cur.get("stage", ""), int(cur.get("percent", 5)))
                    cur["stage"] = stage
                    cur["percent"] = pct
                    return True

                self._update_meta(run_id, _append_log)

            ret = proc.wait()

            def _finalize(cur: dict[str, Any]) -> bool:
                if cur.get("exec_gen") != exec_gen or cur.get("status") == "cancelled":
                    return False
                if ret == 0 and Path(cur["output_path"]).exists():
                    cur["status"] = "completed"
                    cur["stage"] = "处理与检测已完成"
                    cur["percent"] = 100
                    cur["finished_at"] = _now_iso()
                    qa_path = Path(cur["report_prefix"] + "_qa.json")
                    if qa_path.exists():
                        qa_data = json.loads(qa_path.read_text(encoding="utf-8"))
                        summary_obj = qa_data.get("summary") or {}
                        cur["summary_preview"] = self._extract_preview(summary_obj)
                        zq_obj = summary_obj.get("zhuque_eval") or {}
                        zq_st = zq_obj.get("status", "disabled")
                        zq_ref = zq_obj.get("refinement") or {}
                        zq_err = str(zq_obj.get("error") or zq_ref.get("last_error") or "").strip()
                        if cfg.get("zhuque_eval") in ("merge", "full") and (
                            zq_st not in ("ok", "disabled") or bool(zq_ref.get("api_failed")) or bool(zq_err)
                        ):
                            reason = zq_err[:80] if zq_err else str(zq_st)
                            cur["stage"] = f"降 AI 已完成（朱雀闭环/检测有异常：{reason}）"
                else:
                    cur["status"] = "failed"
                    cur["stage"] = "处理失败，请查看日志排查"
                    cur["finished_at"] = _now_iso()
                    tail = " | ".join((cur.get("logs") or [])[-3:])
                    cur["error"] = f"引擎返回非零退出码 ({ret})：{tail[:300]}"
                return True

            self._update_meta(run_id, _finalize)
        except Exception as exc:
            err_msg = str(exc)[:300]

            def _mark_exc(cur: dict[str, Any]) -> bool:
                if cur.get("exec_gen") != exec_gen or cur.get("status") == "cancelled":
                    return False
                cur["status"] = "failed"
                cur["stage"] = "运行异常"
                cur["error"] = err_msg
                cur["finished_at"] = _now_iso()
                return True

            self._update_meta(run_id, _mark_exc)
        finally:
            jh_to_close: int | None = None
            with self._registry_lock:
                proc_entry = self._processes.get(run_id)
                if proc_entry is not None and proc_entry[0] == exec_gen:
                    self._processes.pop(run_id, None)
                jh_entry = self._job_handles.get(run_id)
                if jh_entry is not None and jh_entry[0] == exec_gen:
                    _, jh_to_close = self._job_handles.pop(run_id)
                if self._launching_gens.get(run_id) == exec_gen:
                    self._launching_gens.pop(run_id, None)
                self._cancelled_gens.discard((run_id, exec_gen))
                if self._active_run_id == run_id and self._active_run_gen == exec_gen:
                    self._active_run_id = None
                    self._active_run_gen = 0
            if os.name == "nt" and jh_to_close:
                try:
                    kernel32 = ctypes.windll.kernel32
                    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
                    kernel32.CloseHandle.restype = ctypes.c_int
                    kernel32.CloseHandle(ctypes.c_void_p(jh_to_close))
                except Exception:
                    pass

    @staticmethod
    def _infer_progress(line: str, cur_stage: str, cur_pct: int) -> tuple[str, int]:
        if "[PDF->DOCX]" in line:
            return "PDF 结构化解析完成，准备风险扫描", max(cur_pct, 10)
        if "[Phase 1/4]" in line:
            return "阶段 1/5 · 本地 V5 检测裁判扫描原稿", max(cur_pct, 16)
        if "[Phase 2/4]" in line:
            return "阶段 2/5 · DeepSeek 多源语义重构", max(cur_pct, 34)
        if "[Phase 3/4]" in line:
            m = LOCAL_PHASE3_PROGRESS_RE.search(line)
            if m:
                done, total = int(m.group(1)), max(int(m.group(2)), 1)
                pct = 48 + int(26 * (done / total))
                return f"阶段 3/5 · 本地 Qwen3-4B V5 洗指纹（{done}/{total} 段）", max(cur_pct, pct)
            if "model ready" in line.lower():
                return "阶段 3/5 · 本地 Qwen3-4B V5 权重就绪，正在 GPU 生成…", max(cur_pct, 49)
            return "阶段 3/5 · 本地 Qwen3-4B V5 去指纹采样", max(cur_pct, 48)
        if "[Phase 4/4]" in line:
            return "阶段 4/5 · 多维保真门禁与事实核查", max(cur_pct, 78)
        if "[Phase 4b/4]" in line:
            return "阶段 4b/5 · 高风险段 V5 外科精修与强制洗指纹", max(cur_pct, 86)
        if "[Phase 5b/5]" in line:
            return "阶段 5b/5 · 针对朱雀标红报告闭环靶向再降", max(cur_pct, 95)
        if "[Phase 5/5]" in line:
            return "阶段 5/5 · 调用腾讯朱雀 API 复检 AIGC 率", max(cur_pct, 92)
        if "[Release v1." in line:
            return "正在生成 Word 与 Diff 审核报告…", max(cur_pct, 98)
        return cur_stage, cur_pct

    @staticmethod
    def _extract_preview(summary: dict[str, Any]) -> dict[str, Any]:
        zq = summary.get("zhuque_eval") or {}
        wd = zq.get("whole_doc") or None
        return {
            "n_paras": summary.get("n_paras", 0),
            "rewritten_count": summary.get("rewritten_count", 0),
            "orig_v5_mean": summary.get("orig_v5_mean"),
            "final_v5_mean": summary.get("final_v5_mean"),
            "fact_verified_clean_rate": summary.get("fact_verified_clean_rate"),
            "fact_verified_pass_rate": summary.get("fact_verified_pass_rate"),
            "output_fact_accuracy_rate": summary.get("output_fact_accuracy_rate"),
            "zhuque_status": zq.get("status", "disabled"),
            "zhuque_error": zq.get("error") or (zq.get("refinement") or {}).get("last_error") or "",
            "zhuque_orig_ai_pct": wd["orig"]["ai_pct"] if wd else None,
            "zhuque_final_ai_pct": wd["final"]["ai_pct"] if wd else None,
        }

    def cancel_run(self, run_id: str) -> dict[str, Any]:
        if not self._meta_path(run_id).exists():
            raise FileNotFoundError("未找到指定任务")
        proc: subprocess.Popen[str] | None = None
        jh: int | None = None
        with self._registry_lock:
            target_gen = self._run_gen.get(run_id, 0)
            if target_gen > 0:
                self._cancelled_gens.add((run_id, target_gen))
            proc_entry = self._processes.get(run_id)
            if proc_entry is not None and (target_gen == 0 or proc_entry[0] == target_gen):
                proc = proc_entry[1]
            jh_entry = self._job_handles.get(run_id)
            if jh_entry is not None and (target_gen == 0 or jh_entry[0] == target_gen):
                _, jh = self._job_handles.pop(run_id)
        if proc is not None or jh is not None:
            _terminate_process_tree(proc, jh)

        def _mark_cancelled(cur: dict[str, Any]) -> bool:
            if target_gen > 0 and cur.get("exec_gen") not in (None, target_gen):
                return False
            cur["status"] = "cancelled"
            cur["stage"] = "已由用户手动取消"
            cur["finished_at"] = _now_iso()
            logs = list(cur.get("logs") or [])
            logs.append(f"[{_now_iso()}] 任务已取消")
            cur["logs"] = logs[-220:]
            return True

        updated = self._update_meta(run_id, _mark_cancelled)
        if updated is None:
            raise FileNotFoundError("未找到指定任务")

        with self._registry_lock:
            still_entry = self._processes.get(run_id)
            same_proc_gen = still_entry is None or still_entry[0] == target_gen
            proc_exited = still_entry is None or (same_proc_gen and still_entry[1].poll() is not None)
            if proc_exited:
                if still_entry is not None and same_proc_gen:
                    self._processes.pop(run_id, None)
                if self._launching_gens.get(run_id) == target_gen:
                    self._launching_gens.pop(run_id, None)
                if self._active_run_id == run_id and (target_gen == 0 or self._active_run_gen == target_gen):
                    self._active_run_id = None
                    self._active_run_gen = 0
        return updated

    def delete_run(self, run_id: str) -> dict[str, Any]:
        with self._registry_lock:
            if (
                self._active_run_id == run_id
                or run_id in self._processes
                or run_id in self._launching_gens
                or run_id in self._active_zhuque_by_run
            ):
                raise RuntimeError("无法删除正在运行或检测中的任务，请先取消或等待完成")
        rdir = self._run_dir(run_id)
        with self._get_run_lock(run_id):
            if not rdir.exists():
                raise FileNotFoundError("任务不存在")
            shutil.rmtree(rdir)
        return {"ok": True, "run_id": run_id}

    def _execute_zhuque_eval_lockfree(
        self,
        run_id: str,
        mode: str,
        clamped_budget: int,
    ) -> dict[str, Any]:
        """Run Zhuque API evaluation WITHOUT holding _registry_lock or per-run lock during network I/O."""
        # Step 1: Read minimal snapshot under per-run lock, then release immediately
        with self._get_run_lock(run_id):
            meta = self._read_meta_unlocked(run_id)
            if not meta:
                raise FileNotFoundError("未找到指定任务")
            qa_path = Path(meta["report_prefix"] + "_qa.json")
            has_qa = qa_path.exists()
            qa_snapshot = json.loads(qa_path.read_text(encoding="utf-8")) if has_qa else None
            in_path = Path(meta["input_path"])
            filename = meta.get("filename", "paper.docx")

        zq_key = _load_zq_key(env_path=self.env_path)

        # Case A: Completed de-AIGC run -> evaluate before vs after (NO lock held during API call!)
        if has_qa and qa_snapshot is not None:
            paras = qa_snapshot.get("paragraphs") or []
            src_list = [r.get("source", "") for r in paras]
            out_list = [r.get("output", "") for r in paras]
            zq_res = evaluate_paper_with_zhuque(
                source_paras=src_list,
                rewritten_paras=out_list,
                api_key=zq_key,
                mode=mode,
                max_tokens_budget=clamped_budget,
            )

            # Re-acquire per-run lock ONLY for atomic report + meta writeback
            with self._get_run_lock(run_id):
                fresh_meta = self._read_meta_unlocked(run_id)
                if not fresh_meta:
                    raise FileNotFoundError("任务在复检期间已被删除")
                fresh_qa = json.loads(qa_path.read_text(encoding="utf-8")) if qa_path.exists() else qa_snapshot
                fresh_paras = fresh_qa.get("paragraphs") or paras
                per_map = {row["body_idx"]: row for row in (zq_res.get("per_paragraph") or [])}
                for r in fresh_paras:
                    row = per_map.get(r.get("body_idx"))
                    if row:
                        r["orig_zhuque_conf"] = row["orig_conf"]
                        r["final_zhuque_conf"] = row["final_conf"]
                summary = fresh_qa.get("summary") or {}
                summary["zhuque_eval"] = zq_res
                fresh_qa["summary"] = summary
                fresh_qa["paragraphs"] = fresh_paras
                qa_tmp = qa_path.with_name(f"{qa_path.name}.{uuid.uuid4().hex[:8]}.tmp")
                qa_tmp.write_text(json.dumps(fresh_qa, ensure_ascii=False, indent=2), encoding="utf-8")
                qa_tmp.replace(qa_path)

                from scripts.release_deaigc import write_html_diff_report

                html_path = Path(fresh_meta["report_prefix"] + "_diff_report.html")
                write_html_diff_report(html_path, fresh_meta.get("filename", filename), summary, fresh_paras)
                fresh_meta["summary_preview"] = self._extract_preview(summary)
                self._write_meta_unlocked(run_id, fresh_meta)

            return self.get_run_detail(run_id)

        # Case B: Uploaded raw file -> standalone original-document Zhuque check (NO lock held during API call!)
        if not in_path.exists():
            raise FileNotFoundError("原始论文文件不存在")
        body_paras = _extract_body_paragraphs_from_file(in_path, self._run_dir(run_id))
        if not body_paras:
            raise RuntimeError("未能从文档中提取到正文段落，无法执行朱雀检测")

        zq_res = evaluate_paper_with_zhuque(
            source_paras=body_paras,
            rewritten_paras=body_paras,
            api_key=zq_key,
            mode=mode,
            max_tokens_budget=clamped_budget,
        )
        return {
            "run_id": run_id,
            "filename": filename,
            "n_paras": len(body_paras),
            "standalone": True,
            "zhuque_eval": zq_res,
        }

    def start_zhuque_job(
        self,
        run_id: str,
        mode: str = "merge",
        max_tokens_budget: int = 60_000,
    ) -> dict[str, Any]:
        """Start an asynchronous, deduplicated Tencent Zhuque check job without blocking HTTP threads or holding locks."""
        if mode not in ("merge", "full"):
            raise ValueError("mode 仅支持 merge / full")
        clamped_budget = int(max(2000, min(int(max_tokens_budget), 500_000)))
        if not self._read_meta(run_id):
            raise FileNotFoundError("未找到指定任务")

        with self._registry_lock:
            if (
                self._active_run_id == run_id
                or run_id in self._processes
                or run_id in self._launching_gens
            ):
                raise RuntimeError("该任务正在运行中，请等待完成后再发起朱雀复检")
            existing_tid = self._active_zhuque_by_run.get(run_id)
            if existing_tid and existing_tid in self._zhuque_jobs:
                job_copy = dict(self._zhuque_jobs[existing_tid])
                job_copy["deduplicated"] = True
                return job_copy

            task_id = f"zq_{uuid.uuid4().hex[:10]}"
            job: dict[str, Any] = {
                "task_id": task_id,
                "run_id": run_id,
                "mode": mode,
                "max_tokens_budget": clamped_budget,
                "status": "running",
                "created_at": _now_iso(),
                "finished_at": None,
                "error": "",
                "result": None,
                "deduplicated": False,
            }
            self._zhuque_jobs[task_id] = job
            self._active_zhuque_by_run[run_id] = task_id

        def _worker() -> None:
            try:
                result = self._execute_zhuque_eval_lockfree(run_id, mode, clamped_budget)
                with self._registry_lock:
                    cur = self._zhuque_jobs.get(task_id)
                    if cur is not None:
                        cur["status"] = "completed"
                        cur["finished_at"] = _now_iso()
                        cur["result"] = result
            except Exception as exc:
                with self._registry_lock:
                    cur = self._zhuque_jobs.get(task_id)
                    if cur is not None:
                        cur["status"] = "failed"
                        cur["finished_at"] = _now_iso()
                        cur["error"] = str(exc)[:300]
            finally:
                with self._registry_lock:
                    if self._active_zhuque_by_run.get(run_id) == task_id:
                        self._active_zhuque_by_run.pop(run_id, None)

        threading.Thread(target=_worker, daemon=True).start()
        return dict(job)

    def get_zhuque_job(self, task_id: str) -> dict[str, Any]:
        with self._registry_lock:
            job = self._zhuque_jobs.get(task_id)
            if not job:
                raise FileNotFoundError("未找到对应的朱雀检测任务")
            return dict(job)

    def rerun_zhuque_on_run(
        self,
        run_id: str,
        mode: str = "merge",
        max_tokens_budget: int = 60_000,
    ) -> dict[str, Any]:
        """Synchronous wrapper for Zhuque check (never holds run_lock or _registry_lock during API calls)."""
        if mode not in ("merge", "full"):
            raise ValueError("mode 仅支持 merge / full")
        clamped_budget = int(max(2000, min(int(max_tokens_budget), 500_000)))
        with self._registry_lock:
            if (
                self._active_run_id == run_id
                or run_id in self._processes
                or run_id in self._launching_gens
            ):
                raise RuntimeError("该任务正在运行中，请等待完成后再发起朱雀复检")
            if run_id in self._active_zhuque_by_run:
                raise RuntimeError("该任务已有正在进行的朱雀检测，请等待其完成")
            sync_tid = f"zq_sync_{uuid.uuid4().hex[:8]}"
            self._active_zhuque_by_run[run_id] = sync_tid
        try:
            return self._execute_zhuque_eval_lockfree(run_id, mode, clamped_budget)
        finally:
            with self._registry_lock:
                if self._active_zhuque_by_run.get(run_id) == sync_tid:
                    self._active_zhuque_by_run.pop(run_id, None)

    def list_runs_page(self, offset: int = 0, limit: int = 40) -> dict[str, Any]:
        off = max(0, int(offset))
        lim = max(1, min(int(limit), 200))
        items: list[dict[str, Any]] = []
        if not self.runs_dir.exists():
            return {"runs": items, "total": 0, "offset": off, "limit": lim, "has_more": False}
        dirs = [
            sub
            for sub in sorted(self.runs_dir.iterdir(), key=lambda p: p.name, reverse=True)
            if sub.is_dir() and RUN_ID_RE.match(sub.name)
        ]
        all_metas: list[dict[str, Any]] = []
        for sub in dirs:
            meta = self._read_meta(sub.name)
            if not meta:
                continue
            all_metas.append(
                {
                    "run_id": meta["run_id"],
                    "filename": meta.get("filename", ""),
                    "size_bytes": meta.get("size_bytes", 0),
                    "status": meta.get("status", "uploaded"),
                    "stage": meta.get("stage", ""),
                    "percent": meta.get("percent", 0),
                    "config": meta.get("config", {}),
                    "created_at": meta.get("created_at"),
                    "finished_at": meta.get("finished_at"),
                    "summary_preview": meta.get("summary_preview"),
                }
            )
        total = len(all_metas)
        sliced = all_metas[off : off + lim]
        return {
            "runs": sliced,
            "total": total,
            "offset": off,
            "limit": lim,
            "has_more": (off + len(sliced)) < total,
        }

    def list_runs(self, offset: int = 0, limit: int = 40) -> list[dict[str, Any]]:
        return self.list_runs_page(offset=offset, limit=limit)["runs"]

    def get_run_detail(self, run_id: str) -> dict[str, Any]:
        meta = self._read_meta(run_id)
        if not meta:
            raise FileNotFoundError("未找到指定任务")
        detail = dict(meta)
        qa_path = Path(meta["report_prefix"] + "_qa.json")
        html_path = Path(meta["report_prefix"] + "_diff_report.html")
        out_path = Path(meta["output_path"]) if meta.get("output_path") else None
        detail["downloads"] = {
            "docx": bool(out_path and out_path.exists()),
            "html": html_path.exists(),
            "json": qa_path.exists(),
        }
        if qa_path.exists():
            try:
                detail["qa"] = json.loads(qa_path.read_text(encoding="utf-8"))
            except Exception:
                detail["qa"] = None
        else:
            detail["qa"] = None
        with self._registry_lock:
            active_zq_tid = self._active_zhuque_by_run.get(run_id)
        detail["active_zhuque_task_id"] = active_zq_tid
        return detail

    def resolve_download_path(self, run_id: str, kind: str) -> tuple[Path, str, str]:
        meta = self._read_meta(run_id)
        if not meta:
            raise FileNotFoundError("未找到指定任务")
        stem = Path(meta.get("filename", "paper.docx")).stem
        if kind == "docx":
            p = Path(meta.get("output_path") or "")
            return p, meta.get("output_filename") or f"{stem}_Sinphony.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        if kind == "html":
            p = Path(meta["report_prefix"] + "_diff_report.html")
            return p, f"{stem}_Sinphony_Diff报告.html", "text/html; charset=utf-8"
        if kind == "json":
            p = Path(meta["report_prefix"] + "_qa.json")
            return p, f"{stem}_Sinphony_QA.json", "application/json; charset=utf-8"
        raise ValueError(f"不支持的下载类型: {kind}")


def make_handler_class(
    app: SinphonyApp,
    allowed_hosts: set[str] | None = None,
    auth_token: str | None = None,
) -> type[BaseHTTPRequestHandler]:
    valid_hosts = {
        h.strip().lower()
        for h in (allowed_hosts or LOOPBACK_HOSTS)
        if h and h.strip().lower() not in WILDCARD_BIND_HOSTS
    }
    if not valid_hosts:
        valid_hosts = set(LOOPBACK_HOSTS)

    class SinphonyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 60

        def log_message(self, format: str, *args: Any) -> None:
            # Keep server stdout tidy unless SINPHONY_DEBUG=1
            if os.environ.get("SINPHONY_DEBUG") == "1":
                super().log_message(format, *args)

        def _extract_host_and_port(self, host_hdr: str) -> tuple[str, int | None]:
            h = (host_hdr or "").strip().lower()
            if not h:
                return "", None
            if h.startswith("["):
                host_part, _, rest = h[1:].partition("]")
                port_val: int | None = None
                if rest.startswith(":") and rest[1:].isdigit():
                    port_val = int(rest[1:])
                return host_part, port_val
            if ":" in h:
                host_part, port_str = h.rsplit(":", 1)
                if port_str.isdigit():
                    return host_part, int(port_str)
            return h, None

        def _check_security(
            self,
            *,
            mutating: bool = False,
            require_json: bool = False,
            is_api: bool = False,
            parsed_url: urllib.parse.ParseResult | None = None,
            allow_download_ticket: bool = False,
        ) -> bool:
            raw_host = (self.headers.get("Host") or "").strip()
            host_only, req_port = self._extract_host_and_port(raw_host)
            if not host_only or host_only not in valid_hosts:
                self._send_json({"error": "拒绝非授权或缺失 Host 头的请求"}, 403)
                return False

            if auth_token and is_api:
                got = (self.headers.get("Authorization") or "").strip()
                expected = f"Bearer {auth_token}"
                authed = secrets.compare_digest(got, expected)
                if not authed and allow_download_ticket and parsed_url is not None:
                    qs = urllib.parse.parse_qs(parsed_url.query)
                    ticket = (qs.get("ticket") or [""])[0]
                    authed = app.validate_download_ticket(ticket, parsed_url.path)
                if not authed:
                    self._send_json({"error": "缺少或无效的访问令牌", "auth_required": True}, 401)
                    return False

            if mutating:
                sec_fetch = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
                if sec_fetch == "cross-site":
                    self._send_json({"error": "已拦截跨站写请求（Sec-Fetch-Site）"}, 403)
                    return False
                origin = (self.headers.get("Origin") or "").strip()
                if origin:
                    po = urllib.parse.urlparse(origin)
                    o_scheme = (po.scheme or "").lower()
                    o_host, o_port_raw = self._extract_host_and_port(po.netloc)
                    o_port = o_port_raw if o_port_raw is not None else (443 if o_scheme == "https" else 80)
                    expected_port = req_port if req_port is not None else (443 if o_scheme == "https" else 80)
                    if (
                        o_scheme not in ("http", "https")
                        or not o_host
                        or o_host not in valid_hosts
                        or o_host != host_only
                        or o_port != expected_port
                    ):
                        self._send_json({"error": "已拦截跨源写请求（Origin 协议/主机/端口不匹配）"}, 403)
                        return False
                if require_json:
                    ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                    if ctype != "application/json":
                        self._send_json({"error": "JSON 接口仅接受 Content-Type: application/json"}, 415)
                        return False
            return True

        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(
            self,
            data: bytes,
            content_type: str,
            status: int = 200,
            download_name: str | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if download_name:
                ascii_fallback = re.sub(r"[^A-Za-z0-9._-]", "_", download_name) or "sinphony_output"
                utf8_quoted = urllib.parse.quote(download_name)
                self.send_header(
                    "Content-Disposition",
                    f"attachment; filename=\"{ascii_fallback}\"; filename*=UTF-8''{utf8_quoted}",
                )
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            if length > 5 * 1024 * 1024:
                raise ValueError("请求体过大")
            raw = self.rfile.read(length)
            obj = json.loads(raw.decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("JSON 请求体必须为对象")
            return obj

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            allow_ticket = bool(
                re.match(r"^/api/runs/[a-zA-Z0-9_-]+/(?:download/(?:docx|html|json)|preview-html)$", path)
            )
            if not self._check_security(
                mutating=False,
                is_api=path.startswith("/api/"),
                parsed_url=parsed,
                allow_download_ticket=allow_ticket,
            ):
                return

            try:
                if path in ("/", "/index.html"):
                    index_file = app.static_dir / "index.html"
                    if not index_file.exists():
                        self._send_json({"error": "前端页面缺失"}, 500)
                        return
                    self._send_bytes(index_file.read_bytes(), "text/html; charset=utf-8")
                    return

                if path.startswith("/static/"):
                    rel = path[len("/static/") :]
                    static_root = app.static_dir.resolve()
                    target = (static_root / rel).resolve()
                    if not target.is_relative_to(static_root) or not target.is_file():
                        self._send_json({"error": "静态资源不存在"}, 404)
                        return
                    ctype, _ = mimetypes.guess_type(str(target))
                    self._send_bytes(target.read_bytes(), ctype or "application/octet-stream")
                    return

                if path == "/api/status":
                    st = app.get_status()
                    st["auth_enabled"] = bool(auth_token)
                    self._send_json(st)
                    return

                if path == "/api/runs":
                    qs = urllib.parse.parse_qs(parsed.query)
                    try:
                        off = int((qs.get("offset") or ["0"])[0])
                        lim = int((qs.get("limit") or ["40"])[0])
                    except ValueError as exc:
                        raise ValueError("offset / limit 参数必须为整数") from exc
                    self._send_json(app.list_runs_page(offset=off, limit=lim))
                    return

                m_zq_job = re.match(r"^/api/zhuque-jobs/([a-zA-Z0-9_-]+)$", path)
                if m_zq_job:
                    self._send_json(app.get_zhuque_job(m_zq_job.group(1)))
                    return

                m_dl = re.match(r"^/api/runs/([a-zA-Z0-9_-]+)/download/(docx|html|json)$", path)
                if m_dl:
                    run_id, kind = m_dl.group(1), m_dl.group(2)
                    fp, dl_name, ctype = app.resolve_download_path(run_id, kind)
                    if not fp.exists():
                        self._send_json({"error": "导出文件尚未生成"}, 404)
                        return
                    self._send_bytes(fp.read_bytes(), ctype, download_name=dl_name)
                    return

                m_prev = re.match(r"^/api/runs/([a-zA-Z0-9_-]+)/preview-html$", path)
                if m_prev:
                    run_id = m_prev.group(1)
                    fp, _, ctype = app.resolve_download_path(run_id, "html")
                    if not fp.exists():
                        self._send_json({"error": "Diff 报告尚未生成"}, 404)
                        return
                    self._send_bytes(fp.read_bytes(), ctype)
                    return

                m_run = re.match(r"^/api/runs/([a-zA-Z0-9_-]+)$", path)
                if m_run:
                    self._send_json(app.get_run_detail(m_run.group(1)))
                    return

                self._send_json({"error": "未找到接口路径"}, 404)
            except FileNotFoundError as exc:
                self._send_json({"error": str(exc)}, 404)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, 400)
            except Exception as exc:
                err_id = uuid.uuid4().hex[:8]
                print(f"[Server GET Error {err_id}] {type(exc).__name__}: {exc}", flush=True)
                self._send_json({"error": f"服务内部错误（错误号 {err_id}，请查看终端日志）"}, 500)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            is_upload = path == "/api/upload"
            if not self._check_security(
                mutating=True,
                require_json=not is_upload,
                is_api=path.startswith("/api/"),
                parsed_url=parsed,
            ):
                return

            try:
                if path == "/api/settings":
                    body = self._read_json_body()
                    ds = body.get("deepseek_key", None)
                    zq = body.get("zhuque_key", None)
                    self._send_json(app.save_settings(ds, zq))
                    return

                if path == "/api/settings/test":
                    body = self._read_json_body()
                    target = str(body.get("target", "")).strip().lower()
                    cand = body.get("key")
                    self._send_json(app.test_key(target, cand))
                    return

                if path == "/api/cache/clear":
                    body = self._read_json_body()
                    self._send_json(
                        app.clear_local_caches(
                            purge_stage_caches=bool(body.get("purge_stage_caches", False)),
                            purge_runs=bool(body.get("purge_runs", False)),
                        )
                    )
                    return

                if path == "/api/upload":
                    length = int(self.headers.get("Content-Length", "0") or "0")
                    if length <= 0:
                        self._send_json({"error": "上传内容为空"}, 400)
                        return
                    if length > MAX_UPLOAD_BYTES:
                        self._send_json({"error": f"文件大小超过 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB 限制"}, 413)
                        return
                    raw_name = self.headers.get("X-Filename")
                    if not raw_name:
                        self._send_json({"error": "上传请求缺少 X-Filename 请求头"}, 400)
                        return
                    raw_bytes = self.rfile.read(length)
                    meta = app.create_upload(raw_name, raw_bytes)
                    self._send_json(meta, HTTPStatus.CREATED)
                    return

                if path == "/api/runs":
                    body = self._read_json_body()
                    run_id = str(body.get("run_id", "")).strip()
                    meta = app.start_run(
                        run_id=run_id,
                        mode=str(body.get("mode", "deep")),
                        engine=str(body.get("engine", "cascade")),
                        fact_check=bool(body.get("fact_check", True)),
                        zhuque_eval=str(body.get("zhuque_eval", "merge")),
                        zhuque_budget=int(body.get("zhuque_budget", 60_000)),
                        zhuque_target_pct=float(body.get("zhuque_target_pct", 30.0)),
                        zhuque_max_rounds=int(body.get("zhuque_max_rounds", 2)),
                        local_backend=str(body.get("local_backend", "auto")),
                    )
                    self._send_json(meta, HTTPStatus.ACCEPTED)
                    return

                m_ticket = re.match(r"^/api/runs/([a-zA-Z0-9_-]+)/download-ticket$", path)
                if m_ticket:
                    body = self._read_json_body()
                    run_id = m_ticket.group(1)
                    target_path = str(body.get("path", "")).strip()
                    expected_prefix = f"/api/runs/{run_id}/"
                    if not target_path.startswith(expected_prefix) or not re.match(
                        r"^/api/runs/[a-zA-Z0-9_-]+/(?:download/(?:docx|html|json)|preview-html)$",
                        target_path,
                    ):
                        raise ValueError("非法的下载票据目标路径")
                    self._send_json(app.issue_download_ticket(run_id, target_path))
                    return

                m_cancel = re.match(r"^/api/runs/([a-zA-Z0-9_-]+)/cancel$", path)
                if m_cancel:
                    self._send_json(app.cancel_run(m_cancel.group(1)))
                    return

                m_zq = re.match(r"^/api/runs/([a-zA-Z0-9_-]+)/zhuque$", path)
                if m_zq:
                    body = self._read_json_body()
                    mode = str(body.get("mode", "merge"))
                    budget = int(body.get("zhuque_budget", 60_000))
                    if bool(body.get("async", False)):
                        job = app.start_zhuque_job(
                            run_id=m_zq.group(1),
                            mode=mode,
                            max_tokens_budget=budget,
                        )
                        self._send_json(job, HTTPStatus.ACCEPTED)
                    else:
                        res = app.rerun_zhuque_on_run(
                            run_id=m_zq.group(1),
                            mode=mode,
                            max_tokens_budget=budget,
                        )
                        self._send_json(res)
                    return

                self._send_json({"error": "未找到接口路径"}, 404)
            except FileNotFoundError as exc:
                self._send_json({"error": str(exc)}, 404)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, 400)
            except RuntimeError as exc:
                self._send_json({"error": str(exc)}, 409)
            except Exception as exc:
                err_id = uuid.uuid4().hex[:8]
                print(f"[Server POST Error {err_id}] {type(exc).__name__}: {exc}", flush=True)
                self._send_json({"error": f"请求处理失败（错误号 {err_id}，请查看终端日志）"}, 500)

        def do_DELETE(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if not self._check_security(
                mutating=True,
                require_json=False,
                is_api=parsed.path.startswith("/api/"),
                parsed_url=parsed,
            ):
                return
            m_run = re.match(r"^/api/runs/([a-zA-Z0-9_-]+)$", parsed.path)
            if not m_run:
                self._send_json({"error": "未找到接口路径"}, 404)
                return
            try:
                self._send_json(app.delete_run(m_run.group(1)))
            except FileNotFoundError as exc:
                self._send_json({"error": str(exc)}, 404)
            except RuntimeError as exc:
                self._send_json({"error": str(exc)}, 409)
            except Exception as exc:
                err_id = uuid.uuid4().hex[:8]
                print(f"[Server DELETE Error {err_id}] {type(exc).__name__}: {exc}", flush=True)
                self._send_json({"error": f"删除失败（错误号 {err_id}，请查看终端日志）"}, 500)

    return SinphonyHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 7860,
    app: SinphonyApp | None = None,
    allow_remote: bool = False,
    auth_token: str | None = None,
    allowed_hosts: set[str] | list[str] | None = None,
) -> ThreadingHTTPServer:
    host_clean = (host or "127.0.0.1").strip()
    if host_clean not in LOOPBACK_HOSTS:
        if not allow_remote or not (auth_token and auth_token.strip()):
            raise ValueError(
                f"安全限制：禁止在无鉴权情况下绑定非回环地址 ({host_clean})。如需局域网访问，请显式传 --allow-remote 与 --auth-token。"
            )
    instance = app or SinphonyApp()
    allowed: set[str] = set(LOOPBACK_HOSTS)
    if host_clean.lower() in WILDCARD_BIND_HOSTS:
        allowed.update(_discover_local_interface_hosts())
    else:
        allowed.add(host_clean.lower())
    if allowed_hosts:
        for h in allowed_hosts:
            hc = str(h).strip().lower()
            if hc and hc not in WILDCARD_BIND_HOSTS:
                allowed.add(hc)
    handler_cls = make_handler_class(instance, allowed_hosts=allowed, auth_token=auth_token)
    srv = ThreadingHTTPServer((host_clean, port), handler_cls)
    srv._sinphony_app = instance  # type: ignore[attr-defined]
    return srv


def main() -> None:
    parser = argparse.ArgumentParser(description="Sinphony Paper — Minimalist Pink Academic De-AIGC Web GUI")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="Bind port (default: 7860)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser on startup")
    parser.add_argument("--allow-remote", action="store_true", help="Explicitly allow non-loopback bind (requires --auth-token)")
    parser.add_argument("--auth-token", type=str, default="", help="Optional Bearer token for API access (required when --allow-remote)")
    parser.add_argument(
        "--allowed-hosts",
        type=str,
        default="",
        help="Optional comma-separated extra Hostnames/IPs allowed in Host/Origin validation (never use 0.0.0.0)",
    )
    args = parser.parse_args()

    token = (args.auth_token or os.environ.get("SINPHONY_AUTH_TOKEN") or "").strip() or None
    extra_hosts = [h.strip() for h in (args.allowed_hosts or "").split(",") if h.strip()]
    app_inst = SinphonyApp()
    server = create_server(
        host=args.host,
        port=args.port,
        app=app_inst,
        allow_remote=args.allow_remote,
        auth_token=token,
        allowed_hosts=extra_hosts or None,
    )
    atexit.register(app_inst.shutdown_all_processes)

    def _handle_term(signum: int, _frame: Any) -> None:
        print(f"\nReceived signal {signum}, shutting down Sinphony Paper...", flush=True)
        app_inst.shutdown_all_processes()
        threading.Thread(target=server.shutdown, daemon=True).start()

    for sig_name in ("SIGTERM", "SIGINT"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _handle_term)
            except Exception:
                pass

    actual_port = server.server_address[1]
    display_host = "127.0.0.1" if args.host in WILDCARD_BIND_HOSTS else args.host
    base_url = f"http://{display_host}:{actual_port}"
    browser_url = f"{base_url}/#token={urllib.parse.quote(token)}" if token else base_url
    print(f"🌸 {APP_NAME} ({APP_VERSION}) is running at {base_url}", flush=True)
    if token:
        print(f"   Remote/Token auth enabled. Open URL with token fragment (never sent to server): {browser_url}", flush=True)
    print("   Press Ctrl+C to stop the server.", flush=True)

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(browser_url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Sinphony Paper...", flush=True)
    finally:
        app_inst.shutdown_all_processes()
        server.server_close()


if __name__ == "__main__":
    main()
