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
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment

configure_environment(PROJECT_ROOT)

from src.deepseek_client import _load_dotenv_key as _load_ds_key
from src.zhuque_client import ZHUQUE_ENDPOINT, _load_dotenv_key as _load_zq_key
from src.zhuque_eval import evaluate_paper_with_zhuque, get_api_key_status, save_api_keys_to_env

APP_NAME = "Sinphony Paper"
APP_VERSION = "v1.4.0"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB
ALLOWED_EXTENSIONS = {".docx", ".pdf"}
RUN_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")
LOCAL_PHASE3_PROGRESS_RE = re.compile(r"processed\s+(\d+)/(\d+)\s+paras")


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

    from scripts.release_deaigc import _is_editable_body, _is_heading_paragraph, _is_ref_section_header

    docx_path = file_path
    if file_path.suffix.lower() == ".pdf":
        from scripts.pdf_to_clean_docx import convert_pdf_to_docx

        docx_path = work_dir / f"{file_path.stem}_preview.docx"
        if not docx_path.exists():
            convert_pdf_to_docx(file_path, docx_path)

    doc = Document(str(docx_path))
    paras: list[str] = []
    in_refs = False
    for p in doc.paragraphs:
        txt = (p.text or "").strip()
        if not txt:
            continue
        if _is_ref_section_header(txt):
            in_refs = True
            continue
        if _is_heading_paragraph(p):
            continue
        if _is_editable_body(p, in_references=in_refs):
            paras.append(txt)
    if not paras:
        # Fallback for short non-standard documents so standalone check still works
        paras = [(p.text or "").strip() for p in doc.paragraphs if len((p.text or "").strip()) >= 20]
    return paras


class SinphonyApp:
    """Core state manager for Sinphony Paper runs, uploads, settings, and background jobs."""

    def __init__(
        self,
        project_root: Path = PROJECT_ROOT,
        runs_dir: Path | None = None,
        env_path: Path | None = None,
        static_dir: Path | None = None,
    ) -> None:
        self.project_root = Path(project_root)
        self.runs_dir = Path(runs_dir) if runs_dir else self.project_root / "runs"
        self.env_path = Path(env_path) if env_path else self.project_root / ".env"
        self.static_dir = Path(static_dir) if static_dir else self.project_root / "app" / "static"
        self.runs_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._processes: dict[str, subprocess.Popen[str]] = {}
        self._active_run_id: str | None = None
        self._gpu_cache: dict[str, Any] | None = None

    def _run_dir(self, run_id: str) -> Path:
        if not RUN_ID_RE.match(run_id):
            raise ValueError("非法的任务编号")
        return self.runs_dir / run_id

    def _meta_path(self, run_id: str) -> Path:
        return self._run_dir(run_id) / "meta.json"

    def _read_meta(self, run_id: str) -> dict[str, Any] | None:
        p = self._meta_path(run_id)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _write_meta(self, run_id: str, meta: dict[str, Any]) -> None:
        meta["updated_at"] = _now_iso()
        p = self._meta_path(run_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(p)

    def get_model_status(self) -> dict[str, Any]:
        lora_dir = self.project_root / "checkpoints" / "dpo_qwen3_4b_v5_clean" / "final_lora"
        proxy_dir = self.project_root / "checkpoints" / "vip_proxy_qwen05b_v5_clean" / "best"
        lora_ok = (lora_dir / "adapter_model.safetensors").exists() or (lora_dir / "adapter_model.bin").exists()
        proxy_ok = (proxy_dir / "model.safetensors").exists() or (proxy_dir / "pytorch_model.bin").exists()
        return {
            "lora_ready": lora_ok,
            "lora_path": "checkpoints/dpo_qwen3_4b_v5_clean/final_lora",
            "lora_size_mb": _dir_size_mb(lora_dir) if lora_ok else 0.0,
            "proxy_ready": proxy_ok,
            "proxy_path": "checkpoints/vip_proxy_qwen05b_v5_clean/best",
            "proxy_size_mb": _dir_size_mb(proxy_dir) if proxy_ok else 0.0,
            "all_ready": bool(lora_ok and proxy_ok),
        }

    def get_status(self) -> dict[str, Any]:
        if self._gpu_cache is None:
            self._gpu_cache = _probe_gpu_info()
        with self._lock:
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
    ) -> dict[str, Any]:
        if mode not in ("conservative", "balanced", "deep"):
            raise ValueError("mode 仅支持 conservative / balanced / deep")
        if engine not in ("cascade", "local", "api"):
            raise ValueError("engine 仅支持 cascade / local / api")
        if zhuque_eval not in ("off", "merge", "full"):
            raise ValueError("zhuque_eval 仅支持 off / merge / full")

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
        if engine in ("cascade", "local") and not models["lora_ready"]:
            raise RuntimeError(
                "未检测到本地 Qwen3-4B V5 洗指纹权重（checkpoints/dpo_qwen3_4b_v5_clean/final_lora）。"
                "请先运行 `python scripts/install_models.py`，或临时切换为 `api` 引擎。"
            )

        keys = get_api_key_status(env_path=self.env_path)
        if engine in ("cascade", "api") and not keys["deepseek_configured"]:
            raise RuntimeError("当前模式需要 DeepSeek API Key，请先点击右上角「API 密钥配置」填写，或切换为纯本地 `local` 模式。")

        with self._lock:
            if self._active_run_id is not None and self._active_run_id != run_id:
                active_meta = self._read_meta(self._active_run_id)
                if active_meta and active_meta.get("status") in ("queued", "running"):
                    raise RuntimeError("当前已有另一篇论文正在处理中，请等待其完成或先取消后再启动新任务。")
                self._active_run_id = None

            out_dir = self._run_dir(run_id) / "output"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_name = f"{in_path.stem}_Sinphony.docx"
            out_path = out_dir / out_name
            rep_prefix = self._run_dir(run_id) / "report"

            meta.update(
                {
                    "output_path": str(out_path),
                    "output_filename": out_name,
                    "report_prefix": str(rep_prefix),
                    "status": "running",
                    "stage": "正在初始化 Sinphony Paper v1.4 引擎…",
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
                    },
                }
            )
            meta["logs"].append(
                f"[{_now_iso()}] 启动任务：mode={mode}, engine={engine}, fact_check={fact_check}, "
                f"zhuque_eval={zhuque_eval}, target<={clamped_target}%, max_rounds={clamped_rounds}"
            )
            self._write_meta(run_id, meta)
            self._active_run_id = run_id

        worker = threading.Thread(target=self._run_subprocess_worker, args=(run_id,), daemon=True)
        worker.start()
        return meta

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

    def _run_subprocess_worker(self, run_id: str) -> None:
        meta = self._read_meta(run_id)
        if not meta:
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
        ]
        if not cfg.get("fact_check", True):
            cmd.append("--no-fact-check")

        proc: subprocess.Popen[str] | None = None
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(self.project_root),
                env=self._build_child_env(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            with self._lock:
                self._processes[run_id] = proc

            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.rstrip("\r\n")
                if not line:
                    continue
                cur = self._read_meta(run_id)
                if not cur:
                    continue
                logs = list(cur.get("logs") or [])
                logs.append(line)
                cur["logs"] = logs[-220:]
                stage, pct = self._infer_progress(line, cur.get("stage", ""), int(cur.get("percent", 5)))
                cur["stage"] = stage
                cur["percent"] = pct
                self._write_meta(run_id, cur)

            ret = proc.wait()
            cur = self._read_meta(run_id)
            if cur and cur.get("status") != "cancelled":
                if ret == 0 and Path(cur["output_path"]).exists():
                    cur["status"] = "completed"
                    cur["stage"] = "处理与检测已完成"
                    cur["percent"] = 100
                    cur["finished_at"] = _now_iso()
                    qa_path = Path(cur["report_prefix"] + "_qa.json")
                    if qa_path.exists():
                        qa_data = json.loads(qa_path.read_text(encoding="utf-8"))
                        cur["summary_preview"] = self._extract_preview(qa_data.get("summary") or {})
                else:
                    cur["status"] = "failed"
                    cur["stage"] = "处理失败，请查看日志排查"
                    cur["finished_at"] = _now_iso()
                    tail = " | ".join((cur.get("logs") or [])[-3:])
                    cur["error"] = f"引擎返回非零退出码 ({ret})：{tail[:300]}"
                self._write_meta(run_id, cur)
        except Exception as exc:
            cur = self._read_meta(run_id)
            if cur and cur.get("status") != "cancelled":
                cur["status"] = "failed"
                cur["stage"] = "运行异常"
                cur["error"] = str(exc)[:300]
                cur["finished_at"] = _now_iso()
                self._write_meta(run_id, cur)
        finally:
            with self._lock:
                self._processes.pop(run_id, None)
                if self._active_run_id == run_id:
                    self._active_run_id = None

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
            "output_fact_accuracy_rate": summary.get("output_fact_accuracy_rate"),
            "zhuque_status": zq.get("status", "disabled"),
            "zhuque_orig_ai_pct": wd["orig"]["ai_pct"] if wd else None,
            "zhuque_final_ai_pct": wd["final"]["ai_pct"] if wd else None,
        }

    def cancel_run(self, run_id: str) -> dict[str, Any]:
        meta = self._read_meta(run_id)
        if not meta:
            raise FileNotFoundError("未找到指定任务")
        with self._lock:
            proc = self._processes.get(run_id)
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        meta["status"] = "cancelled"
        meta["stage"] = "已由用户手动取消"
        meta["finished_at"] = _now_iso()
        meta["logs"] = (meta.get("logs") or [])[-200:] + [f"[{_now_iso()}] 任务已取消"]
        self._write_meta(run_id, meta)
        with self._lock:
            if self._active_run_id == run_id:
                self._active_run_id = None
        return meta

    def delete_run(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            if self._active_run_id == run_id:
                raise RuntimeError("无法删除正在运行中的任务，请先取消")
        rdir = self._run_dir(run_id)
        if not rdir.exists():
            raise FileNotFoundError("任务不存在")
        shutil.rmtree(rdir)
        return {"ok": True, "run_id": run_id}

    def rerun_zhuque_on_run(
        self,
        run_id: str,
        mode: str = "merge",
        max_tokens_budget: int = 60_000,
    ) -> dict[str, Any]:
        """Call Tencent Zhuque API on an already-completed run (or standalone uploaded doc) and update reports."""
        meta = self._read_meta(run_id)
        if not meta:
            raise FileNotFoundError("未找到指定任务")

        zq_key = _load_zq_key(env_path=self.env_path)
        qa_path = Path(meta["report_prefix"] + "_qa.json")

        # Case A: Completed de-AIGC run -> evaluate before vs after and update QA JSON + HTML report
        if qa_path.exists():
            qa = json.loads(qa_path.read_text(encoding="utf-8"))
            paras = qa.get("paragraphs") or []
            src_list = [r.get("source", "") for r in paras]
            out_list = [r.get("output", "") for r in paras]
            zq_res = evaluate_paper_with_zhuque(
                source_paras=src_list,
                rewritten_paras=out_list,
                api_key=zq_key,
                mode=mode,
                max_tokens_budget=max_tokens_budget,
            )
            per_map = {row["body_idx"]: row for row in (zq_res.get("per_paragraph") or [])}
            for r in paras:
                row = per_map.get(r.get("body_idx"))
                if row:
                    r["orig_zhuque_conf"] = row["orig_conf"]
                    r["final_zhuque_conf"] = row["final_conf"]
            summary = qa.get("summary") or {}
            summary["zhuque_eval"] = zq_res
            qa["summary"] = summary
            qa["paragraphs"] = paras
            qa_path.write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")

            from scripts.release_deaigc import write_html_diff_report

            html_path = Path(meta["report_prefix"] + "_diff_report.html")
            write_html_diff_report(html_path, meta.get("filename", "paper.docx"), summary, paras)
            meta["summary_preview"] = self._extract_preview(summary)
            self._write_meta(run_id, meta)
            return self.get_run_detail(run_id)

        # Case B: Uploaded raw file -> standalone original-document Zhuque check
        in_path = Path(meta["input_path"])
        if not in_path.exists():
            raise FileNotFoundError("原始论文文件不存在")
        body_paras = _extract_body_paragraphs_from_file(in_path, self._run_dir(run_id))
        if not body_paras:
            raise RuntimeError("未能从文档中提取到正文段落，无法执行朱雀检测")

        zq_res = evaluate_paper_with_zhuque(
            source_paras=body_paras,
            rewritten_paras=body_paras,
            api_key=zq_key,
            mode="merge" if mode not in ("merge", "full") else mode,
            max_tokens_budget=max_tokens_budget,
        )
        return {
            "run_id": run_id,
            "filename": meta["filename"],
            "n_paras": len(body_paras),
            "standalone": True,
            "zhuque_eval": zq_res,
        }

    def list_runs(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        if not self.runs_dir.exists():
            return items
        for sub in sorted(self.runs_dir.iterdir(), key=lambda p: p.name, reverse=True):
            if not sub.is_dir():
                continue
            meta = self._read_meta(sub.name)
            if not meta:
                continue
            # Auto-heal stale "running" records from an unclean process exit
            with self._lock:
                is_live = sub.name in self._processes
            if meta.get("status") == "running" and not is_live:
                meta["status"] = "failed"
                meta["stage"] = "服务重启导致任务中断"
                meta["error"] = "后台进程已结束，请重新运行"
                self._write_meta(sub.name, meta)
            items.append(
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
        return items[:40]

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


def make_handler_class(app: SinphonyApp) -> type[BaseHTTPRequestHandler]:
    class SinphonyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep server stdout tidy unless SINPHONY_DEBUG=1
            if os.environ.get("SINPHONY_DEBUG") == "1":
                super().log_message(format, *args)

        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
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
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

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
                    target = (app.static_dir / rel).resolve()
                    if not str(target).startswith(str(app.static_dir.resolve())) or not target.is_file():
                        self._send_json({"error": "静态资源不存在"}, 404)
                        return
                    ctype, _ = mimetypes.guess_type(str(target))
                    self._send_bytes(target.read_bytes(), ctype or "application/octet-stream")
                    return

                if path == "/api/status":
                    self._send_json(app.get_status())
                    return

                if path == "/api/runs":
                    self._send_json({"runs": app.list_runs()})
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
                self._send_json({"error": f"服务内部错误: {exc}"}, 500)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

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

                if path == "/api/upload":
                    length = int(self.headers.get("Content-Length", "0") or "0")
                    if length <= 0:
                        self._send_json({"error": "上传内容为空"}, 400)
                        return
                    if length > MAX_UPLOAD_BYTES:
                        self._send_json({"error": f"文件大小超过 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB 限制"}, 413)
                        return
                    raw_name = self.headers.get("X-Filename") or urllib.parse.parse_qs(parsed.query).get("filename", ["paper.docx"])[0]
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
                    )
                    self._send_json(meta, HTTPStatus.ACCEPTED)
                    return

                m_cancel = re.match(r"^/api/runs/([a-zA-Z0-9_-]+)/cancel$", path)
                if m_cancel:
                    self._send_json(app.cancel_run(m_cancel.group(1)))
                    return

                m_zq = re.match(r"^/api/runs/([a-zA-Z0-9_-]+)/zhuque$", path)
                if m_zq:
                    body = self._read_json_body()
                    res = app.rerun_zhuque_on_run(
                        run_id=m_zq.group(1),
                        mode=str(body.get("mode", "merge")),
                        max_tokens_budget=int(body.get("zhuque_budget", 60_000)),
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
                self._send_json({"error": f"请求处理失败: {exc}"}, 500)

        def do_DELETE(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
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
                self._send_json({"error": str(exc)}, 500)

    return SinphonyHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 7860,
    app: SinphonyApp | None = None,
) -> ThreadingHTTPServer:
    instance = app or SinphonyApp()
    handler_cls = make_handler_class(instance)
    return ThreadingHTTPServer((host, port), handler_cls)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sinphony Paper — Minimalist Pink Academic De-AIGC Web GUI")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="Bind port (default: 7860)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser on startup")
    args = parser.parse_args()

    server = create_server(host=args.host, port=args.port)
    actual_port = server.server_address[1]
    url = f"http://{args.host}:{actual_port}"
    print(f"🌸 {APP_NAME} ({APP_VERSION}) is running at {url}", flush=True)
    print("   Press Ctrl+C to stop the server.", flush=True)

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Sinphony Paper...", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
