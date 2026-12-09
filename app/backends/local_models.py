"""Local ML model discovery, explicit user-confirmed downloads, device selection, and LRU-1 eviction."""

from __future__ import annotations

import gc
import logging
import os
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests
from pydantic import BaseModel

from app.config.settings import AppSettings, CatalogModel, load_model_catalog
from app.core.exceptions import (
    ConfigurationError,
    ModelNotInstalledError,
)

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

logger = logging.getLogger(__name__)


class DownloadProgress(BaseModel):
    """Progress state for a user-confirmed local model weight download."""

    model_id: str
    status: str = "idle"  # idle | downloading | completed | failed
    bytes_downloaded: int = 0
    total_bytes: int = 0
    percent: float = 0.0
    error: Optional[str] = None
    target_path: str = ""


class LocalModelManager:
    """Manages local weights in-place or in ``weights/`` with explicit download consent and memory eviction."""

    def __init__(self, settings: AppSettings, catalog: Optional[List[CatalogModel]] = None) -> None:
        self.settings = settings
        self.catalog: Dict[str, CatalogModel] = {
            m.id: m for m in (catalog if catalog is not None else load_model_catalog())
        }
        self._lock = threading.RLock()
        self._loaded_key: Optional[str] = None
        self._loaded_obj: Any = None
        self._downloads: Dict[str, DownloadProgress] = {}

    def select_device(self, requested: Optional[str] = None) -> str:
        """Select optimal available compute device (``mps``, ``cuda``, or ``cpu``)."""
        req = (requested or self.settings.device or "auto").strip().lower()
        if req in {"cpu", "mps", "cuda"}:
            return req
        if req.startswith("cuda:"):
            return req
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return "mps"
        except Exception:
            pass
        return "cpu"

    def _resolve_relative(self, rel_path: str) -> Path:
        p = Path(rel_path)
        return p if p.is_absolute() else (self.settings.project_root / p).resolve()

    def get_catalog_entry(self, model_id: str) -> CatalogModel:
        if model_id not in self.catalog:
            raise ConfigurationError(f"Unknown local model ID: {model_id!r}")
        return self.catalog[model_id]

    def check_installed(self, model_id: str) -> Tuple[bool, Path, List[str]]:
        """Check whether primary weight and all required companion weights exist on disk."""
        entry = self.get_catalog_entry(model_id)
        primary = self._resolve_relative(entry.relative_path)
        missing: List[str] = []
        if not primary.is_file() or primary.stat().st_size == 0:
            missing.append(entry.relative_path)
        for dep in entry.dependencies:
            dep_path = self._resolve_relative(dep.relative_path)
            if not dep_path.is_file() or dep_path.stat().st_size == 0:
                missing.append(dep.relative_path)
        return len(missing) == 0, primary, missing

    def resolve_model_path(self, model_id: str) -> Path:
        """Return resolved local path or raise ``ModelNotInstalledError`` (never downloads silently)."""
        installed, primary, missing = self.check_installed(model_id)
        if not installed:
            raise ModelNotInstalledError(
                f"Model '{model_id}' is not installed on disk (missing: {', '.join(missing)}). "
                "Confirm and click Download Model in the Dashboard before running inference."
            )
        return primary

    def resolve_dependency_path(self, model_id: str, dep_id: str) -> Path:
        entry = self.get_catalog_entry(model_id)
        for dep in entry.dependencies:
            if dep.id == dep_id:
                p = self._resolve_relative(dep.relative_path)
                if not p.is_file() or p.stat().st_size == 0:
                    raise ModelNotInstalledError(
                        f"Missing dependency '{dep.name}' at {dep.relative_path} for model '{model_id}'."
                    )
                return p
        raise ConfigurationError(f"Model '{model_id}' has no dependency named '{dep_id}'.")

    def list_models(self) -> List[Dict[str, Any]]:
        """Return status, size, dependencies, and install state for all cataloged models."""
        items: List[Dict[str, Any]] = []
        total_installed_mb = 0.0
        for entry in self.catalog.values():
            installed, primary, missing = self.check_installed(entry.id)
            actual_mb = 0.0
            if primary.is_file():
                actual_mb += primary.stat().st_size / (1024 * 1024)
            for dep in entry.dependencies:
                dp = self._resolve_relative(dep.relative_path)
                if dp.is_file():
                    actual_mb += dp.stat().st_size / (1024 * 1024)
            total_installed_mb += actual_mb
            dl_state = self._downloads.get(entry.id)
            items.append(
                {
                    "id": entry.id,
                    "name": entry.name,
                    "family": entry.family,
                    "methods": entry.methods,
                    "installed": installed,
                    "resolved_path": str(primary),
                    "relative_path": entry.relative_path,
                    "missing_files": missing,
                    "size_mb": entry.size_mb,
                    "actual_size_mb": round(actual_mb, 2),
                    "min_vram_gb": entry.min_vram_gb,
                    "license": entry.license,
                    "can_download": bool(entry.download_url),
                    "download_url": entry.download_url,
                    "requires_download_confirm": entry.requires_download_confirm,
                    "bundled": entry.bundled,
                    "preinstalled_source": entry.preinstalled_source,
                    "deletable": (not bool(entry.bundled or entry.preinstalled_source)) and primary.is_file(),
                    "notes": entry.notes,
                    "download_state": dl_state.model_dump() if dl_state else None,
                    "loaded": self._loaded_key is not None and self._loaded_key.startswith(f"{entry.id}:"),
                }
            )
        return items

    def storage_summary(self) -> Dict[str, Any]:
        models = self.list_models()
        installed_count = sum(1 for m in models if m["installed"])
        disk_mb = round(sum(m["actual_size_mb"] for m in models), 2)
        return {
            "total_catalog_models": len(models),
            "installed_models": installed_count,
            "total_disk_mb": disk_mb,
            "weights_dir": str(self.settings.weights_dir),
            "active_loaded_key": self._loaded_key,
            "selected_device": self.select_device(),
        }

    def get_download_progress(self, model_id: str) -> DownloadProgress:
        return self._downloads.get(model_id, DownloadProgress(model_id=model_id))

    def download_model(self, model_id: str, *, confirmed: bool = False, hf_token: str = "") -> DownloadProgress:
        """Synchronously download missing weight(s) into ``weights/`` ONLY when ``confirmed=True``."""
        if not confirmed:
            raise ConfigurationError(
                f"Download of model '{model_id}' requires explicit user confirmation (confirmed=true)."
            )
        entry = self.get_catalog_entry(model_id)
        targets: List[Tuple[str, Path]] = []
        primary = self._resolve_relative(entry.relative_path)
        if not primary.is_file() or primary.stat().st_size == 0:
            if not entry.download_url:
                raise ConfigurationError(f"Model '{model_id}' has no download URL configured.")
            targets.append((entry.download_url, primary))
        for dep in entry.dependencies:
            dp = self._resolve_relative(dep.relative_path)
            if not dp.is_file() or dp.stat().st_size == 0:
                if not dep.download_url:
                    raise ConfigurationError(f"Dependency '{dep.id}' has no download URL configured.")
                targets.append((dep.download_url, dp))

        if not targets:
            prog = DownloadProgress(
                model_id=model_id,
                status="completed",
                percent=100.0,
                target_path=str(primary),
            )
            self._downloads[model_id] = prog
            return prog

        prog = DownloadProgress(model_id=model_id, status="downloading", target_path=str(primary))
        self._downloads[model_id] = prog

        from urllib.parse import urlparse

        token = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or ""
        if not token:
            hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
            tok_file = hf_home / "token"
            if tok_file.is_file():
                try:
                    token = tok_file.read_text(encoding="utf-8").strip()
                except OSError:
                    token = ""

        try:
            for url, dest in targets:
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = dest.with_suffix(dest.suffix + ".part")
                req_headers: Dict[str, str] = {}
                host = (urlparse(url).hostname or "").lower()
                if token and (host == "huggingface.co" or host.endswith(".huggingface.co")):
                    req_headers["Authorization"] = f"Bearer {token}"
                with requests.get(url, stream=True, timeout=60, headers=req_headers) as resp:
                    if resp.status_code in (401, 403):
                        raise ConfigurationError(
                            f"HTTP {resp.status_code} downloading {url}. "
                            "For gated HuggingFace weights like sam3.pt, set HF_TOKEN or place weights manually."
                        )
                    resp.raise_for_status()
                    total = int(resp.headers.get("Content-Length") or 0)
                    prog.total_bytes = total
                    downloaded = 0
                    with tmp_path.open("wb") as fh:
                        for chunk in resp.iter_content(chunk_size=1024 * 512):
                            if not chunk:
                                continue
                            fh.write(chunk)
                            downloaded += len(chunk)
                            prog.bytes_downloaded = downloaded
                            if total > 0:
                                prog.percent = round(min(100.0, (downloaded / total) * 100.0), 1)
                tmp_path.replace(dest)
            prog.status = "completed"
            prog.percent = 100.0
            return prog
        except Exception as exc:
            prog.status = "failed"
            prog.error = str(exc)
            raise

    def start_download_async(self, model_id: str, *, confirmed: bool = False, hf_token: str = "") -> DownloadProgress:
        """Start background weight download thread after explicit user confirmation."""
        if not confirmed:
            raise ConfigurationError(
                f"Download of model '{model_id}' requires explicit user confirmation (confirmed=true)."
            )
        existing = self._downloads.get(model_id)
        if existing and existing.status == "downloading":
            return existing
        self.get_catalog_entry(model_id)
        prog = DownloadProgress(model_id=model_id, status="downloading", target_path=str(self._resolve_relative(self.catalog[model_id].relative_path)))
        self._downloads[model_id] = prog

        def _worker() -> None:
            try:
                self.download_model(model_id, confirmed=True, hf_token=hf_token)
            except Exception as exc:
                logger.warning("Model download failed for %s: %s", model_id, exc)

        t = threading.Thread(target=_worker, name=f"dl-{model_id}", daemon=True)
        t.start()
        return prog

    def delete_downloaded_model(self, model_id: str) -> bool:
        """Delete a downloaded model stored inside ``weights/`` (never deletes bundled weights)."""
        entry = self.get_catalog_entry(model_id)
        if entry.bundled or entry.preinstalled_source:
            raise ConfigurationError(
                f"Cannot delete bundled model weight '{entry.relative_path}'."
            )
        p = self._resolve_relative(entry.relative_path)
        if self._loaded_key and self._loaded_key.startswith(f"{model_id}:"):
            self.unload_active_model()
        if p.is_file():
            p.unlink()
            return True
        return False

    def unload_active_model(self) -> None:
        """Evict the currently loaded heavy model and reclaim GPU/MPS/CPU memory."""
        with self._lock:
            if self._loaded_obj is None:
                self._loaded_key = None
                return
            logger.info("Unloading active model cache key: %s", self._loaded_key)
            self._loaded_obj = None
            self._loaded_key = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                    torch.mps.empty_cache()
            except Exception:
                pass

    def get_or_load_model(self, cache_key: str, loader_fn: Callable[[], Any]) -> Any:
        """Return cached loaded model for ``cache_key``, evicting any previous heavy model."""
        with self._lock:
            if self._loaded_key == cache_key and self._loaded_obj is not None:
                return self._loaded_obj
            if self._loaded_obj is not None:
                self.unload_active_model()
            obj = loader_fn()
            self._loaded_key = cache_key
            self._loaded_obj = obj
            return obj
