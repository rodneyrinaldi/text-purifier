"""Comparação página a página: guarda o que foi reconhecido e renderiza a página original.

A renderização usa um processo só dela: o PyMuPDF não é seguro entre threads e, no pool do OCR,
o pedido esperaria a fila de páginas do processamento."""

import logging
import os
import threading
from concurrent.futures.process import BrokenProcessPool
from typing import Any, Dict, List, Optional

from . import extract
from .quality import health_level
from .workers import WorkerPool

logger = logging.getLogger("text_purifier.preview")

_POOL = WorkerPool(1)
_POOL_LOCK = threading.Lock()   # um pedido por vez; também impede apagar o PDF durante a renderização
RENDER_TIMEOUT = 60

_FIELDS = ("page", "autos", "health", "method", "flags", "text", "ocr_text", "blank", "words", "ocr_conf",
           "coverage", "agreement")


class PreviewUnavailable(Exception):
    pass


def shutdown_preview() -> None:
    _POOL.close(kill=True)


class PageStore:
    """Páginas de um processamento e os arquivos necessários para exibi-las."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pages: Dict[int, Dict[str, Any]] = {}
        self._ctx: Optional[Dict[str, Any]] = None
        self._files: List[str] = []
        self.closed = False
        self.final = False

    def own_file(self, path: str) -> None:
        """O arquivo passa a ser apagado por `close()`."""
        with self._lock:
            self._files.append(path)

    def set_context(self, ctx: Dict[str, Any]) -> None:
        with self._lock:
            self._ctx = dict(ctx)

    def put(self, p: Dict[str, Any]) -> None:
        with self._lock:
            if self.closed:
                return
            data = {k: p.get(k) for k in _FIELDS}
            data["flags"] = list(p.get("flags") or [])
            data["rotation"] = p.get("rotation") or 0
            data["level"] = health_level(p["health"])
            data["ai"] = bool(p.get("vision_used") or p.get("llm_corrected"))
            # texto como saiu da leitura, antes da IA e do pós-processamento
            previous = self._pages.get(p["page"])
            data["read_text"] = previous["read_text"] if previous else (p.get("text") or "")
            self._pages[p["page"]] = data

    def finalize(self, pages: List[Dict[str, Any]]) -> None:
        for p in pages:
            self.put(p)
        self.final = True

    def page(self, n: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            if self.closed:
                raise PreviewUnavailable("A comparação não está mais disponível: o PDF deste processamento já foi apagado.")
            data = self._pages.get(n)
            return {**data, "final": self.final} if data else None

    def image(self, n: int, side: int) -> bytes:
        with _POOL_LOCK:
            page = self.page(n)
            if page is None or self._ctx is None:
                raise PreviewUnavailable("Página ainda não lida.")
            try:
                return _POOL.submit(extract.page_preview_jpeg, self._ctx, n, side,
                                    page["rotation"]).result(timeout=RENDER_TIMEOUT)
            except (BrokenProcessPool, TimeoutError) as exc:
                _POOL.close(kill=True)
                raise RuntimeError("o renderizador foi reiniciado; tente novamente") from exc

    def close(self) -> None:
        """Descarta as páginas e apaga os arquivos."""
        with _POOL_LOCK:
            with self._lock:
                if self.closed:
                    return
                self.closed = True
                files, self._files = self._files, []
                self._pages, self._ctx = {}, None
            if _POOL.active:  # no Windows, um arquivo aberto não pode ser apagado
                try:
                    _POOL.submit(extract.close_cache).result(timeout=10)
                except Exception:
                    _POOL.close(kill=True)
        for path in files:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            except OSError:
                logger.warning("Arquivo temporário não pôde ser apagado agora: %s", path)
