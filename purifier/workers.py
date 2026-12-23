"""Pools de processos que podem ser encerrados na hora, inclusive os `tesseract` filhos."""

import logging
import multiprocessing
import shutil
import sys
import tempfile
import threading
from concurrent.futures import Future, ProcessPoolExecutor
from typing import Any, Callable, List, Optional

import psutil

logger = logging.getLogger("text_purifier.workers")


def _init_worker(tmp_dir: str) -> None:
    # as imagens temporárias do Tesseract ficam em pasta própria, apagada junto com o pool
    tempfile.tempdir = tmp_dir


def _kill_tree(pids: List[int]) -> None:
    """Encerra os processos e seus filhos. Suspende antes, para nenhum filho novo surgir no meio."""
    workers: List[psutil.Process] = []
    children: List[psutil.Process] = []
    for pid in pids:
        try:
            proc = psutil.Process(pid)
            proc.suspend()
            workers.append(proc)
            children.extend(proc.children(recursive=True))
        except psutil.Error:
            continue
    for proc in workers + children:
        try:
            proc.kill()
        except psutil.Error:
            pass
    # Nesta ordem: em contêiner sem init, os filhos só passam a ser nossos (e só então podem ser
    # recolhidos, em vez de virarem zumbis) depois que o worker termina.
    psutil.wait_procs(workers, timeout=3)
    psutil.wait_procs(children, timeout=2)


class WorkerPool:
    """ProcessPoolExecutor criado sob demanda."""

    def __init__(self, max_workers: int) -> None:
        self.max_workers = max_workers
        self._lock = threading.Lock()
        self._executor: Optional[ProcessPoolExecutor] = None
        self._tmp_dir: Optional[str] = None

    def submit(self, fn: Callable[..., Any], *args: Any) -> "Future[Any]":
        with self._lock:
            if self._executor is None:
                method = "spawn" if sys.platform == "win32" else "forkserver"
                self._tmp_dir = tempfile.mkdtemp(prefix="tp-pool-")
                self._executor = ProcessPoolExecutor(
                    max_workers=self.max_workers, mp_context=multiprocessing.get_context(method),
                    initializer=_init_worker, initargs=(self._tmp_dir,))
            return self._executor.submit(fn, *args)

    @property
    def active(self) -> bool:
        return self._executor is not None

    def close(self, kill: bool = False) -> None:
        """Encerra o pool. `kill=True` não espera as tarefas em andamento."""
        with self._lock:
            executor, self._executor = self._executor, None
            tmp_dir, self._tmp_dir = self._tmp_dir, None
        if executor is None:
            return
        try:
            if kill:
                pids = [p.pid for p in list((getattr(executor, "_processes", None) or {}).values()) if p.pid]
                executor.shutdown(wait=False, cancel_futures=True)
                _kill_tree(pids)
            else:
                executor.shutdown(wait=True, cancel_futures=True)
        except Exception:
            logger.exception("Falha ao encerrar o pool de processos")
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)
