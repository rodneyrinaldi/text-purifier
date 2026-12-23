"""Cancelamento de um processamento em andamento."""

import threading
from typing import Callable, List


class Cancelled(BaseException):
    """Processamento cancelado.

    Deriva de BaseException de propósito: os `except Exception` que registram falhas de página ou
    da IA e seguem adiante não podem engolir o cancelamento."""


class CancelToken:
    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._callbacks: List[Callable[[], None]] = []
        self.reason = "Processamento cancelado."

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def cancel(self, reason: str = "") -> None:
        with self._lock:
            if self._event.is_set():
                return
            if reason:
                self.reason = reason
            self._event.set()
            callbacks, self._callbacks = self._callbacks, []
        for callback in callbacks:
            self._call(callback)

    def check(self) -> None:
        if self._event.is_set():
            raise Cancelled(self.reason)

    def on_cancel(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Registra o que interrompe uma espera longa; devolve a função que desfaz o registro."""
        with self._lock:
            already = self._event.is_set()
            if not already:
                self._callbacks.append(callback)
        if already:
            self._call(callback)

        def remove() -> None:
            with self._lock:
                if callback in self._callbacks:
                    self._callbacks.remove(callback)
        return remove

    @staticmethod
    def _call(callback: Callable[[], None]) -> None:
        try:
            callback()
        except Exception:
            pass  # a espera que seria interrompida já terminou
