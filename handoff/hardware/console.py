"""Lines typed in the terminal while a control loop is running."""

from __future__ import annotations

import sys
import threading


class Console:
    def __init__(self) -> None:
        self._lines: list[str] = []
        self._lock = threading.Lock()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in sys.stdin:
            with self._lock:
                self._lines.append(line.strip().lower())

    def poll(self) -> str | None:
        with self._lock:
            return self._lines.pop(0) if self._lines else None

    def clear(self) -> None:
        with self._lock:
            self._lines.clear()
