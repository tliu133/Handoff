"""LED and push button on the takeover box (firmware/takeover_box), over USB serial.

Protocol, one line each way at 115200 baud:

    host -> box   "L1" / "L0"   LED on / off
                  "?"           ask for the state
    box  -> host  "B"           the button was pressed (debounced, once per press)
                  "S,<led>,<button>"   reply to "?"
"""

from __future__ import annotations

import threading
from typing import Protocol

BAUD = 115200


class _Port(Protocol):
    def write(self, data: bytes) -> int: ...
    def readline(self) -> bytes: ...
    def close(self) -> None: ...


class SerialIO:
    """SignalIO over a serial port. Pass ``port`` as a device path or an already open port object."""

    def __init__(self, port: str | _Port, baud: int = BAUD):
        if isinstance(port, str):
            import serial  # pyserial, only needed with the real box

            port = serial.Serial(port, baud, timeout=0.05)
        self._port = port
        self._led: bool | None = None
        self._presses = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        while not self._stop.is_set():
            line = self._port.readline()
            if line.strip() == b"B":
                with self._lock:
                    self._presses += 1

    def set_led(self, on: bool) -> None:
        on = bool(on)
        if on != self._led:  # do not flood the port at 30 Hz
            self._port.write(b"L1\n" if on else b"L0\n")
            self._led = on

    def button_pressed(self) -> bool:
        with self._lock:
            pressed = self._presses > 0
            self._presses = 0
        return pressed

    def close(self) -> None:
        self._stop.set()
        self._reader.join(timeout=1.0)
        try:
            self._port.write(b"L0\n")
        finally:
            self._port.close()


class KeyboardIO:
    """No box on the desk: the LED is printed and typing "b" + Enter is the button."""

    def __init__(self, console) -> None:
        self.console = console
        self._led = False
        self._pending: list[str] = []

    def set_led(self, on: bool) -> None:
        if bool(on) != self._led:
            self._led = bool(on)
            print("[LED ON]  take over: b + Enter" if self._led else "[LED off]", flush=True)

    def button_pressed(self) -> bool:
        line = self.console.poll()
        if line is None:
            return False
        if line == "b":
            return True
        self._pending.append(line)
        return False

    def other_line(self) -> str | None:
        """A typed line that was not the button (success / failure labels)."""
        return self._pending.pop(0) if self._pending else None

    def close(self) -> None:
        pass
