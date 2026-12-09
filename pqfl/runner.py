"""Run a blocking function so that Ctrl+C always stops the program, including on Windows.

Why: Flower's start_server/start_client block the main thread inside low-level waits (gRPC,
thread locks). On Windows, Python cannot deliver Ctrl+C while the main thread is blocked there,
so the program ignores it. Here the blocking call runs in a background thread and the main
thread only sleeps in short steps, so Ctrl+C is noticed within half a second.
"""
from __future__ import annotations

import os
import threading
import time


def _disable_flower_signal_handlers() -> None:
    """Stop Flower installing its own Ctrl+C handlers.

    Flower's start_server/start_client call `register_signal_handlers`, which uses signal.signal and
    therefore only works in the main thread. We run Flower in a background thread and handle Ctrl+C
    ourselves, so we replace that function with a no-op in the two modules that call it.
    Checked against Flower 1.45; if a future version moves it, this simply does nothing.
    """
    import importlib

    for mod_name in ("flwr.compat.server.app", "flwr.supernode.start_client_internal"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if hasattr(mod, "register_signal_handlers"):
            mod.register_signal_handlers = lambda *args, **kwargs: None


def run_interruptible(target, name: str, on_exit=None) -> None:
    """Run `target()` in a daemon thread; return when it finishes, or exit on Ctrl+C.

    on_exit: optional cleanup called once when Ctrl+C is pressed (e.g. stop the key service).
    """
    _disable_flower_signal_handlers()
    error: list[BaseException] = []

    def _run():
        try:
            target()
        except BaseException as e:  # noqa: BLE001 - re-raised in the main thread below
            error.append(e)

    t = threading.Thread(target=_run, name=name, daemon=True)
    t.start()
    try:
        while t.is_alive():
            t.join(0.5)  # short waits keep the main thread able to receive Ctrl+C
    except KeyboardInterrupt:
        print(f"\n[{name}] Ctrl+C received, shutting down")
        if on_exit is not None:
            try:
                on_exit()
            except Exception as e:  # noqa: BLE001 - best-effort cleanup
                print(f"[{name}] cleanup error: {e}")
        # Flower's gRPC threads do not stop on request; end the process immediately.
        # CSV rows are flushed on every write, so no results are lost.
        os._exit(130)
    if error:
        raise error[0]
