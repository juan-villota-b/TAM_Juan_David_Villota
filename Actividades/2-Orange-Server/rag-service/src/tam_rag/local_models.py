"""On-demand local Ollama: start/stop the PC service over Tailscale."""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable

from .config import Config

log = logging.getLogger(__name__)


class LocalError(RuntimeError):
    """The PC control service or Ollama is not available."""


class LocalModels:
    """Lease-based control of the Ollama service running on the user's PC.

    The Orange Pi never runs Ollama. When a browser session enables local
    models, this class asks the PC's tiny control daemon to start Ollama and
    keeps a lease alive. Closing the tab (sendBeacon), losing the lease or the
    control daemon's own timeout stops Ollama again.
    """

    def __init__(
        self,
        cfg: Config,
        models,
        on_disable: Callable[[], None] | None = None,
    ) -> None:
        self.cfg = cfg
        self.models = models
        self.on_disable = on_disable
        self.lock = threading.RLock()
        self.enabled = False
        self.last_heartbeat = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if cfg.local_control_url and cfg.local_control_token:
            self._thread = threading.Thread(
                target=self._watchdog, name="local-models-watchdog", daemon=True
            )
            self._thread.start()

    @property
    def configured(self) -> bool:
        return bool(self.cfg.local_control_url and self.cfg.local_control_token)

    def _control(self, path: str, method: str = "GET", timeout: float = 5.0) -> dict:
        if not self.configured:
            raise LocalError("El control de Ollama no está configurado.")
        request = urllib.request.Request(
            f"{self.cfg.local_control_url}{path}",
            data=b"" if method == "POST" else None,
            method=method,
            headers={
                "X-Control-Token": self.cfg.local_control_token,
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            try:
                message = json.loads(detail).get("error", detail)
            except ValueError:
                message = detail
            raise LocalError(message or f"El control respondió {exc.code}.") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LocalError(
                "El PC no está disponible por Tailscale o el control está apagado."
            ) from exc

    def status(self) -> dict:
        with self.lock:
            enabled = self.enabled
        state = {
            "enabled": enabled,
            "configured": self.configured,
            "control_online": False,
            "ollama": False,
            "active": False,
            "remaining": 0,
            "lease": self.cfg.local_lease_seconds,
        }
        if not self.configured:
            state["error"] = "El control de Ollama no está configurado."
            return state
        try:
            control = self._control("/status", timeout=2)
        except LocalError as exc:
            state["error"] = str(exc)
            return state
        state.update(
            {
                "control_online": True,
                "ollama": bool(control.get("ollama")),
                "active": bool(control.get("active")),
                "remaining": int(control.get("remaining", 0) or 0),
                "lease": int(control.get("lease", self.cfg.local_lease_seconds)),
            }
        )
        return state

    def enable(self) -> dict:
        with self.lock:
            if self.enabled:
                return self.status()
            self._control("/start", method="POST", timeout=60)
            self.models.set_local_enabled(True)
            self.enabled = True
            self.last_heartbeat = time.time()

        deadline = time.time() + 25
        while time.time() < deadline:
            if self.models.local.available(timeout=1.5):
                log.info("local models enabled; Ollama is up")
                return self.status()
            time.sleep(0.5)

        self.disable()
        raise LocalError("Ollama arrancó en el PC pero no respondió a tiempo.")

    def heartbeat(self) -> dict:
        with self.lock:
            if not self.enabled:
                raise LocalError("No hay una sesión local activa.")
            self._control("/heartbeat", method="POST", timeout=5)
            self.last_heartbeat = time.time()
        return self.status()

    def disable(self) -> dict:
        with self.lock:
            was_enabled = self.enabled
            self.enabled = False
            self.last_heartbeat = 0.0
            self.models.set_local_enabled(False)
        try:
            self._control("/stop", method="POST", timeout=20)
        except LocalError as exc:
            log.warning("local stop failed: %s", exc)
        if was_enabled and self.on_disable is not None:
            try:
                self.on_disable()
            except Exception:  # keep the service alive even if reindex fails
                log.exception("local model fallback failed")
        return self.status()

    def _expire(self) -> None:
        with self.lock:
            if not self.enabled:
                return
            self.enabled = False
            self.last_heartbeat = 0.0
            self.models.set_local_enabled(False)
        log.warning("local lease expired; asking the PC to stop Ollama")
        try:
            self._control("/stop", method="POST", timeout=10)
        except LocalError as exc:
            log.warning("lease stop failed: %s", exc)
        if self.on_disable is not None:
            try:
                self.on_disable()
            except Exception:
                log.exception("local model fallback failed after expiry")

    def _watchdog(self) -> None:
        interval = 5.0
        while not self._stop.wait(interval):
            with self.lock:
                enabled = self.enabled
                last = self.last_heartbeat
            if not enabled:
                continue
            if time.time() - last > self.cfg.local_lease_seconds:
                self._expire()
                continue
            try:
                control = self._control("/status", timeout=2)
            except LocalError:
                continue
            if not control.get("active") or not control.get("ollama"):
                self._expire()

    def shutdown(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
