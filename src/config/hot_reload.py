"""Reload the local thresholds file and publish complete validation services."""

import asyncio
import logging
from collections.abc import Callable

from src.config import config as settings
from src.validation_service import ValidationService

POLL_INTERVAL = 5.0
logger = logging.getLogger(__name__)


class ConfigHotReload:
    """Watch file contents for the lifetime of one application."""

    def __init__(self, service: ValidationService):
        self._service = service
        self._last_contents = service.config.thresholds_contents

    async def watch(
        self,
        stop: asyncio.Event,
        publish: Callable[[ValidationService], None],
    ) -> None:
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=POLL_INTERVAL)
            except TimeoutError:
                candidate = await asyncio.to_thread(self._load_candidate)
                if candidate is not None and not stop.is_set():
                    self._service = candidate
                    publish(candidate)

    def _load_candidate(self) -> ValidationService | None:
        current = self._service
        try:
            contents = settings.THRESHOLDS_PATH.read_bytes()
        except OSError as exc:
            logger.warning("Unable to read thresholds.yaml (%s)", type(exc).__name__)
            return None

        if contents == self._last_contents:
            return None
        self._last_contents = contents

        try:
            config = current.config.with_reloaded_rules(contents)
            candidate = ValidationService(
                config, artifacts=current.artifacts, metrics=current.metrics
            )
        except Exception as exc:
            logger.warning("Rejected new thresholds.yaml (%s)", type(exc).__name__)
            return None

        if candidate.ruleset_checksum == current.ruleset_checksum:
            return None
        return candidate
