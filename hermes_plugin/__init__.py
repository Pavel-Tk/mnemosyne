"""Mnemosyne memory plugin for Hermes.

Install: copy this folder to ~/.hermes/plugins/mnemosyne/ then run
`hermes memory setup` and select 'mnemosyne'. Requires the Mnemosyne service
running locally (uvicorn service.app:app).
"""

from __future__ import annotations

from .provider import MnemosyneMemoryProvider


def register(ctx) -> None:
    ctx.register_memory_provider(MnemosyneMemoryProvider())
