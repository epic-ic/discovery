"""Discover a local server and configure one isolated OpenCode client."""

import argparse
import json
import os
import urllib.request
from pathlib import Path

from examples.malaria.fit import ROOT

from .prompts import role
from .sandbox import config_home

#: the provider ID the per-agent OpenCode config defines, so a model is
#: referenced as `local/<the id the server serves>`.
OPENCODE_PROVIDER = "local"

#: the repository's own OpenCode configuration: what the local model is, how much
#: it can hold and which reasoning variants it has. Each agent's config is built
#: from it rather than restating it, so the two cannot drift.
OPENCODE_CONFIG = ROOT / "opencode.json"

#: tokens one OpenCode reply may use when neither the flag nor `opencode.json` says
OUTPUT_LIMIT = 16384

#: OpenCode's version of `TOOLS`. Its tools cannot be named positively, so this
#: denies what `TOOLS` leaves out and keeps the rest. The base policy every agent
#: starts from allows everything and asks only for external paths and `.env`
#: reads; the last matching rule wins, so these override it. `question` is denied
#: because nobody is there to answer it.
OPENCODE_PERMISSIONS = [
    {"action": "external_directory", "resource": "*", "effect": "deny"},
    {"action": "webfetch", "resource": "*", "effect": "deny"},
    {"action": "websearch", "resource": "*", "effect": "deny"},
    {"action": "subagent", "resource": "*", "effect": "deny"},
    {"action": "skill", "resource": "*", "effect": "deny"},
    {"action": "question", "resource": "*", "effect": "deny"},
]


def repository_model(settings: argparse.Namespace) -> tuple[str | None, dict]:
    """The server url and the model entry the repository's `opencode.json` names.

    `(None, {})` when there is no such file, or `--opencode-config ''`.
    """
    path = Path(settings.opencode_config) if settings.opencode_config else None
    if path is None or not path.is_file():
        return None, {}
    config = json.loads(path.read_text())
    provider_id, _, model_id = (config.get("model") or "").partition("/")
    provider = (config.get("providers") or {}).get(provider_id) or {}
    return (provider.get("settings") or {}).get("baseURL"), (provider.get("models") or {}).get(model_id) or {}


def local(settings: argparse.Namespace) -> None:
    """Fill in what an OpenCode round needs to know about the server it draws on.

    Done before any sandbox is built, so a server that is down or refuses the
    key stops the run here rather than as N agents failing one by one. What the
    flags leave unsaid comes from the server first -- it knows its own slots --
    and then from `opencode.json`.
    """
    url, entry = repository_model(settings)
    settings.url = settings.url or url
    if not settings.url:
        raise SystemExit("--cli opencode needs --url, $DISCOVERY_URL or a baseURL in opencode.json")
    key = os.environ.get(settings.api_key_env) if settings.api_key_env else None
    if settings.api_key_env and not key:
        raise SystemExit(f"${settings.api_key_env} is not set; --api-key-env '' for a server without a key")
    model, context, slots = served(settings.url, key, settings.model)
    settings.model = settings.model or model
    limit = entry.get("limit") or {}
    settings.context_limit = settings.context_limit or context or limit.get("context")
    settings.output_limit = settings.output_limit or limit.get("output")
    if not settings.context_limit:
        raise SystemExit(f"{settings.url} does not report a context length; pass --context-limit")
    variants = [variant.get("id") for variant in entry.get("variants") or []]
    if settings.variant and variants and settings.variant not in variants:
        raise SystemExit(f"--variant {settings.variant} is not one of opencode.json's {variants}")
    print(
        f"server  {settings.url}: {model}, {settings.context_limit} tokens per request"
        + (f", variant {settings.variant}" if settings.variant else "")
    )
    if slots and slots < settings.concurrency:
        # Not refused, because a queue is not wrong -- but the agents are told a
        # wall-clock budget, and time spent waiting for a slot comes out of it.
        print(
            f"        {slots} slot(s) for {settings.concurrency} agents at once: "
            f"they will queue inside their {settings.session_timeout / 60:.0f}min budget"
        )


def served(url: str, key: str | None, wanted: str | None = None) -> tuple[str, int | None, int | None]:
    """The model a local server offers, the context one request may use, and its slots.

    With `wanted`, the context is read from that model's card, never from
    another's: a server offering several says nothing about one it does not list.

    The context is per request rather than per server: llama.cpp divides its
    `n_ctx` between parallel slots and reports one slot's share in `/props`,
    while vLLM reports `max_model_len` on the model card. Neither is assumed --
    a server that reports neither leaves `--context-limit` to be given.
    """
    offered = (fetch(f"{url.rstrip('/')}/models", key) or {}).get("data") or []
    if not offered:
        raise SystemExit(f"{url} serves no models, or did not accept the key")
    card = next((card for card in offered if card.get("id") == wanted), None) if wanted else offered[0]
    context = (card.get("max_model_len") or (card.get("meta") or {}).get("n_ctx")) if card else None
    # `/props` lives beside `/v1` rather than under it, and only llama.cpp has it
    props = fetch(f"{url.rstrip('/').removesuffix('/v1')}/props", key) or {}
    slot = (props.get("default_generation_settings") or {}).get("n_ctx")
    return (card["id"] if card else wanted), slot or context, props.get("total_slots")


def fetch(url: str, key: str | None) -> dict | None:
    """One GET against the server as json, or `None` if it has no such route."""
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as response:
            return json.load(response)
    except (OSError, ValueError):
        return None


def opencode_config(settings: argparse.Namespace) -> dict:
    """The one OpenCode configuration an agent reads, in the V2 shape.

    The model entry -- its name, capabilities and reasoning variants -- is the
    repository's `opencode.json`'s, with the limits this server actually has. The
    model's `capabilities` and `limit` are stated rather than left to
    OpenCode's fallbacks for an uncatalogued model -- 200k context, 32k output,
    image input -- which describe no local server. `reasoningField` is where
    llama.cpp streams a reasoning model's thinking; without it the thinking is
    neither recorded nor sent back on the next turn.

    `headerTimeout` is the wait for a response to start, five minutes by
    default, and a server with fewer slots than agents queues requests for
    longer than that. It is bounded by the session instead, which already kills
    an agent that waits too long.
    """
    _, entry = repository_model(settings)
    model: dict = (
        {"name": settings.model, "capabilities": {"tools": True, "input": ["text"], "output": ["text"]}}
        | {key: value for key, value in entry.items() if key != "limit"}
        | {"limit": {"context": settings.context_limit, "output": settings.output_limit or OUTPUT_LIMIT}}
    )
    if settings.reasoning_field:
        model["compatibility"] = {"reasoningField": settings.reasoning_field}
    provider: dict = {
        "name": "Local OpenAI-compatible server",
        "package": "@opencode/ai/providers/openai-compatible",
        "settings": {"baseURL": settings.url, "headerTimeout": int(settings.session_timeout * 1000)},
        "models": {settings.model: model},
    }
    if settings.api_key_env:
        provider["env"] = [settings.api_key_env]
    return {
        "$schema": "https://opencode.ai/config.json",
        "model": f"{OPENCODE_PROVIDER}/{settings.model}",
        "update": "disable",
        "share": "disabled",
        "snapshots": False,
        "websearch": False,
        "providers": {OPENCODE_PROVIDER: provider},
        "permissions": OPENCODE_PERMISSIONS,
    }


def opencode_home(settings: argparse.Namespace, path: Path) -> Path:
    """Write one agent's OpenCode home beside its sandbox, and return it.

    Beside rather than inside, like `CLAUDE_CONFIG_DIR`: the agent should not
    find its own configuration, or its role, by listing its working directory.
    """
    home = config_home(path)
    config = home / ".config" / "opencode"
    config.mkdir(parents=True, exist_ok=True)
    (config / "opencode.json").write_text(json.dumps(opencode_config(settings), indent=2) + "\n")
    (config / "AGENTS.md").write_text(role(settings) + "\n")
    return home
