from __future__ import annotations

import aiohttp
import pytest
from aiohttp import web

from ground_control.auth import TokenCheck, bearer


async def test_answers_are_cached():
    asked = []

    async def ask(token):
        asked.append(token)
        return token == "good"

    check = TokenCheck("http://ha.invalid", ask=ask)
    assert await check.valid("good")
    assert await check.valid("good")
    assert not await check.valid("bad")
    assert not await check.valid(None)
    assert asked == ["good", "bad"]


async def test_home_assistant_down_keeps_known_tokens():
    up = {"on": True}

    async def ask(token):
        if not up["on"]:
            raise aiohttp.ClientError("down")
        return True

    check = TokenCheck("http://ha.invalid", ask=ask)
    assert await check.valid("known")
    check._cache = {k: (v, 0.0) for k, (v, _) in check._cache.items()}  # expire
    up["on"] = False
    assert await check.valid("known")
    assert not await check.valid("new")
    assert await check.check("new") is None


@pytest.mark.parametrize("status, verdict", [(200, True), (401, False), (403, False),
                                             (400, None), (404, None), (502, None)])
async def test_only_a_refusal_from_home_assistant_refuses_a_token(aiohttp_server, caplog, status, verdict):
    """A proxy can answer 404 while Home Assistant is down, which says nothing about the token (#49)."""
    async def api_root(request):
        return web.Response(status=status)

    app = web.Application()
    app.router.add_get("/api/", api_root)
    server = await aiohttp_server(app)
    check = TokenCheck(str(server.make_url("")).rstrip("/"))
    try:
        assert await check.check("one") is verdict
        assert await check.check("two") is verdict
    finally:
        await check.close()
    # Logged once a minute, however many kiosks ask.
    assert caplog.text.count("could not reach Home Assistant") == (1 if verdict is None else 0)


def test_bearer():
    assert bearer("Bearer abc") == "abc"
    assert bearer("bearer abc ") == "abc"
    assert bearer("Basic x") is None
    assert bearer(None) is None
