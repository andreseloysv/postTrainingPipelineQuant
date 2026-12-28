"""The local server behind the page: stored runs, the running one, and a button to start another."""

from __future__ import annotations

import asyncio
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.datastructures import Headers

from reflexive import configs
from reflexive.runner import Busy, Runner
from reflexive.store import Store

PAGE = Path(__file__).parent / "ui"
LOCAL = ("127.0.0.1", "localhost", "[::1]")
_PAUSE = 0.12  # seconds between two looks for new events


class SameSite:
    """There is no login, so other websites open in the same browser must not be able to read a run,
    start one or stop one. `hosts` empty: any name is fine, for a server that is meant to be reached
    from elsewhere."""

    def __init__(self, app, hosts: tuple[str, ...]):
        self.app, self.hosts = app, hosts

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        host, origin = headers.get("host", ""), headers.get("origin")
        known = not self.hosts or host.removesuffix(f":{urlsplit(f'//{host}').port}") in self.hosts
        if known and (origin is None or urlsplit(origin).netloc == host):
            return await self.app(scope, receive, send)
        if scope["type"] == "websocket":
            return await send({"type": "websocket.close", "code": 1008})
        return await PlainTextResponse("This server only answers its own page.", 403)(scope, receive, send)


class Page(StaticFiles):
    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        # Always ask whether a file changed: old and new modules must not be mixed after an update.
        response.headers["cache-control"] = "no-cache"
        return response


class Start(BaseModel):
    config: str


def create_app(store: Store, runner: Runner, hosts: tuple[str, ...] = LOCAL) -> FastAPI:
    app = FastAPI(title="Reflexive", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(SameSite, hosts=hosts)

    @app.get("/api/state")
    def state() -> dict:
        return {"configs": configs.listing()}

    @app.get("/api/runs")
    def runs() -> list[dict]:
        return [{key: run[key] for key in ("id", "name", "status", "events")} for run in store.runs()]

    @app.get("/api/runs/{run}/events")
    def events(run: int) -> list[dict]:
        return store.events(run)

    @app.post("/api/runs")
    def start(body: Start) -> dict:
        path = configs.find(body.config)
        if path is None:
            raise HTTPException(404, f"There is no config called {body.config}.")
        try:
            return {"run": runner.start(path)}
        except Busy as error:
            raise HTTPException(409, str(error)) from None
        except RuntimeError as error:
            raise HTTPException(500, str(error)) from None

    @app.post("/api/stop")
    def stop() -> dict:
        runner.stop()
        return {"stopping": runner.active}

    @app.websocket("/api/live")
    async def live(socket: WebSocket, run: int, after: int = 0) -> None:
        """Follows any run in the store, also one that was started in another terminal. Words that are
        still being written are only known for the run this server started."""
        await socket.accept()
        gone = asyncio.ensure_future(socket.receive())
        seen = 0
        try:
            while not gone.done():
                for event in store.events(run, after):
                    await socket.send_json(event)
                    after = event["seq"]
                seen, texts = runner.texts(run, seen)
                for event in texts:
                    await socket.send_json(event)
                await asyncio.wait({gone}, timeout=_PAUSE)
        except RuntimeError:
            pass  # the page went away between two messages
        finally:
            gone.cancel()

    app.mount("/", Page(directory=PAGE, html=True))
    return app
