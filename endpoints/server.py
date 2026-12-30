import asyncio
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from typing import Optional

from common.logger import UVICORN_LOG_CONFIG
from common.errors import (
    ContextLengthHTTPException,
    context_length_exception_handler,
    FullReprocessHTTPException,
    full_reprocess_exception_handler,
    GrammarHTTPException,
    grammar_exception_handler,
    KeyLimitHTTPException,
    key_limit_exception_handler,
)
from common.networking import get_global_depends
from common.tabby_config import config
from endpoints.Kobold import router as KoboldRouter
from endpoints.OAI import router as OAIRouter
from endpoints.core.router import router as CoreRouter


def setup_app(host: Optional[str] = None, port: Optional[int] = None):
    """Includes the correct routers for startup"""

    app = FastAPI(
        title="TabbyAPI",
        summary="An OAI compatible exllamav2 API that's both lightweight and fast",
        description=(
            "This docs page is not meant to send requests! Please use a service "
            "like Postman or a frontend UI."
        ),
        dependencies=get_global_depends(),
    )
    app.add_exception_handler(ContextLengthHTTPException, context_length_exception_handler)
    app.add_exception_handler(FullReprocessHTTPException, full_reprocess_exception_handler)
    app.add_exception_handler(GrammarHTTPException, grammar_exception_handler)
    app.add_exception_handler(KeyLimitHTTPException, key_limit_exception_handler)

    # ALlow CORS requests
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    api_servers = config.network.api_servers
    api_servers = (
        api_servers
        if api_servers
        else [
            "oai",
        ]
    )

    # Map for API id to server router
    router_mapping = {"oai": OAIRouter, "kobold": KoboldRouter}

    # Include the OAI api by default
    for server in api_servers:
        selected_server = router_mapping.get(server.lower())

        if selected_server:
            app.include_router(selected_server.setup())

            logger.info(f"Starting {selected_server.api_name} API")
            for path, url in selected_server.urls.items():
                formatted_url = url.format(host=host, port=port)
                logger.info(f"{path}: {formatted_url}")

    # Include core API request paths
    app.include_router(CoreRouter)

    # Authenticated proxies for internal services (TTS / ComfyUI), opt-in via
    # the proxy: config section. Per-key gates + rate limits apply; the
    # upstream URLs are never exposed to clients.
    if config.proxy.tts.enable or config.proxy.comfyui.enable:
        from endpoints.proxy.router import setup as proxy_setup

        app.include_router(proxy_setup())
        enabled = [
            name
            for name, on in (
                ("tts", config.proxy.tts.enable),
                ("comfyui", config.proxy.comfyui.enable),
            )
            if on
        ]
        logger.info(f"Starting Proxy API ({', '.join(enabled)})")

    # Built-in landing page + stats + key registration (web.enable, default ON).
    # Pages/assets carry strict security headers; all URLs are relative so the
    # page works via domain name and direct IP alike.
    if config.web.enable:
        from endpoints.web.router import router as WebRouter, SecureStaticFiles, _STATIC_DIR

        app.include_router(WebRouter)
        app.mount(
            "/web/static",
            SecureStaticFiles(directory=str(_STATIC_DIR)),
            name="web-static",
        )

    return app


def export_openapi():
    """Function to return the OpenAPI JSON from the API server"""

    app = setup_app()
    return app.openapi()


async def start_api(host: str, port: int):
    """Isolated function to start the API server"""

    # TODO: Move OAI API to a separate folder
    logger.info(f"Developer documentation: http://{host}:{port}/redoc")

    # Setup app
    app = setup_app(host, port)

    # Built-in BeaverNet sharing (opt-in). Routes BeaverNet requests straight
    # into this app in-process; no loopback socket is involved.
    beavernet_task = None
    if config.beavernet.enable:
        from common.beavernet import start_beavernet

        beavernet_task = start_beavernet(app, host, port)

    # Get the current event loop
    loop = asyncio.get_running_loop()

    # NOTE: must not be named `config` -- that would make the module-level
    # tabby config local to this function and break the beavernet check above.
    uvicorn_config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_config=UVICORN_LOG_CONFIG,
        access_log=config.logging.log_http_access,
        loop=loop,
    )
    server = uvicorn.Server(uvicorn_config)

    # Aggregated per-user embedding usage summaries (one line per interval
    # instead of per-request spam). Reads the interval live from config.
    from common.embedding_stats import start_embedding_stats_flusher

    embedding_stats_task = start_embedding_stats_flusher()

    # Timestamped API-key usage tracking + unused-key expiry sweeper (runs even
    # when the landing page is disabled), per-key abuse-limit counters, and the
    # landing-page stats sampler.
    from common import key_usage, key_limits

    key_limits.load()
    key_usage_tasks = await key_usage.start_key_usage_tasks()
    webstats_task = None
    if config.web.enable and config.web.show_stats:
        from common import webstats

        webstats_task = await webstats.start_webstats_sampler()

    # DEV hot-reload watcher (developer.hot_reload): apply changed Python sources onto
    # the live model without a restart. Default off; production serving is unaffected.
    hot_reload_task = None
    if config.developer.hot_reload:
        from common.hot_reload import start_hot_reload

        hot_reload_task = await start_hot_reload()

    # uvicorn's capture_signals replaces SIGINT/SIGTERM with its own handlers, which
    # wait for open connections to close -- a streaming generation keeps one open
    # indefinitely, so Ctrl+C never shut the server down. Re-install tabby's handler
    # (unload + bounded hard exit) as soon as serve() has installed its own.
    import signal as _signal
    from common.signals import signal_handler
    loop.call_soon(lambda: (
        _signal.signal(_signal.SIGINT, signal_handler),
        _signal.signal(_signal.SIGTERM, signal_handler),
    ))

    try:
        await server.serve()
    finally:
        if beavernet_task is not None:
            from common.beavernet import stop_beavernet

            await stop_beavernet(beavernet_task)

        # Don't lose the last partial embedding-usage window at shutdown.
        from common.embedding_stats import flush_embedding_stats

        flush_embedding_stats()
        embedding_stats_task.cancel()
        await asyncio.gather(embedding_stats_task, return_exceptions=True)

        # Persist the last key-usage / abuse-limit windows; stop the tasks.
        key_usage.flush(force=True)
        key_limits.flush(force=True)

        # Close the service-proxy HTTP session (TTS / ComfyUI upstreams).
        from endpoints.proxy.client import close_session

        await close_session()
        for task in key_usage_tasks:
            task.cancel()
        if webstats_task is not None:
            webstats_task.cancel()
        if hot_reload_task is not None:
            hot_reload_task.cancel()
        await asyncio.gather(*key_usage_tasks, return_exceptions=True)
        if webstats_task is not None:
            await asyncio.gather(webstats_task, return_exceptions=True)
        if hot_reload_task is not None:
            await asyncio.gather(hot_reload_task, return_exceptions=True)
