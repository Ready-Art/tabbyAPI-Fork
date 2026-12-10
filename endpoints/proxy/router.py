"""Proxy API router assembly. Included by endpoints/server.py when either
proxy is enabled in config (proxy.tts.enable / proxy.comfyui.enable)."""

from fastapi import APIRouter

from common.tabby_config import config

api_name = "Proxy"
router = APIRouter()
urls = {
    "TTS speech": "http://{host}:{port}/v1/audio/speech",
    "TTS voices": "http://{host}:{port}/v1/audio/voices",
    "ComfyUI": "http://{host}:{port}/v1/comfyui/prompt",
}


def setup():
    if config.proxy.tts.enable:
        from endpoints.proxy.tts import router as tts_router

        router.include_router(tts_router)
    if config.proxy.comfyui.enable:
        from endpoints.proxy.comfyui import router as comfyui_router

        router.include_router(comfyui_router)
    return router