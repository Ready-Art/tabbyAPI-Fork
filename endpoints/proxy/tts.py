"""TTS proxy: OpenAI-compatible /v1/audio/speech forwarded to an internal
faster-qwen3-tts server (examples/openai_server.py contract).

The client talks to tabbyAPI with its API key; the upstream URL is internal
and never exposed. Defaults: model tts-1, voice sohee (config proxy.tts).
WAV/PCM upstream responses stream chunk by chunk; MP3 arrives complete.
"""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict

from common.auth import check_api_key, check_tts_permission, current_user_id
from common.key_limits import check_key_rate_limit
from common.logger import xlogger
from common.tabby_config import config
from endpoints.proxy.client import open_upstream, stream_response

router = APIRouter()

# Qwen3-TTS CustomVoice preset speakers (upstream lookup is case-insensitive).
# Descriptions/native languages from the Qwen3-TTS-12Hz-CustomVoice model card.
QWEN3_TTS_SPEAKERS = {
    "sohee": ("Warm Korean female voice with rich emotion.", "Korean"),
    "serena": ("Warm, gentle young female voice.", "Chinese"),
    "vivian": ("Bright, slightly edgy young female voice.", "Chinese"),
    "uncle_fu": ("Seasoned male voice with a low, mellow timbre.", "Chinese"),
    "dylan": (
        "Youthful Beijing male voice with a clear, natural timbre.",
        "Chinese (Beijing Dialect)",
    ),
    "eric": (
        "Lively Chengdu male voice with a slightly husky brightness.",
        "Chinese (Sichuan Dialect)",
    ),
    "ryan": ("Dynamic male voice with strong rhythmic drive.", "English"),
    "aiden": ("Sunny American male voice with a clear midrange.", "English"),
    "ono_anna": (
        "Playful Japanese female voice with a light, nimble timbre.",
        "Japanese",
    ),
}


class SpeechRequest(BaseModel):
    """OpenAI audio.speech request. Unknown extra fields are forwarded as-is
    (the upstream ignores what it does not support)."""

    model_config = ConfigDict(extra="allow")

    input: str
    model: Optional[str] = None
    voice: Optional[str] = None
    response_format: Optional[str] = None
    speed: Optional[float] = None


@router.post(
    "/v1/audio/speech",
    dependencies=[
        Depends(check_api_key),
        Depends(check_tts_permission),
        Depends(check_key_rate_limit),
    ],
)
async def speech(request: Request, data: SpeechRequest):
    """Synthesize speech. Streams audio/wav or audio/pcm chunks as the upstream
    generates them; audio/mpeg (mp3) is returned complete. When 'voice' is
    omitted the configured default voice is used; when 'model' is omitted the
    configured default model (tts-1) is sent."""
    cfg = config.proxy.tts

    if not data.input.strip():
        raise HTTPException(400, "'input' text is empty.")
    if cfg.max_input_chars and len(data.input) > cfg.max_input_chars:
        raise HTTPException(
            400,
            f"Input exceeds the {cfg.max_input_chars}-character limit for speech requests.",
        )

    body = data.model_dump(exclude_none=True)
    body["model"] = data.model or cfg.default_model
    body["voice"] = (data.voice or "").strip() or cfg.default_voice
    body["response_format"] = (data.response_format or "wav").lower()

    # Upstream auth: the configured upstream key only — never the client's key.
    headers = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else None

    resp = await open_upstream(
        "POST",
        cfg.base_url.rstrip("/") + "/v1/audio/speech",
        service="text-to-speech",
        timeout=cfg.timeout,
        json=body,
        headers=headers,
    )

    if config.logging.log_request_summary:
        request_id = (getattr(request.state, "id", "") or "")[:8]
        user = current_user_id.get()
        xlogger.info(
            f"Proxy TTS {request_id}: user={user or '-'} voice={body['voice']} "
            f"chars={len(data.input)} fmt={body['response_format']}"
        )

    return await stream_response(resp, default_content_type="audio/wav")


@router.get(
    "/v1/audio/voices",
    dependencies=[Depends(check_api_key), Depends(check_tts_permission)],
)
async def voices():
    """List the voices advertised for this server (config proxy.tts.voices,
    default: the nine Qwen3-TTS CustomVoice speakers) plus the default voice.
    Informational for clients — any voice the upstream knows may be requested."""
    cfg = config.proxy.tts
    out = []
    for voice_id in cfg.voices or []:
        description, language = QWEN3_TTS_SPEAKERS.get(voice_id.lower(), ("", ""))
        out.append({"id": voice_id, "description": description, "language": language})
    return {
        "default_voice": cfg.default_voice,
        "default_model": cfg.default_model,
        "voices": out,
    }