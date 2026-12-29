"""把一段录音认成字：小程序里按一下就能说话，不用打字。

  POST /api/speech    交一段录音，回 {text}。只认字，不存录音，也不替人发出去：认完放进输入框，人看过了再发

用阿里百炼的 qwen3-asr-flash，每秒录音 0.00022 元，说满一分钟约一分钱。密钥和百炼生图、生视频是同一把。
接口文档：https://help.aliyun.com/zh/model-studio/qwen-asr-api-reference
"""

from __future__ import annotations

import base64

import httpx
from fastapi import APIRouter, HTTPException, Request, UploadFile

MODEL = "qwen3-asr-flash"
MAX_BYTES = 7_000_000  # 对方按转成文字以后的大小算，上限 10MB；转完大约是原来的 4/3
WAIT_SECONDS = 40.0
KINDS = {"mp3": "audio/mpeg", "wav": "audio/wav", "m4a": "audio/mp4", "aac": "audio/aac"}

router = APIRouter(prefix="/api")


class SpeechError(Exception):
    """没认成，原因写给人看。"""


class Speech:
    def __init__(self, api_key: str, workspace_id: str, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._url = f"https://{workspace_id}.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/chat/completions"
        self._transport = transport

    async def words(self, audio: bytes, kind: str) -> str:
        data = f"data:{KINDS[kind]};base64,{base64.b64encode(audio).decode('ascii')}"
        body = {
            "model": MODEL, "stream": False,
            "messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": data}}]}],
            "asr_options": {"language": "zh", "enable_itn": True},  # 「十五秒」写成「15秒」
        }
        try:
            async with httpx.AsyncClient(transport=self._transport, timeout=WAIT_SECONDS) as client:
                response = await client.post(self._url, headers=self._headers, json=body)
        except httpx.HTTPError as error:
            raise SpeechError("没连上语音识别，再说一次试试。") from error
        try:
            payload = response.json()
            if response.status_code == 200:
                return (payload["choices"][0]["message"]["content"] or "").strip()
            code = str((payload.get("error") or {}).get("code") or payload.get("code") or "")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
            raise SpeechError("语音识别回的东西读不懂，再说一次试试。") from error
        if response.status_code == 401:
            raise SpeechError("百炼的密钥不对，检查 .env 里的 BAILIAN_API_KEY。")
        if code in ("Arrearage", "INSUFFICIENT_BALANCE", "insufficient_quota"):
            raise SpeechError("百炼账户的余额用完了，先打字吧。")
        raise SpeechError(f"语音识别没成（{response.status_code} {code}），再说一次试试。")


@router.post("/speech")
async def speech(request: Request, audio: UploadFile) -> dict:
    ears: Speech | None = request.app.state.speech
    if ears is None:
        raise HTTPException(status_code=503, detail="还没接语音识别，在 .env 里填 BAILIAN_API_KEY 和 BAILIAN_WORKSPACE_ID。")
    kind = (audio.filename or "").rsplit(".", 1)[-1].lower()
    if kind not in KINDS:
        raise HTTPException(status_code=400, detail=f"只收这几种录音：{'、'.join(KINDS)}")
    content = await audio.read(MAX_BYTES + 1)
    if not content:
        raise HTTPException(status_code=400, detail="没录到声音，再说一次。")
    if len(content) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="录音太长了，分几次说。")
    try:
        text = await ears.words(content, kind)
    except SpeechError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    if not text:
        raise HTTPException(status_code=422, detail="没听清，靠近一点再说一次。")
    return {"text": text}
