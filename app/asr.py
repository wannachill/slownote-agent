"""浏览器 WAV 转写在本地完成，原始音频不会落盘或进入 LangGraph。"""

import io
import json
import re
import wave
from pathlib import Path
from typing import Any


class TranscriptionError(ValueError):
    """没有可用转写，保留文字入口。"""


def transcribe_wav(raw: bytes, model: Any) -> str:
    from vosk import KaldiRecognizer

    if not raw or len(raw) > 2_000_000:
        raise TranscriptionError("请录一段不超过 30 秒的语音。")
    try:
        with wave.open(io.BytesIO(raw)) as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getcomptype()) != (1, 2, 16000, "NONE"):
                raise TranscriptionError("需要 16 kHz 单声道 WAV。")
            if not 1 <= audio.getnframes() <= 30 * 16000:
                raise TranscriptionError("请录一段不超过 30 秒的语音。")
            recognizer = KaldiRecognizer(model, 16000)
            parts = []
            while chunk := audio.readframes(4000):
                if recognizer.AcceptWaveform(chunk):
                    parts.append(json.loads(recognizer.Result()).get("text", ""))
            parts.append(json.loads(recognizer.FinalResult()).get("text", ""))
    except (EOFError, wave.Error, RuntimeError):
        raise TranscriptionError("无法读取这段录音，请重新录制或直接打字。") from None
    text = re.sub(r"\s+", "", " ".join(parts))
    if not text:
        raise TranscriptionError("没有识别到文字，请重新录制或直接打字。")
    return text


def load_model(path: Path):
    from vosk import Model, SetLogLevel

    if not (path / "am" / "final.mdl").is_file():
        raise TranscriptionError("尚未安装本地中文语音模型。请按 README 安装，或先使用文字输入。")
    SetLogLevel(-1)
    try:
        return Model(model_path=str(path))
    except Exception:
        raise TranscriptionError("本地语音模型无法加载，请检查解压目录。") from None
