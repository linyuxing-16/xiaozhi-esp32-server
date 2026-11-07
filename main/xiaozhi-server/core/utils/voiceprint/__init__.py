"""声纹识别（内置 sherpa-onnx 实现）。

对外导出：
    SpeakerEmbeddingEngine      CAM++ 特征提取引擎（进程级单例）
    SpeakerDatabase             SQLite 声纹底库
    LocalVoiceprintProvider     内置 Provider
    create_voiceprint_provider  按 config 分发 local / remote
"""
from core.utils.voiceprint.embedding import (
    SpeakerEmbeddingEngine,
    get_embedding_engine,
    reset_embedding_engine,
)
from core.utils.voiceprint.store import (
    SpeakerDatabase,
    get_speaker_database,
    reset_speaker_database,
)
from core.utils.voiceprint.provider import (
    LocalVoiceprintProvider,
    VoiceprintProviderBase,
    create_voiceprint_provider,
)

__all__ = [
    "SpeakerEmbeddingEngine",
    "SpeakerDatabase",
    "LocalVoiceprintProvider",
    "VoiceprintProviderBase",
    "create_voiceprint_provider",
    "get_embedding_engine",
    "get_speaker_database",
    "reset_embedding_engine",
    "reset_speaker_database",
]
