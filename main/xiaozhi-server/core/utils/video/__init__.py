"""视频能力相关工具包。

本包按职责分层组织：

- capabilities: 运行环境能力探测（ffmpeg / ultralytics / insightface / onnxruntime / cv2）
- frames: 视频帧数据结构与缓冲区
- recorder: 按 VAD / TTS 区间切片并用 ffmpeg 封装 mp4（时间轴原点对齐）
- detector: 人物检测 + ByteTrack 跟踪（视频内稳定的人物 id）
- face: 人脸识别 + SQLite 底库（跨视频唯一的 face_id）
- speaker: 说话人判定（音画启发式）
- annotator: 逐帧画框叠加（人物 id / 人脸 id / 是否说话）
- scheduler: 识别频率策略（只配上下限，实际频率由处理速度决定）
- realtime: 实时识别线程（永远只处理最新一帧，跳过的帧仍保留并跟踪外推）
- pipeline: 视觉分析管线编排，产出标注视频 + frames 结构化 JSON（含实时结果的导出路径）
- store: 视频生命周期与孤儿文件清理（不再被引用后删除）
- session: 单连接视频会话编排（把上面各层接到 ConnectionHandler）
"""
