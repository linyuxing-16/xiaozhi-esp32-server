# 视频管线（服务端）

> 本文覆盖整条服务端视频链路：录制对齐 → 视觉分析 → ASR 归一化 → 多模态消息 → 生命周期清理。

## 1. 总体链路

```
ESP32 (lckfb/szpi-esp32s3, JPEG 直出)
  └─ WebSocket 二进制帧 type=2 ──> ConnectionHandler._route_message
                                     └─ VideoSession.push_frame_bytes()  (有界缓冲，满丢最旧)
麦克风 opus ──> 解码 PCM ──> VideoSession.push_pcm()
VAD 上升沿 ──> on_user_speech_start()   下降沿 ──> on_user_speech_stop()      (用户说话段起止)
TTS 首帧   ──> on_tts_start()           TTS 结束 ──> on_tts_stop()            (小智输出段起止)
                    │
                    ▼  chat() 的线程池线程里
            VideoSession.build_round(asr_result)
                    ├─ VideoRecorder.render()  -> 用户说话段 mp4（无音轨）/ 小智输出段静音 mp4
                    ├─ VideoPipeline.analyze() -> 标注视频 + frames[] 结构化 JSON（视觉分析）
                    └─ VideoStore.register()   -> 生命周期登记（不再被引用后删除）
                    ▼
            Dialogue.put(小智输出段消息) -> Dialogue.put(用户说话段消息)   （前者索引 < 后者索引）
                    ▼
            LLM content 数组：[text, video_url(base64), text(结构化摘要)]（多模态消息）
              └─ 短视频兜底（< video.image_fallback_max_ms，默认 500ms）：
                 不发 mp4，改发每 0.1s 抽一帧的 image_url 图片块
                    ▼
            会话 close() -> VideoStore.close_session() 删除全部视频（生命周期清理）
```

## 2. 模块清单

| 文件 | 职责 |
| --- | --- |
| `core/utils/video/capabilities.py` | 探测 ffmpeg / cv2 / onnxruntime / ultralytics / insightface，缺依赖整体降级并明示日志 |
| `core/utils/video/frames.py` | `VideoFrame`、二进制帧解析/构造、有界 `FrameBuffer` |
| `core/utils/video/recorder.py` | 按区间切片 + ffmpeg 封装 mp4，用户说话段与小智输出段都不封装音轨 |
| `core/utils/video/detector.py` | YOLO（ultralytics 或 ONNX）+ ByteTrack 跟踪（卡尔曼外推 + IoU 匹配） |
| `core/utils/video/face.py` | InsightFace(ArcFace) + SQLite 底库，跨视频唯一 `face_id` |
| `core/utils/video/speaker.py` | `SpeakerDetector` 抽象 + `HeuristicSpeakerDetector`（音画加权打分） |
| `core/utils/video/annotator.py` | 逐帧画框 + person_id + face_id + 是否说话 |
| `core/utils/video/scheduler.py` | 三级差异化实时调度 + 自适应降频 |
| `core/utils/video/pipeline.py` | 产出标注视频 + `frames[]` 结构化 JSON |
| `core/utils/video/multimodal.py` | `video_url` / `image_url` 内容块 + base64 分块拼接 |
| `core/utils/video/store.py` | 视频生命周期与孤儿文件清理 |
| `core/utils/video/session.py` | 单连接编排（把以上接到 ConnectionHandler） |
| `core/utils/asr_result.py` | ASR 归一化：编号/内容/声纹id/时间[xx,xx]/time_source |
| `core/providers/llm/video_url/` | OpenAI 兼容网关视频适配器（`supports_video`） |
| `core/providers/llm/MockVideoLLM/` | 测试提供商，记录 messages 原文 |
| `core/providers/asr/mock_asr.py` | 返回带时间戳 + 声纹 id 的预定句子 |

## 3. 配置（`config.yaml` 的 `video` 节）

```yaml
video:
  enable: false            # 总开关（关闭时现有音频链路行为零变化）
  output_dir: "data/video"
  fps: 10
  width: 320
  height: 240
  max_segment_ms: 60000
  max_buffer_frames: 600   # 满了丢最旧，永不积压
  analyze: true
  annotate: true
  jpeg_quality: 80
  retention_rounds: 0      # 0 = 整个会话保留；N = 只保留最近 N 轮
  orphan_ttl_seconds: 3600
  scheduler:
    min_gap_frames: 2          # 频率上限：相邻两次检测至少隔 2 帧
    max_skip_frames: 12        # 频率下限：间隔超过 12 帧只告警，不改数据
    face_every_n_detects: 5    # 每 5 次检测跑一次人脸
    detector_input_size: 320
  detector:
    model_path: "yolov8n.pt"
    conf: 0.35
    imgsz: 320
  face:
    model_name: "buffalo_l"
    det_size: 320
    db_path: "data/video/faces.db"
    similarity: 0.45
  speaker:
    speaker_detector: "heuristic"   # heuristic | asd
    w_area: 0.35
    w_yaw: 0.25
    w_mouth: 0.30
    w_voiceprint: 0.10
    threshold: 0.5
  provider:
    base_url: ""
    model_name: ""
    api_key: ""
```

**不设体积上限**：发送前不判体积、不截断、不降码率。
体积靠 `fps` / `width` / `height` / `max_segment_ms` 事前约束；若网关自身拒绝超大请求，
按普通 HTTP 错误记录日志。

## 4. 结构化输出（逐帧给出人物 id / 人脸 id / 是否说话 / 位置坐标）

```json
{
  "video": "data/video/user_xxx_round1_1712.mp4",
  "frames": [
    {
      "timestamp_ms": 1712345678,
      "persons": [
        {
          "person_id": 1,
          "bbox": [100, 60, 180, 220],
          "speaking": true,
          "detected": true,
          "face_id": "face_ab12cd34ef56",
          "face_bbox": [120, 70, 160, 120]
        }
      ]
    }
  ],
  "stats": {
    "mode": "realtime",
    "frames": 30,
    "detected_frames": 15,
    "tracked_only_ratio": 0.5,
    "scheduler": {
      "min_gap_frames": 2,
      "max_skip_frames": 12,
      "detects": 15,
      "skipped_frames": 15,
      "max_gap_frames": 3,
      "gap_warnings": 0,
      "face_detects": 3
    },
    "detector_backend": "fake",
    "face_enabled": true
  }
}
```

口径说明：

- **每帧都有 bbox**：YOLO 只每 N 帧跑一次，其余帧用 ByteTrack 外推补框（`detected: false`）。
- **`face_id` 缺失即"没露出可识别人脸"**：不做人脸识别、不写空串、不写 `unknown`、不做模糊兜底。
- **`speaking` 为启发式结果**：权重/阈值全部在 `video.speaker`，可调参不改代码。

### 4.1 提示词里的标注说明（`<video_annotation>`）

画面上的框、标签和摘要行对模型来说是“外星文”，因此系统提示词里固定带一段
`<video_annotation>` 说明。它写在模板里、每个连接只渲染一次，**不随轮次变化**，
所以不影响前缀缓存（prompt prefix cache）。

位置：`agent-base-prompt.txt` 的 `</speaker_recognition>` 与 `<context>` 之间
（本机个人模板 `data/prompt-local.txt` 同步一份，该文件被 git 忽略、不入库）。

| `video.enable` | `video.analyze` | `video.annotate` | 渲染内容 |
| --- | --- | --- | --- |
| false | * | * | 整段不出现，system 提示词与加此功能前**逐字节相同** |
| true | false | * | 只说明“两段无声录像 + 别把标注念给用户”（此时不产摘要、不画框） |
| true | true | false | 再加摘要行语义（`人物1` / `说话帧 x/y` / `未露出可识别人脸`） |
| true | true | true | 再加框与标签图例（红/绿框、细线、浅蓝人脸框、`id=` / `face=` / `speaking` / `silent`） |

两个必须写进提示词的口径差异：

- **摘要行给的是完整 `face_id`（`face_ab12cd34ef56`），画面标签只留后 6 位（`34ef56`）**，
  提示词里明确说明二者指同一张脸，否则模型无法把人脸编号对上。
- **`id=` 是每段视频内的跟踪编号，每段从 1 重新开始**，同一个编号在两段视频里未必是同一人；
  跨段识别同一个人只能靠 `face=` 后缀。

测试：`tests/core/utils/test_prompt_video_annotation.py` 同时覆盖“关闭时逐字节不变”的四级门控
与“提示词 token ↔ 代码实际输出”的契约校验（`analysis_to_text` / `annotator.build_label` /
`round.TTS_MESSAGE_TEXT` / 颜色常量），改标签文案忘了改提示词会直接测试失败。

## 5. ASR 归一化（句子编号 / 内容 / 声纹 id / 时间 [xx,xx]）

```yaml
sentences:
  - index: 1
    text: "你好，今天天气怎么样"
    voiceprint_id: "spk_a1b2"
    time: [1200, 4300]
    time_source: asr
  - index: 2
    text: "我想出去走走"
    voiceprint_id: "spk_a1b2"
    time: [5100, 7800]
    time_source: vad
```

- `time_source: asr` = 供应商自带句级时间戳（适配器声明 `supports_sentence_timestamp`）；
- `time_source: vad` = 回退 VAD 近似；
- 无法识别声纹写 `null`（不是空串、不是 `unknown`）；
- 两种来源都必须满足"区间单调、不重叠、落在音频时长内"（`_enforce_monotonic` 兜底）。

## 6. 实时性

实时性为硬要求：允许降低识别频率、允许使用轻量模型，但必须保证实时。

**核心规则：永远只处理最新那一帧。**

说话期间由后台线程（`core/utils/video/realtime.py`）持续消费帧缓冲：
处理完一帧后，期间新到的帧**不再逐帧检测**，下一次直接取最新的那一帧。
所以处理越慢 → 一次消费时跳过的帧越多 → 识别频率自然下降。
**没有任何"按毫秒预算反推间隔"的逻辑**（v1 的 `target_budget_ms` 已删除）。

| 处理项 | 频率 | 说明 |
| --- | --- | --- |
| YOLO 检测 | 每到达一批帧只检测最新 1 帧，且间隔 ≥ `min_gap_frames` | 最贵，靠"只取最新帧"自然降频 |
| ByteTrack 跟踪 | 每个被跳过的帧都推进一次 | 只算 IoU + 外推，<1ms；保证每帧都有 bbox |
| 人脸检测+识别 | 每 `face_every_n_detects` 次检测 | 人脸不变，无需高频 |
| 说话判定 + 画框 | 每帧；说话判定延到轮末用 ASR 区间统一打分 | 实时阶段拿不到 ASR 句级区间 |

两个界限的语义：

- `min_gap_frames`（最快档）：相邻两次检测之间**至少**隔几帧。帧数越大 = 识别越慢。
- `max_skip_frames`（最慢档）：相邻两次检测间隔**超过**它就告警，说明本机处理速度
  已低于设备推流帧率。**只告警，视频与逐帧 JSON 的内容一个字都不改**。

轨迹保留：只有"真正跑了检测却没匹配上"的帧才算一次未命中，被跳过的帧不算，
否则轨迹会在长间隔中间过期、导致跳过的帧拿不到 bbox。
帧缓冲有界（`max_buffer_frames`），满了丢最旧，**音频链路永不被阻塞**。

## 7. 测试

```bash
cd xiaozhi-esp32-server/main/xiaozhi-server
python -m pytest tests/test_video_pipeline.py tests/core/utils/test_video_recorder.py \
  tests/core/utils/test_asr_result.py tests/core/utils/test_video_store.py \
  tests/test_video_wiring.py tests/core/utils/test_prompt_video_annotation.py \
  tests/e2e/test_three_rounds.py -v
```

| 测试文件 | 覆盖 |
| --- | --- |
| `tests/test_video_pipeline.py` | 每帧 bbox、`detected` 标记、person_id 不跳变、face_id 缺失口径、单帧耗时预算 |
| `tests/core/utils/test_video_recorder.py` | 音画对齐、用户说话段无音轨、小智输出段 ffprobe 只有视频流 |
| `tests/core/utils/test_asr_result.py` | 三种返回形态、time_source、单调不重叠、YAML 渲染 |
| `tests/core/utils/test_video_store.py` | 会话结束删除、retention_rounds、孤儿兜底 |
| `tests/test_video_wiring.py` | 二进制帧分流、VAD/TTS 打点、hello 能力协商、关闭时零副作用 |
| `tests/e2e/test_three_rounds.py` | 三轮验收：小智输出段索引 < 用户说话段索引、video_url 块、ASR 结构、会话结束清理、实时性预算 |
| `tests/test_video_image_fallback.py` | 短视频兜底：抽帧间隔/去重、image_url 块、图片生命周期、长视频回归 |
| `tests/core/utils/test_prompt_video_annotation.py` | `<video_annotation>` 四级门控（关闭逐字节不变）、提示词 token ↔ 代码输出的契约校验 |

## 8. 未在本机验证、需真机/真实供应商复核

1. ESP32 真机连续推流 5 分钟不崩、音频链路无退化（固件侧，需真机执行）；
2. 真实 YOLO / InsightFace 权重下的检出率与耗时（本机未安装 `ultralytics` / `insightface`，
   测试用假检测器/假识别器验证链路与口径，**不代表真实模型精度**）；
3. ~~真实视频供应商网关对 `video_url` 内联 base64 的接受度~~ —— **已实测**（2026-11-02）：
   minimax-m3 网关接受 `video_url` 与 `image_url`，但对**过短的 mp4 会回 400**
   （`code 11133`，10fps 下 5 帧/0.5s 必失败、6 帧/0.6s 通过），且该坏片段会因进入
   对话历史而让**后续每一轮都失败**。因此新增短视频兜底：`span < video.image_fallback_max_ms`
   （默认 500ms）时不发 mp4，改为每 `image_fallback_interval_ms`（默认 100ms）抽一帧发
   `image_url` 图片块。见 `tests/test_video_image_fallback.py`；
4. ESP32-S3 Wi-Fi 上 640×360/320×240 JPEG@10fps 与 opus 上行共存的实际带宽。
