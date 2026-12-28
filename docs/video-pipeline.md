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

视频会话启用时，设备 MCP 的 `self.camera.take_photo` 不会放进模型可见的工具列表，
避免视频流已经提供画面后再次触发拍照；其他设备 MCP 工具不受影响。视频会话未启用时，
拍照工具仍按原行为提供。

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
| `core/utils/video/proactive.py` | 主动回应 JSON 校验、冷却钳制与在场判断门控 |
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
  proactive:
    enable: false                   # 显式开启主动回应
    check_interval_seconds: 2       # 检查最近的人物检测结果
    min_cooldown_seconds: 2
    max_cooldown_seconds: 600
    error_retry_seconds: 60         # 模型判断失败时的退避间隔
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

### 3.1 可选主动回应

主动回应默认关闭。启用时需同时设置 `video.enable: true`、
`video.analyze: true` 和 `video.proactive.enable: true`。服务端在 WebSocket hello 中协商
`features.video.proactive_presence`；固件收到启用标志后，待机时保持 WebSocket 并以 1 fps
发送低频摄像头帧，正常语音会话时恢复配置的帧率。服务端把主动感知视频帧计为连接活动，
避免空闲超时关闭连接。服务端复用实时人物检测结果，每 2 秒检查最近一次检测；有人且模型冷却到期、
设备空闲时，才会把完整对话历史和最新已上报的 IoT 设备状态交给主 LLM 判断。

模型必须返回 `should_speak`、`response` 和 `cooldown_seconds`。回答与不回答都会应用模型给出的
冷却时间，服务端将其限制在 2–600 秒；模型判断失败时记录错误，并按 `error_retry_seconds`
退避重试。用户正在说话、设备正在播报或有用户聊天任务时会暂缓判断；检测能力不可用时不触发，
并在日志中说明原因。

```yaml
video:
  enable: true
  analyze: true
  proactive:
    enable: true
    check_interval_seconds: 2
    min_cooldown_seconds: 2
    max_cooldown_seconds: 600
    error_retry_seconds: 60
```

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
  tests/test_video_proactive_connection.py tests/core/utils/test_video_proactive.py \
  tests/core/utils/test_video_realtime.py tests/e2e/test_three_rounds.py -v
```

| 测试文件 | 覆盖 |
| --- | --- |
| `tests/test_video_pipeline.py` | 每帧 bbox、`detected` 标记、person_id 不跳变、face_id 缺失口径、单帧耗时预算 |
| `tests/core/utils/test_video_recorder.py` | 音画对齐、用户说话段无音轨、小智输出段 ffprobe 只有视频流 |
| `tests/core/utils/test_asr_result.py` | 三种返回形态、time_source、单调不重叠、YAML 渲染 |
| `tests/core/utils/test_video_store.py` | 会话结束删除、retention_rounds、孤儿兜底 |
| `tests/test_video_wiring.py` | 二进制帧分流、VAD/TTS 打点、hello 能力协商、关闭时零副作用 |
| `tests/core/utils/test_video_proactive.py` | 在场门控、冷却钳制、失败退避、设备状态快照 |
| `tests/test_video_proactive_connection.py` | 完整对话上下文、不污染历史、现有 TTS 路径播报 |
| `tests/core/utils/test_video_realtime.py` | 实时帧调度与人物在场状态时效性 |
| `tests/e2e/test_three_rounds.py` | 三轮验收：小智输出段索引 < 用户说话段索引、video_url 块、ASR 结构、会话结束清理、实时性预算 |
| `tests/test_video_image_fallback.py` | 短视频兜底：抽帧间隔/去重、image_url 块、图片生命周期、长视频回归 |
| `tests/core/utils/test_prompt_video_annotation.py` | `<video_annotation>` 四级门控（关闭逐字节不变）、提示词 token ↔ 代码输出的契约校验 |

## 8. 普通视觉模型：分镜图路径（`video.multimodal`）

### 8.1 解决的问题

上面那条链路把视频**原样**以 `video_url`（base64 内联）发给供应商。这条路只有「支持视频的网关」
（如 minimax-m3）能吃；普通视觉模型（GPT-4o / Qwen-VL / GLM-4V / 本地 vLLM）只认 `image_url`
内容块，收到 `video_url` 会报错或直接忽略。而「逐帧抽图」在 10fps、几十秒的片段上会把 token 打爆。

分镜路径借用 `dsh-video-storyboard` 的思路，把一段视频压成 **1–2 张宫格图 + 一份时间码清单**：

```
切点扫描（64×36 缩略帧，运动补偿打分）
  └─> 一帧 = 一个镜头（真切点切段 + 积分假切点补采样）
        └─> 格子边长 = 该处的切点密度（1/1 … 1/8）
              └─> 按行 DP 打包进尽量少的方形画布
                    └─> 拼图（5×7 点阵烧格子编号）+ 清单（cell N = 00:12.00-00:12.27）
```

一条 30 秒 / 10fps（300 帧）的片段：**1 张图 ≈ 233 token**，而不是 300 张图或一整段 base64 视频。

### 8.2 四种投喂形态

| `mode` | 发出什么 | 适用 |
| --- | --- | --- |
| `video_url` | `video_url` 内容块 + base64（**旧行为**） | 网关声明支持视频 |
| `storyboard` | `image_url` 宫格图 + 清单文本块 | 普通视觉模型 |
| `auto`（默认） | 供应商 `supports_video=True` 走 `video_url`，否则走 `storyboard` | 不想手动判断时 |
| `off` | 只发 ASR 文本，不发任何画面 | 省 token / 隐私 |

`auto` 的判定依据是 LLM 适配器上的类属性 `supports_video`（`core/providers/llm/base.py`，默认 `False`；
`video_url` 与 `MockVideoLLM` 覆盖成 `True`）。解析在 `ConnectionHandler._apply_multimodal_mode()`，
结果写回 `Dialogue.multimodal_mode` 与 `VideoSession.storyboard_mode`，**渲染与组装两侧读同一个值**。

### 8.3 配置

```yaml
video:
  multimodal:
    mode: auto            # video_url | storyboard | auto | off
    strategy: compact     # full/standard/compact/native/skim/brief
    max_images: 2         # 张数上限（0 = 不限）；超了先压档位、再合并最短段
    budget: 360000        # 单图像素预算（≈798×443，约 233 token）
    max_canvas_side: 800
    cut_floor: 80         # 切点下限：80 纪录片/长镜头/摄像头实拍，60 短视频/快剪
    max_cells: 0          # 清单最多列多少格（0 = 全列）
    png_compression: 3
    max_span_ms: 60000
```

### 8.4 模块清单（`core/utils/video/storyboard/`）

| 文件 | 职责 |
| --- | --- |
| `scan.py` | 逐帧画面差异 → 切点 + 逐帧分数（运动补偿 `mc` 口径，吃已解码的帧） |
| `tiers.py` | 切点密度 → 档位 1..8；画布尺寸；图片 token；积分采样点；段序列 |
| `pack.py` | 档位序列 → 归一化矩形（`UNIT=840` 的按行精确最优 DP） |
| `sheet.py` | 矩形 + 帧 → RGB 画布（点阵编号）+ cover 缩放 + PNG 编码 |
| `manifest.py` | 结果 → 带时间码的文本清单 |
| `compose.py` | 编排：解码 → 扫描 → 档位 → 排布 → 贴图 → 落盘 → 清单 |

移植自 `dsh-video-storyboard`（Apache-2.0），**逐值对齐**原版：`pack.solve()` 与 `tiers.*` 的
金样例由 `tests/core/utils/test_storyboard_pack.py` 锁定。

与原版的差异只有两处（都在 `scan.py` / `sheet.py` 的取流方式上）：

- 原版 spawn ffmpeg 流式解码；这里直接吃 `cv2` 已解码的帧（调用方只解码一次，出图与扫描共用）；
- 原版的 `extractFrameRaw` 用 ffmpeg 做 cover 裁切；这里是 `cv2.resize(INTER_AREA)` + 居中裁切。

**打分口径必须与原版一致**（扫描尺寸 64×36、`score_mode=mc`、`tau=15`、`radius=2`、
`BAR_MEAN=16`/`BAR_MAX=24`/`BAR_CAP=0.35`、`REF_V=160`/`GAIN_MAX=3`），否则切点数会对不上。

### 8.5 与既有链路的关系

- **标注视频照常产出**：分镜是**并列的第二条输出**，YOLO / 人脸 / 说话人那条链路完全不变
  （`analyze=true` 时照样生成标注视频与逐帧 JSON）；
- **短视频兜底优先**：段时长 < `image_fallback_max_ms`（默认 500ms）时走既有的「抽帧发图片」，
  不分镜（那条路已有网关实测依据）；
- **生命周期复用**：分镜图同样登记进 `VideoStore`，会话 `close()` 时一并删除（对应⑥）；
- **消息顺序不变**：⑤ 小智输出段仍在 ④ 用户说话段之前写入 `dialogue`，
  分镜图挂在各自消息的 `attachments` 里，索引关系天然保持。

### 8.6 提示词

`agent-base-prompt.txt` 的 `<video_annotation>` 段里新增一级门控 `{%- if video_storyboard %}`，
说明「画面是宫格图、格子大小代表镜头长短、清单给出每格的准确时间」。

| `video.enable` | `mode` | 渲染内容 |
| --- | --- | --- |
| false | * | 整段不出现（与加此功能前**逐字节相同**） |
| true | `video_url` / `off` | 不含分镜说明 |
| true | `storyboard` / `auto` | 追加分镜说明 |

### 8.7 测试

```bash
cd xiaozhi-esp32-server/main/xiaozhi-server
python -m pytest tests/core/utils/test_storyboard_pack.py \
  tests/core/utils/test_storyboard_scan.py \
  tests/core/utils/test_storyboard_compose.py \
  tests/core/utils/test_storyboard_multimodal.py \
  tests/core/utils/test_storyboard_session.py -q
```

| 测试文件 | 覆盖 |
| --- | --- |
| `test_storyboard_pack.py` | 与 JS 原版的**金样例对拍**（bins/fill/area）、档位策略、段合并、积分阈值绝对性 |
| `test_storyboard_scan.py` | 合成素材：硬切全检出、匀速运镜 0 刀、静态 0 刀、黑边检测、HSV 逐元素 |
| `test_storyboard_compose.py` | 300 帧 → 1–2 张 PNG、格子数=清单行数、时间码单调、`max_images`、异常降级 |
| `test_storyboard_multimodal.py` | 四种 mode 的内容块形态；`video_url` 模式**逐字节不变**；`auto` 两分支 |
| `test_storyboard_session.py` | 会话接线：产物登记、会话结束删除、`video_url` 模式零副作用 |

### 8.8 未在本机验证

1. **真实摄像头素材的切点质量**：测试用的是程序生成的合成素材（硬切/运镜/静态），
   真实室内场景（光线变化、遮挡、噪声）下的切点数需要真机素材复核；
2. **不同视觉模型对宫格图的识别率**：清单格式沿用原版（`cell N = 00:12.00-00:12.27`），
   原版已在 DeepSeek 视觉模型上实测，但**本机未接入其他厂商模型验证**；
3. **与原版 JS 的切点数对拍**：`pack`/`tiers` 已逐值对齐，`scan` 的解码路径不同
   （ffmpeg vs OpenCV），切点数可能有小幅差异，需在真实视频上人工核验一次。
## 9. 未在本机验证、需真机/真实供应商复核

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