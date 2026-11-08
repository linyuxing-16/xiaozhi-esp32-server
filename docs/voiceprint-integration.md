# 声纹识别启用指南

声纹识别（说话人识别）让设备能区分「当前是谁在说话」，并把身份交给大模型做个性化回应。

> **重点：从本版本起声纹识别已内置到 xiaozhi-server 进程内，不再需要单独部署 voiceprint-api 服务。**

---

## 0、两种模式怎么选

| 模式 | 需要额外部署 | 单次推理耗时 | 推荐场景 |
|---|---|---|---|
| `local`（**推荐**） | 无 | CPU 约 200~400ms | 所有新部署 |
| `remote` | 需要 voiceprint-api 容器 + MySQL | Docker/CPU 上可能 5s+ | 已部署过 voiceprint-api 的老用户 |

**老用户升级提示**：不填 `mode` 但填了 `url` 时，程序自动按 `remote` 处理，行为完全不变，无需迁移。想切到内置实现，把 `mode` 改成 `local` 即可。

---

## 1、如何启用声纹识别

### 第一步：确认模型文件

内置模式用的是 3D-Speaker 项目的 **CAM++** 说话人确认模型，导出成 ONNX 后约 **28.3MB**。

首次启动时如果模型不存在，程序会**自动下载**到：

```
xiaozhi-server/models/sherpa-onnx-3dspeaker-campplus-zh-cn-16k-common/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx
```

如果自动下载失败（网络问题），手动执行：

```bash
mkdir -p models/sherpa-onnx-3dspeaker-campplus-zh-cn-16k-common
curl -fL https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx \
     -o models/sherpa-onnx-3dspeaker-campplus-zh-cn-16k-common/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx
```

> 注意：上游 Release 的 tag 拼写就是 `speaker-recongition-models`（少了 i），不是笔误。

模型文件缺失时**只关闭声纹识别，不影响语音对话**——正常聊天照旧。

### 第二步：确认依赖已安装

`sherpa_onnx` 已经在 `requirements.txt` 里（本地 ASR 也在用），正常安装即可：

```bash
pip install -r requirements.txt
```

### 第三步：修改配置

**最简化部署**：编辑 `xiaozhi-server/data/.config.yaml`，加上（或修改）`voiceprint` 段：

```yaml
voiceprint:
  mode: local

  model_dir: models/sherpa-onnx-3dspeaker-campplus-zh-cn-16k-common
  model_file: 3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx
  db_path: data/voiceprint/speakers.db
  num_threads: 2
  max_audio_ms: 6000
  identify_timeout: 3.0
  auto_download: true

  # 说话人配置：speaker_id,名称,描述
  speakers:
    - "test1,张三,张三是一个程序员"
    - "test2,李四,李四是一个产品经理"

  # CAM++ 实测：同人 >0.7，异人 <0.45，不建议低于 0.45
  similarity_threshold: 0.45
```

**全模块部署（智控台）**：`speakers` 列表由智控台自动下发，你不要手写。只需要在智控台做两步：

1. **开启功能**：顶部 `参数字典` → `系统功能配置` → 勾选 `声纹识别` → 保存。之后智能体卡片上会出现 `声纹识别` 按钮。
2. **配置接口地址**：搜索参数 `server.voice_print`，把值改成：

```
http://<xiaozhi-server的局域网IP>:8003/voiceprint/health?key=<server.auth_key>
```

> `server.auth_key` 就是 xiaozhi-server 配置文件里 `server.auth_key` 的值。
> 端口用 **8003**（xiaozhi-server 的 http 端口），**不是** 8005（那是 voiceprint-api 的端口）。
> 智控台保存时会自动访问这个地址做健康检查，能看到 `healthy` 才算配置成功。

### 第四步：注册声纹

在智控台 `智能体管理` 页面，点开某个智能体的 `声纹识别` 按钮 → 底部 `新增` → 选一段该用户的历史对话音频 → 填姓名和描述 → 保存。

注册成功后，用该设备问它：「你知道我是谁吗？」能正确叫出名字即说明生效。

---

## 2、工作原理

```
【每轮对话识别】
麦克风 → VAD 切句 → PCM
                    ├─ ASR 识别文字          ┐
                    └─ 声纹提特征 + 底库比对  ┘ asyncio.gather 并行
                          ↓
                    {"speaker": "张三", "content": "今天天气怎么样"}
                          ↓
                    LLM（system 里注入 <speakers_info>）
```

- 特征提取用 **sherpa-onnx + CAM++**，输出 **192 维**向量，L2 归一化后存 SQLite。
- 比对用**余弦相似度**，只在「当前智能体已注册的说话人」范围内比对，不会串到别的智能体。
- 底库存放在 `data/voiceprint/speakers.db`（单文件 SQLite，无需 MySQL）。
- **声纹与 ASR 并行跑**，只要声纹比 ASR 快，整体延迟几乎为零。

---

## 2.1、多说话人：身份是**每一轮**都带的

改造前，每个说话人只在**首次出现**时带一次名字，之后降级为纯文本。结果是张三第 2 次说话起，
历史里就是一句没有归属的「那我什么时候回来」，模型只能猜是谁说的；而且 `<speakers_info>`
只活在当轮请求里，下一轮就没了。

现在改成：

| 位置 | 行为 |
|---|---|
| user 消息 | **每一轮**都带说话人：`{"speaker":"张三","content":"今天吃什么"}` |
| system 提示词尾部 | **每一轮**追加 `<speakers_info>`，默认只列当前说话人（`roster_mode: current`） |
| 一段音频里多人交替 | 正文逐句分行，每行一个说话人（需开 `per_sentence`） |
| 记忆总结 | `User(张三): ...`，跨会话也能知道「谁说过什么」 |

一段音频里两人交替的例子（`per_sentence: true` 且 ASR 有句级时间戳时）：

```
{"speaker":"张三","content":"我下周要出差。"}
{"speaker":"李四","content":"他出差我能放假吗？"}
```

连续同一个人的多句会自动合并成一行，不会一句一行地浪费 token。

**身份不再依赖 `conn.current_speaker`**：那是跨线程共享字段，抢话时会把张三的话标成李四。
现在走 `startToChat(..., speaker=...) → chat(..., speaker=...) → Message(speaker=...)` 的显式参数链。

### 新增的配置项

| 参数 | 默认值 | 说明 |
|---|---|---|
| `turn_format` | `json` | user 消息怎么标注：`json` / `text`（`张三：…`）/ `none`（关） |
| `include_unknown` | `true` | 没认出来时是否也标 `{"speaker":"未知说话人",…}` |
| `inject_system_identity` | `true` | 每轮是否在 system 尾部追加 `<speakers_info>` |
| `roster_mode` | `current` | `current`（只列当前人）/ `full`（全量）/ `none`（不列描述） |
| `roster_max_speakers` | `20` | `full` 模式下的名单上限 |
| `per_sentence` | `false` | 逐句声纹（多人抢话才需要，约 +0.25s/句） |
| `max_sentences` | `6` | 逐句模式下一轮最多识别几句（只挑最长的） |

**全部有默认值**，`data/.config.yaml` 一个字不改也能享受新行为。

> 逐句识别依赖 ASR 的**句级时间戳**。当前只有 `mock_asr` 声明了
> `supports_sentence_timestamp`；`Qwen3ASRFlash` 等适配器没有，系统会按字符比例
> 估算切分，边界只能是"尽力而为"，因此默认关闭。

---

## 3、可调参数说明

| 参数 | 默认值 | 说明 |
|---|---|---|
| `mode` | `local` | `local` 内置 / `remote` 外部服务 |
| `model_dir` | `models/sherpa-onnx-3dspeaker-campplus-zh-cn-16k-common` | 模型目录 |
| `model_file` | `3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx` | 模型文件名 |
| `db_path` | `data/voiceprint/speakers.db` | 底库路径 |
| `num_threads` | `2` | 推理线程数。CPU 核多可以调大 |
| `max_audio_ms` | `6000` | 送入模型的音频上限，超出截**末尾**片段。用于锁死单次耗时 |
| `identify_timeout` | `3.0` | 单次识别超时（秒），超时按「未识别」处理，不拖慢对话 |
| `auto_download` | `true` | 模型缺失时是否自动下载 |
| `similarity_threshold` | `0.45` | 相似度阈值，见下方说明 |
| `unknown_mode` | `off` | 未注册说话人自动编号：`off` 关闭 / `cluster` 开启，见第 3.1 节 |
| `unknown_threshold` | `0.55` | 自动聚类阈值，必须高于 `similarity_threshold`（服务端会强制抬到 +0.05） |
| `unknown_max_speakers` | `50` | 每个作用域最多保留多少自动编号，超出按最久未见淘汰；`0` 表示只识别不新建 |
| `unknown_id_prefix` | `unk_` | 自动编号前缀，最终形如 `unk_a1b2c3d4` |
| `agent_id` | 空 | 作用域键，智控台部署由 manager-api 下发；单模块留空即 `default` |

### 阈值怎么调（重要）

在真实录音上实测的 CAM++ 相似度分布：

| 关系 | 相似度 |
|---|---|
| 同一个人（不同录音） | **0.777** |
| 不同的人（差距大） | 0.051 |
| 不同的人（差距小） | 0.234 |
| 不同的人（**最危险的情况**） | **0.411** |

所以：

- **低于 0.45 会把不同的人误判成同一人**（0.411 那一组就会被串）。绝对不建议设 0.4 或更低。
- 高于 0.6 会开始拒识本人（同人 0.777，但换个麦克风/环境可能掉到 0.6 附近）。
- **推荐 0.45 ~ 0.50**。

智控台部署时，这个值也可以由参数 `server.voiceprint_similarity_threshold` 下发覆盖（数据库默认值是 0.4，**建议改成 0.45**）。

### 3.1 未注册说话人自动编号（`unknown_mode: cluster`）

**解决什么问题**：默认情况下，没匹配到已注册的人时一律返回「未知说话人」，于是
大模型只能看到「有个陌生人说了句话」，既分不清是张三的同事还是同一个人第二次开口，
也没法做「这个人上周也来过」这种跨轮次/跨会话的推理。

**开启后**：给每个未注册的声音分配一个稳定编号（`unk_a1b2c3d4`），
同一个人每次拿到同一个 id，不同的人拿到不同 id，**重启、重连都不变**。

```yaml
voiceprint:
  unknown_mode: cluster      # off（默认）/ cluster
  unknown_threshold: 0.55    # 必须高于 similarity_threshold
  unknown_max_speakers: 50   # 超出按最久未见淘汰
```

**工作方式**（严格分三层，优先级从高到低）：

1. **已注册的人优先**：先按 `similarity_threshold` 在已注册名单里比对，命中就返回**姓名**，
   根本不会进入自动编号流程；
2. **自动编号**：没命中时，按 `unknown_threshold` 在自动编号底库里找最像的，
   命中就复用（并刷新统计），否则新建一个 id；
3. **兜底**：`off` 模式或任何异常，仍返回「未知说话人」。

**几个必须知道的点**：

- **阈值 0.55 不是随便定的**。实测异人相似度最高能到 **0.59**，所以自动编号阈值
  必须明显高于"认已注册的人"的 0.45，否则两个人会被并到同一个编号里。
  代码里还会强制 `unknown_threshold >= similarity_threshold + 0.05`。
- **自动编号不会污染智控台**。它存在独立的 `speaker_clusters` 表，
  既不计入 `/voiceprint/health` 的 `total_voiceprints`，也永远不会进入
  `/voiceprint/identify` 的候选集 —— 智控台不会把陌生人误判成「已注册」。
- **按智能体隔离**。编号带 `scope`（智控台下发的 `agent_id`，单模块为 `default`），
  张三不在 A 智能体里也仍然在 B 智能体里是同一个编号吗？不是 —— 各智能体各一套，
  互不干扰。
- **只在 `mode: local` 生效**。`remote` 模式的特征向量在外部服务里，本地没有底库可比，
  配了也只会打一条告警。
- **提示词会标注**。当前说话人是自动编号时，`<speakers_info>` 里会多一行
  「该说话人尚未登记姓名…不要把它当作真实姓名」，避免大模型把 `unk_xxx` 当成人名。
- **容量受限**。`unknown_max_speakers` 默认 50，超出按 `last_seen_at` 淘汰最久没出现的，
  不会无限增长。填 `0` 表示只识别已有编号、不新建。

**运维接口**（只服务于排查，智控台不调用）：

```bash
# 列出当前作用域下的自动编号
curl "http://127.0.0.1:8003/voiceprint/unknown?key=<auth_key>"

# 删掉某个编号（比如确实是同一个人被拆成了两个编号）
curl -X DELETE -H "Authorization: Bearer <auth_key>" \
     http://127.0.0.1:8003/voiceprint/unknown/unk_a1b2c3d4
```

**智控台部署额外一步**：参数 `server.voiceprint_unknown_mode` 改成 `cluster`
（默认 `off`），阈值用 `server.voiceprint_unknown_threshold`（默认 0.55）。

---

## 4、资源消耗

| 项目 | 数值 |
|---|---|
| 模型体积 | 28.3 MB |
| 常驻内存 | 相比 `remote` 模式**省掉**一整个容器（约 1GB）+ MySQL |
| 单次推理（CPU，2 线程） | 3 秒音频约 200~300ms |
| 首次加载 | 约 1~2 秒（后台预加载，不影响服务启动） |
| 磁盘 | 新增 28MB 模型 + 一个 SQLite 文件（每人约 800 字节） |

对比：内置前需要 `voiceprint-api` 容器（PyTorch + modelscope，镜像 1~2GB）+ 独立 MySQL 库，且 Docker/CPU 下单次推理可能 5 秒以上。

---

## 5、接口说明（供二次开发）

xiaozhi-server 的 **8003 端口**提供了与 voiceprint-api 完全兼容的 4 个接口，智控台无需改动：

| 方法 | 路径 | 鉴权 | 响应 |
|---|---|---|---|
| GET | `/voiceprint/health?key=<token>` | query `key` | `{"total_voiceprints":N,"status":"healthy"}` |
| POST | `/voiceprint/register` | `Authorization: Bearer <token>` | `{"success":true,"msg":"已登记: <id>"}` |
| POST | `/voiceprint/identify` | 同上 | `{"speaker_id":"<id>","score":0.77}` |
| DELETE | `/voiceprint/{speaker_id}` | 同上 | `{"success":true,"msg":"已删除: <id>"}` |

- `register` / `identify` 都是 `multipart/form-data`，字段：`speaker_id`（或 `speaker_ids`，逗号分隔）+ `file`（**.wav，最大 5MB**）。
- `identify` **无论是否过阈值都会返回 score**（智控台靠 `score > 0.5` 判断「这个声音是否已被注册过」）。
- token 就是 `server.auth_key` 的值。

另有 2 个**不在上面契约里**的运维接口（智控台不会调用，只用于排查自动编号）：

| 方法 | 路径 | 鉴权 | 响应 |
|---|---|---|---|
| GET | `/voiceprint/unknown?key=<token>` | query `key` | `{"total":N,"scope":"...","unknown_mode":"cluster","clusters":[...]}` |
| DELETE | `/voiceprint/unknown/{cluster_id}` | `Authorization: Bearer <token>` | `{"success":true,"msg":"已删除: <id>"}` |

> 注意自动编号（`unk_xxxxxxxx`）**不会**出现在 `/voiceprint/identify` 的候选集里，
> 因此 `total_voiceprints` 与智控台的声纹列表都只统计真正的注册人。

手动测试：

```bash
# 健康检查
curl "http://127.0.0.1:8003/voiceprint/health?key=<auth_key>"

# 注册
curl -X POST -H "Authorization: Bearer <auth_key>" \
     -F "speaker_id=test1" -F "file=@zhangsan.wav" \
     http://127.0.0.1:8003/voiceprint/register

# 识别（speaker_ids 为候选集合）
curl -X POST -H "Authorization: Bearer <auth_key>" \
     -F "speaker_ids=test1,test2" -F "file=@who.wav" \
     http://127.0.0.1:8003/voiceprint/identify

# 删除
curl -X DELETE -H "Authorization: Bearer <auth_key>" \
     http://127.0.0.1:8003/voiceprint/test1
```

---

## 6、常见问题

### 日志出现「未安装 sherpa_onnx：声纹识别关闭」
```bash
pip install sherpa_onnx
```

### 日志出现「声纹模型下载失败」
按第一步的手动命令下载，或把已有的模型复制到 `model_dir` 下。**不影响语音对话**。

### 智控台保存 `server.voice_print` 时报「声纹接口地址不能使用 localhost 或 127.0.0.1」
智控台有校验，必须填**局域网 IP**（例如 `http://192.168.1.25:8003/...`），不能用 127.0.0.1。

### 智控台保存时报「声纹接口验证失败」
1. 确认端口是 **8003**（xiaozhi-server 的 http 端口），不是 8005；
2. 确认 `key=` 后面就是 `server.auth_key` 的值，一字不差；
3. 先在浏览器里直接访问该地址，能返回 `{"status":"healthy"}` 再回智控台保存；
4. 检查防火墙是否放行 8003。

### 总是返回「未知说话人」
- 阈值太高：把 `similarity_threshold` 调到 0.45；
- 注册音频质量差：换一段更干净、3~5 秒的音频重新注册；
- 设备麦克风与注册音频的音量/环境差异过大：用同一设备录一段重新注册。

### 把不同的人认成了同一个人
阈值太低。确认 `similarity_threshold` 不低于 **0.45**（智控台还需检查参数 `server.voiceprint_similarity_threshold`）。

### 开了 `unknown_mode: cluster` 但还是返回「未知说话人」
1. 确认 `mode` 是 `local`：`remote` 模式不支持自动编号，日志里会有「仅支持 local 模式」的告警；
2. 确认 `unknown_max_speakers` 不是 `0`（0 表示只识别已有编号、不新建）；
3. 看日志里是否出现「未注册说话人编号失败」，那说明底库写入异常；
4. 用 `GET /voiceprint/unknown?key=<auth_key>` 确认当前作用域里到底有没有编号。

### 同一个人的自动编号被拆成了两个
说明两次录音的相似度低于 `unknown_threshold`。可以：
- 先调低 `unknown_threshold`（0.50 左右），但**不要低于 `similarity_threshold + 0.05`**，否则会把不同的人并到一个编号里，比拆开更糟；
- 或确认是不是麦克风/环境差得太多（同一设备录两段最稳）。

### 自动编号太多，库越来越大
- 调小 `unknown_max_speakers`（默认 50，超出会自动按最久未见淘汰，不会无限增长）；
- 或用 `DELETE /voiceprint/unknown/{cluster_id}` 手工清掉已知的噪音编号。

### 大模型把 `unk_a1b2c3d4` 当成了人名
正常版本不会。`<speakers_info>` 里会额外加一行「该说话人尚未登记姓名…不要把它当作真实姓名」。
如果没看到这行，检查 `inject_system_identity` 是不是被关掉了（关掉后 user 消息里仍带编号，
但不再有提示词说明）。

### 模型把张三说的话记成李四说的
1. 先确认不是**多人抢话**：如果张三说完李四立刻接话，VAD 可能把两句切成同一段，整段只能标一个人。打开逐句识别：`voiceprint.per_sentence: true`；
2. 检查历史里的 user 消息是不是每轮都带 `{"speaker":"..."}`。若从第二轮起变成纯文本，说明拿到的是旧版本（旧实现只在每人首次出现时带一次名字）；
3. 逐句识别依赖 ASR 的句级时间戳，当前 `Qwen3ASRFlash` 不提供，只能按字符比例估算切分——边界可能偏，属正常现象。

### 逐句识别太慢（首字延迟变长）
`per_sentence` 是逐句跑 CAM++，约 0.25 秒/句。按需调小：
- `voiceprint.per_sentence: false`（默认，只有一段音频里确实多人交替时才需要）；
- 或把 `voiceprint.max_sentences` 从 6 调到 3（只识别最长的几句，其余沿用整段身份）。

### 说话人信息太费 token
- `voiceprint.turn_format: text` → `张三：今天吃什么`，比 JSON 更短；
- `voiceprint.roster_mode: current`（默认）只列当前说话人；若曾改成 `full`，改回来；
- `voiceprint.inject_system_identity: false` 可完全关掉 system 里的 `<speakers_info>`（user 消息仍带说话人）。

### 想删掉重来
```bash
# 清空底库（所有已注册声纹，不可恢复）
rm data/voiceprint/speakers.db
```
智控台里的记录仍会保留，需要一并删除，否则会出现「底库里没有、智控台里有」的不一致。

---

## 7、从 voiceprint-api 迁移过来

原来用 `voiceprint-api` 的用户，迁移只需 2 步：

1. 配置里 `mode` 改成 `local`（或直接删掉 `url`），模型按第一步准备好；
2. 智控台的 `server.voice_print` 从 `http://<ip>:8005/voiceprint/health?key=abc` 改成 `http://<ip>:8003/voiceprint/health?key=<server.auth_key>`。

**注意：老的声纹向量无法直接迁移**（旧的存 MySQL `voiceprints` 表，格式不同），需要在智控台重新注册一遍。一般每人 1 分钟，量不大。

旧的 `voiceprint-api` 容器和 `voiceprint_db` MySQL 库在迁移完成后即可停掉删除。
