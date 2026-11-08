# 说话语言切换（TTS 音色切换）

给智能体加一个语音指令：**说一句话就能换声音**。用户说「换普通话」「用闽南语说」时，
大模型调用 `change_voice_language` 工具，把当前会话的 TTS 音色切过去，并用新音色播报一句确认语。

> 设计边界：**只切 TTS 音色**。系统提示词里的 `{{language}}` 与各 TTS 供应商的
> `language` 参数都不变，模型说什么话由所选音色的实际语种决定。

## 1. 支持的语言

固定两种，不开放任意语种：

| 语言 | 用户可能的说法 | 说明 |
| --- | --- | --- |
| 普通话 | 普通话 / 国语 / 中文 / 汉语 / zh / zh-CN / Mandarin | 需要你在配置里填一个普通话音色 ID |
| 闽南语 | 闽南语 / 闽南话 / 台语 / 台湾话 / nan / Hokkien | 示例值 `longanmin_v3`（阿里百炼 CosyVoice v3 闽南语女声） |

说其它语种（英语、日语…）时工具**不会切音色**，只回「我只会用普通话或闽南语说话哦。」

## 2. 配置

### 2.1 启用工具

`config.yaml` 的 `Intent.function_call.functions` 里加入（或用 `data/.config.yaml` 覆盖）：

```yaml
Intent:
  function_call:
    type: function_call
    functions:
      - play_music
      - change_voice_language
```

> 注意：`data/.config.yaml` 里的 `functions` 是**整体覆盖** `config.yaml` 的同名列表，不是追加。

### 2.2 配置语种 → 音色

```yaml
plugins:
  change_voice_language:
    voices:
      普通话: ""            # 填你账号下可用的普通话音色 ID
      闽南语: longanmin_v3
    # 恢复默认时使用的音色；不填则用「连接初始化时的音色」
    default_voice: longanmin_v3
```

`voices` 支持三种写法：

```yaml
# 1) 直接给音色 ID
voices:
  闽南语: longanmin_v3

# 2) 音色 + 模型一起覆盖（音色与模型强绑定，v2 音色配 v3 模型会被供应商拒绝）
voices:
  普通话: {voice: longxiaochun_v2, model: cosyvoice-v2}

# 3) 字符串写法（适合智控台的单行输入框）
voices: "普通话=longxiaochun_v2;闽南语=longanmin_v3"
```

**值留空 = 该语言还没配置**：调用时不切换，回「普通话的音色还没配置，先保持我原来的声音吧。」

### 2.3 音色 ID 去哪查

- 仓库内的历史种子数据只覆盖 v2 音色：`main/manager-api/src/main/resources/db/changelog/202509161701.sql`（本地也有 `202507071530.sql` 的 aliyun_stream 版本）。
- v3 音色（如本机在用的 `cosyvoice-v3-flash`）请到阿里云百炼控制台「音色列表」按当前 `model` 查看；**部分 v3 音色需要单独申请开通**。
- 音色 ID 填错不会在启动时报错，会在下一次合成时由供应商返回错误（见 §5）。

## 3. 生效时机

| 供应商类型 | 代表 | 换音色后什么时候生效 |
| --- | --- | --- |
| 单流式 / 非流式 | `edge`、`doubao`、`openai`、`tencent`、`paddle_speech` | **下一句**（每句都重新请求） |
| 双流式（已适配） | `alibl_stream`（本机默认） | **同一轮的下一句**：工具调用后先重开 TTS 会话，确认语就是新音色 |
| 双流式（未适配重开） | `aliyun_stream`、`huoshan_double_stream`、`xunfei_stream` | **下一轮**（属性已改，但本轮会话仍在用旧音色） |
| 参考音频类 | `gpt_sovits_v2`、`gpt_sovits_v3`、`fishspeech`(写 `reference_id`)、`default` | 前两者**不支持**在线切换，会明确回「当前音色不支持在线切换」 |

## 4. 供应商适配矩阵

| 供应商 | 音色存放位置 | 是否支持运行时切换 |
| --- | --- | --- |
| `base.py`（基类） | `self.voice` | 支持（默认实现） |
| `minimax_httpstream` | `self.voice` + `voice_setting["voice_id"]` | 支持（两个字段同步） |
| `paddle_speech` | `self.spk_id`（整数） | 支持（非整数返回不支持） |
| `tencent` | `self.voice`（整数） | 支持（非整数返回不支持） |
| `fishspeech` | `self.reference_id` | 支持（写参考 id） |
| `gpt_sovits_v2` / `gpt_sovits_v3` | 参考音频 `ref_audio` | **不支持**，返回 False |
| `default`（占位 TTS） | — | **不支持** |

新增供应商时：若音色不在 `self.voice` 上，覆写 `get_voice` / `set_voice` 即可；
若是双流式且整轮复用一条 WebSocket，再覆写 `restart_stream_for_voice_switch()` 置一个标志，
并在自己的 `text_to_speak()` 入口重开会话（可参照 `alibl_stream.py`）。

## 5. 失败与降级

| 场景 | 用户听到 / 系统行为 |
| --- | --- |
| 普通话音色未配置（空串） | 「普通话的音色还没配置，先保持我原来的声音吧。」音色不变 |
| 说了不支持的语言 | 「我只会用普通话或闽南语说话哦。」音色不变 |
| 当前供应商不支持切换 | 「当前音色不支持在线切换。」 |
| TTS 尚未初始化 | 「现在还不能换声音，稍后再试。」 |
| 音色 ID 写错 | 属性已切换，下一次合成由供应商报错；`alibl_stream` 的 `start_session` 失败会被捕获并 `continue`，本轮静音但不崩 |
| 工具内部异常 | 收敛为 `Action.NONE`，只记 error 日志，不影响对话主链路 |

## 6. 代码位置

| 内容 | 文件 |
| --- | --- |
| 工具函数 | `main/xiaozhi-server/plugins_func/functions/change_voice_language.py` |
| 供应商接口 | `main/xiaozhi-server/core/providers/tts/base.py`（`get_voice` / `set_voice` / `restart_stream_for_voice_switch`） |
| 双流式重开会话 | `main/xiaozhi-server/core/providers/tts/alibl_stream.py` |
| 初始音色快照 | `main/xiaozhi-server/core/connection.py`（`_initial_tts_voice`） |
| 智控台插件元数据 | `main/manager-api/src/main/resources/db/changelog/202611081600.sql` |
| 测试 | `tests/plugins_func/test_change_voice_language.py`、`tests/core/providers/tts/test_voice_switch.py` |

## 7. 常见问题

**Q：换音色后唤醒词回复还是老声音？**
唤醒词回复音频按 `tts.voice` 分桶缓存（`core/handle/helloHandle.py`），换音色后会自动落到新桶，
首次使用会临时合成一次，之后复用；不会串音。

**Q：能不能再加「英语」？**
工具与配置的形态支持，但当前产品口径固定两种语言（见 `SUPPORTED_LANGUAGES`）。
若要放开，需要同时改：`SUPPORTED_LANGUAGES`、`LANGUAGE_ALIASES`、工具 description 的 `enum`、
以及 `tests/plugins_func/test_change_voice_language.py` 里「只有两种语言」的断言。

**Q：为什么不用 `{{language}}` 让模型自己换语言？**
那是提示词变量，改它不会改变 TTS 音色；本功能按需**只切音色**，两者互不干扰。
