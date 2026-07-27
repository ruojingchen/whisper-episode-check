---
name: whisper-episode-check
description: >-
  用 Whisper 识别音视频片头口播集数，并与文件名中的集数比对，检测命名报错；
  不一致时可选用 GPT-SoVITS 克隆正确集数口播。在用户提到 Whisper 识别集数、
  报集错误、片头口播与文件名不一致、集数校验、episode mismatch 时使用。
---

# Whisper 片头集数校验（命名报错）

用 ASR 听片头「第 X 集」口播，对照文件名里的集数，找出命名错误。

## 何时使用

- 批量/单集检查音视频文件名与片头口播是否一致
- 用户提到 Whisper / FunASR 识别集数、报集错误、命名报错
- 需要在不一致时用 GPT-SoVITS 生成正确集数口播（可选）

## 工作流

复制并跟踪：

```
Progress:
- [ ] 1. 确认输入与环境
- [ ] 2. 截取片头并 ASR
- [ ] 3. 提取并比对集数
- [ ] 4.（可选）不一致则声音克隆
- [ ] 5. 汇总报告
```

### 1. 确认输入与环境

- 输入：单个或多个 `.mp4` / `.wav` / 其它 ffmpeg 可读媒体
- 依赖：`ffmpeg`、`openai-whisper`（或 `funasr`）、`pydub`
- 克隆（可选）：GPT-SoVITS + `inference_api.py`、对应 conda 环境与权重路径
- 执行前先问清：只校验，还是校验 + 克隆修正口播

默认脚本路径（本机历史工程，可被用户覆盖）：

```
SOURCE_DIR=/Users/xmly/Desktop/工作文件/whisper识别命名报错
```

优先执行 skill 内脚本：

```bash
python scripts/check_episode_mismatch.py <媒体路径> [--seconds 5] [--clone] [--work-dir DIR]
```

若用户指定使用工程目录原脚本，再回退到：

```bash
python "$SOURCE_DIR/recognize_speech_server.py" <媒体路径>   # 服务器/完整版（含克隆）
python "$SOURCE_DIR/recognize_speech_whisper.py" <媒体路径>  # 本机 Whisper + 克隆
python "$SOURCE_DIR/recognize_speech.py" <媒体路径>         # 仅校验，截取前 30s
python "$SOURCE_DIR/recognize_speech_funasr.py" <媒体路径>  # FunASR 替代 Whisper
```

### 2. 截取片头并 ASR

1. 从媒体截取**前 N 秒**（默认 **5**；早期脚本用 30）
2. 转为单声道、16 kHz WAV 临时文件
3. Whisper：`load_model("base")` + `transcribe(..., language="zh")`
4. 备选：FunASR `paraformer-large` + VAD（中文更稳时可换）

识别后再做小词典纠错（常见 ASR 漏读「百」等）：

| 识别错 | 纠正为 |
| :--- | :--- |
| 第六五四集 | 第六百五十四集 |
| 第六五三集 | 第六百五十三集 |

可按项目继续扩充 `TEXT_CORRECTIONS`。

### 3. 提取并比对集数

从**文件名**和**识别文本**各自提取集数：

1. 优先匹配 `第\s*(\d+|中文数字)\s*[集情]`
2. 否则取文本中第一个阿拉伯数字
3. 中文数字需转阿拉伯（含「十/百/千/万」「两」）

比对结果：

| 情况 | 输出 |
| :--- | :--- |
| 两边相等 | ✅ 一致 |
| 两边都有但不等 | ❌ 不一致（文件名 X，识别 Y） |
| 任一边缺失 | ⚠️ 无法完整比对 |

**默认约定**：文件名集数为「应有正确集数」；口播集数为「实际播出」。不一致 = 命名或口播至少一侧有误，需人工确认以哪边为准。

### 4.（可选）不一致则声音克隆

仅在用户明确要求修复口播时执行：

1. 参考音频：片头临时 WAV
2. `prompt_text`：纠错后的识别文本（音色参考）
3. `target_text`：`第{中文数字}集`（由文件名集数 `arabic_to_chinese` 生成，再过纠错表）
4. 调用 GPT-SoVITS：

```bash
python GPT-SoVITS/inference_api.py <参考音频> <参考文本> <目标文本> <输出.wav>
```

服务器环境变量（见 `recognize_speech_server.py`）：

- `CLONE_CONDA_ENV`（默认 `crjenv`）
- `CLONE_FORCE_CPU=1`（旧驱动 CUDA 失败时强制 CPU）
- `CLONE_GPT_PATH` / `CLONE_SOVITS_PATH`

克隆失败时打印 stdout/stderr，不要吞错。

### 5. 汇总报告

对每个文件输出：

```
文件: <basename>
文件名集数: <n|None>
识别文本: <text>
识别集数: <n|None>
结果: 一致 | 不一致 | 无法比对
克隆产物: <path|跳过>
```

批量时再给统计：总数 / 一致 / 不一致 / 无法比对。

## 集数提取要点

- 口播常见「第 N 集」「第 N 情」
- 「一十X」显示为「十X」（10–19）
- 不要把文件名里无关数字（日期、ID）误当集数：有「第…集/情」时以该模式为准

## 环境注意

- 未装 `ffmpeg` / Whisper 时：告知用户并停止，禁止擅自大规模装环境
- 克隆子进程若 CUDA 初始化失败：设 `CUDA_VISIBLE_DEVICES=""` 重试
- 临时 WAV 用完删除
- 路径、conda、权重因机器而异：以用户当前环境变量或参数为准，不要写死旧服务器绝对路径到新环境

## 参考实现

- Skill 脚本：[scripts/check_episode_mismatch.py](scripts/check_episode_mismatch.py)
- 历史工程：`/Users/xmly/Desktop/工作文件/whisper识别命名报错/`
  - `recognize_speech_server.py` — 最完整（纠错 + 克隆 + 环境变量）
  - `recognize_speech_whisper.py` — 本机 Whisper 版
  - `GPT-SoVITS/inference_api.py` — 克隆入口
