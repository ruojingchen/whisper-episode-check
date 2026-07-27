#!/usr/bin/env python3
"""校验媒体文件名集数与片头口播集数是否一致（Whisper）。

用法:
  python check_episode_mismatch.py <媒体路径> [--seconds 5] [--clone] [--work-dir DIR]
  python check_episode_mismatch.py <目录> --batch [--seconds 5]

环境变量（克隆时）:
  CLONE_CONDA / CLONE_CONDA_ENV / CLONE_GPT_PATH / CLONE_SOVITS_PATH
  CLONE_FORCE_CPU=1
  GPT_SOVITS_DIR  — 含 inference_api.py 的 GPT-SoVITS 根目录
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

TEXT_CORRECTIONS = {
    "第六五四集": "第六百五十四集",
    "第六五三集": "第六百五十三集",
}

MEDIA_EXTS = {".mp4", ".mkv", ".mov", ".wav", ".mp3", ".m4a", ".flac", ".aac"}


def extract_episode_number(text: str):
    num_map = {
        "零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
        "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
    }
    unit_map = {"十": 10, "百": 100, "千": 1000, "万": 10000}

    def chinese_to_arabic(chinese_str: str):
        result, temp_val, section_val = 0, 0, 0
        for char in chinese_str:
            if char in num_map:
                temp_val = num_map[char]
            elif char in unit_map:
                unit = unit_map[char]
                if unit == 10000:
                    result += (section_val + temp_val) * unit
                    section_val = 0
                else:
                    section_val += (temp_val if temp_val > 0 else 1) * unit
                temp_val = 0
            else:
                return None
        return str(result + section_val + temp_val)

    match = re.search(r"第\s*(\d+|[零一二两三四五六七八九十百千万]+)\s*[集情]", text)
    if match:
        num_str = match.group(1)
        if num_str.isdigit():
            return num_str
        arabic = chinese_to_arabic(num_str)
        if arabic:
            return arabic

    match = re.search(r"(\d+)", text)
    return match.group(1) if match else None


def arabic_to_chinese(num_str: str) -> str:
    digits = "零一二三四五六七八九"
    units = ["", "十", "百", "千"]
    n = int(num_str)
    if n == 0:
        return "零"

    parts = []
    unit_idx = 0
    need_zero = False
    while n > 0:
        n, d = divmod(n, 10)
        if d == 0:
            need_zero = len(parts) > 0
        else:
            if need_zero:
                parts.append("零")
                need_zero = False
            parts.append(units[unit_idx])
            parts.append(digits[d])
        unit_idx += 1
    res = "".join(reversed(parts))
    if res.startswith("一十"):
        res = res[1:]
    return res


def apply_text_corrections(text: str) -> str:
    fixed = text
    for src, dst in TEXT_CORRECTIONS.items():
        fixed = fixed.replace(src, dst)
    return fixed


def slice_head(audio_path: Path, out_wav: Path, seconds: float) -> None:
    from pydub import AudioSegment

    audio = AudioSegment.from_file(str(audio_path))
    ms = int(seconds * 1000)
    (
        audio[:ms]
        .set_channels(1)
        .set_frame_rate(16000)
        .export(str(out_wav), format="wav")
    )


def whisper_transcribe(wav_path: Path, model_name: str = "base") -> str:
    import whisper

    model = whisper.load_model(model_name)
    result = model.transcribe(str(wav_path), language="zh")
    return (result.get("text") or "").strip()


def run_clone(
    ref_wav: Path,
    prompt_text: str,
    target_text: str,
    output_wav: Path,
) -> bool:
    gpt_dir = os.environ.get("GPT_SOVITS_DIR", "").strip()
    if not gpt_dir:
        # 回退到本机历史工程
        default = Path(
            "/Users/xmly/Desktop/工作文件/whisper识别命名报错/GPT-SoVITS"
        )
        gpt_dir = str(default) if default.is_dir() else ""

    if not gpt_dir:
        print("跳过克隆: 未设置 GPT_SOVITS_DIR，且默认工程目录不存在")
        return False

    api = Path(gpt_dir) / "inference_api.py"
    if not api.is_file():
        print(f"跳过克隆: 找不到 {api}")
        return False

    conda = os.environ.get("CLONE_CONDA", "").strip()
    env_name = os.environ.get("CLONE_CONDA_ENV", "").strip()
    if conda and env_name:
        cmd = [
            conda, "run", "-n", env_name, "python",
            str(api), str(ref_wav), prompt_text, target_text, str(output_wav),
        ]
    else:
        cmd = [
            sys.executable, str(api),
            str(ref_wav), prompt_text, target_text, str(output_wav),
        ]

    env = os.environ.copy()
    if os.environ.get("CLONE_FORCE_CPU", "1") not in {"0", "false", "False"}:
        env["CUDA_VISIBLE_DEVICES"] = ""
    if os.environ.get("CLONE_GPT_PATH"):
        env["gpt_path"] = os.environ["CLONE_GPT_PATH"]
    if os.environ.get("CLONE_SOVITS_PATH"):
        env["sovits_path"] = os.environ["CLONE_SOVITS_PATH"]

    try:
        subprocess.run(cmd, check=True, env=env, capture_output=True, text=True)
        print(f"声音克隆已生成: {output_wav}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"声音克隆失败: {e}")
        if e.stdout:
            print("=== clone stdout ===\n", e.stdout)
        if e.stderr:
            print("=== clone stderr ===\n", e.stderr)
        return False


def check_one(
    media_path: Path,
    seconds: float,
    work_dir: Path,
    do_clone: bool,
    model_name: str,
) -> dict:
    filename = media_path.name
    file_ep = extract_episode_number(filename)

    work_dir.mkdir(parents=True, exist_ok=True)
    tmp_wav = work_dir / f"{media_path.stem}_head_{int(seconds)}s.wav"

    result = {
        "file": filename,
        "file_ep": file_ep,
        "text": None,
        "speech_ep": None,
        "status": "无法比对",
        "clone": None,
    }

    try:
        print(f"处理: {filename}（截取前 {seconds}s）")
        slice_head(media_path, tmp_wav, seconds)
        text = whisper_transcribe(tmp_wav, model_name=model_name)
        corrected = apply_text_corrections(text)
        speech_ep = extract_episode_number(text)

        result["text"] = text
        result["speech_ep"] = speech_ep
        print(f"识别内容: {text}")
        if corrected != text:
            print(f"识别纠错后: {corrected}")
        print(f"文件名集数: {file_ep} | 语音识别集数: {speech_ep}")

        if file_ep and speech_ep:
            if file_ep == speech_ep:
                result["status"] = "一致"
                print("结果: ✅ 一致")
            else:
                result["status"] = "不一致"
                print(f"结果: ❌ 不一致！(文件名是 {file_ep}，但识别到的是 {speech_ep})")
                if do_clone:
                    target = apply_text_corrections(f"第{arabic_to_chinese(file_ep)}集")
                    out = work_dir / f"cloned_episode_{file_ep}.wav"
                    ok = run_clone(tmp_wav, corrected, target, out)
                    result["clone"] = str(out) if ok else None
        else:
            print("结果: ⚠️ 无法完整提取集数进行比对")
    finally:
        if tmp_wav.exists():
            # 克隆需要参考音频时先保留到克隆结束；上面克隆已用完
            try:
                tmp_wav.unlink()
            except OSError:
                pass

    return result


def iter_media(path: Path):
    if path.is_file():
        yield path
        return
    for p in sorted(path.rglob("*")):
        if p.is_file() and p.suffix.lower() in MEDIA_EXTS:
            yield p


def main():
    parser = argparse.ArgumentParser(description="Whisper 片头集数 vs 文件名校验")
    parser.add_argument("path", help="媒体文件或目录")
    parser.add_argument("--seconds", type=float, default=5.0, help="截取片头秒数，默认 5")
    parser.add_argument("--clone", action="store_true", help="不一致时尝试 GPT-SoVITS 克隆")
    parser.add_argument("--work-dir", default="", help="临时/输出目录，默认系统临时目录")
    parser.add_argument("--model", default="base", help="Whisper 模型名，默认 base")
    parser.add_argument("--batch", action="store_true", help="目录批量模式（显式标记）")
    args = parser.parse_args()

    path = Path(args.path).expanduser().resolve()
    if not path.exists():
        print(f"错误: 路径不存在 {path}")
        sys.exit(1)

    work_dir = (
        Path(args.work_dir).expanduser().resolve()
        if args.work_dir
        else Path(tempfile.mkdtemp(prefix="whisper_ep_"))
    )

    files = list(iter_media(path))
    if not files:
        print("错误: 未找到可处理的媒体文件")
        sys.exit(1)

    if len(files) > 1 and not args.batch and path.is_dir():
        print(f"将批量处理 {len(files)} 个文件（目录模式）")

    rows = []
    for f in files:
        rows.append(
            check_one(f, args.seconds, work_dir, args.clone, args.model)
        )
        print("-" * 40)

    if len(rows) > 1:
        ok = sum(1 for r in rows if r["status"] == "一致")
        bad = sum(1 for r in rows if r["status"] == "不一致")
        unk = sum(1 for r in rows if r["status"] == "无法比对")
        print(f"汇总: 总数={len(rows)} 一致={ok} 不一致={bad} 无法比对={unk}")
        print(f"工作目录: {work_dir}")


if __name__ == "__main__":
    main()
