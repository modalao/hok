"""将 tools/export_detections.py 的 JSON 预测渲染为 VISTAL 时间轴字幕。

用 --json 指定预测结果，用 --gt 指定对应的标注文件。
默认使用 data/hok/videos/ 视频，--hd 使用原始视频，--burn 烧录字幕。
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# 把仓库根加入 sys.path，使 `import vistal` 能命中 OpenTAD/vistal
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2

from vistal import ColourScheme, Colour, vistal

# OpenTAD 仓库根：所有默认数据路径都相对它解析，脚本自包含、与运行目录无关
_REPO = Path(__file__).resolve().parent.parent

# 默认路径（全部在 OpenTAD 仓库内，不依赖外部仓库）
DEFAULT_GT = _REPO / "data/hok/hok_18_merged/annotations/hok_18_merged.json"
DEFAULT_VIDEO_DIR = _REPO / "data/hok/videos"          # 224px 低清视频（已迁入）
# 中文字体所在目录（烧入时通过 XDG_DATA_HOME 让 fontconfig/libass 找到）
FONT_DIR = _REPO / "fonts"

# 高清视频配置（--hd 时使用）
HD_VIDEO_DIR = _REPO / "kpl_original_video"            # 720p 高清视频
MANIFEST = _REPO / "data/hok/video_manifest.json"      # 视频名 → 比赛名映射（已迁入）
HD_SUFFIX = "hd"  # 高清输出文件名后缀，如 kpl_002_part1_hd_visualized.mp4
HD_PAD_TOP = 100     # 高清：顶部黑边高度（放 18 类图例）
HD_PAD_BOTTOM = 170  # 高清：底部黑边高度（放 GT+PRED 两条时间轴）


# ============================================================================
# 可视化样式参数（按需修改，改完重新运行脚本即可生效）
# ============================================================================
# 时间轴标签字号：随视频高度自适应（height 为视频高度，224 时约等于 16）
FONT_SIZE_MIN = 16             # 字号下限
FONT_SIZE_RATIO = 0.05         # 字号 = max(FONT_SIZE_MIN, round(height * FONT_SIZE_RATIO))

# 时间轴条高度（同样随高度自适应）
TIMELINE_HEIGHT_MIN = 8        # 高度下限
TIMELINE_HEIGHT_RATIO = 0.045  # 高度 = max(TIMELINE_HEIGHT_MIN, round(height * TIMELINE_HEIGHT_RATIO))

# 顶部图例
LEGEND_FONT_SIZE_MIN = 11      # 图例字号下限
LEGEND_FONT_SIZE_RATIO = 0.03  # 图例字号 = max(MIN, round(height * RATIO))；224→11，720→22
LEGEND_PER_LINE = 6            # 图例每行个数（均分宽度、上下对齐）

# 其它
TEXT_OUTLINE = 2               # 文字描边宽度（像素）
SHOW_LEGEND = True             # 是否显示顶部图例


def read_mp4_info(path):
    """用 OpenCV 读取尺寸，以帧数/FPS 估算时长（适用于恒定帧率视频）。"""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"无法打开视频：{path}")
        w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not all(math.isfinite(v) and v > 0 for v in (w, h, fps, frames)):
            raise ValueError(f"无法读取有效的尺寸/FPS/帧数：{path}")
        return frames / fps, round(w), round(h)
    finally:
        cap.release()


def burn_subtitles(video, subtitle, width, height, out_dir, output_stem,
                   overwrite=False, pad_top=0, pad_bottom=0):
    """把字幕烧入视频，输出到 out_dir。

    width/height 是最终画布尺寸（= 视频 + 上下黑边）。pad_top/pad_bottom > 0 时，
    视频上下各加对应高度的黑边（背景黑色），字幕放在黑边里、不遮挡画面。
    output_stem 决定输出文件名（<output_stem>_visualized.mp4）。
    overwrite=True 时覆盖同名 MP4，否则已存在则跳过。
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("请安装带 libass 的 FFmpeg，并将其加入 PATH。")
    video = Path(video).resolve()
    output = Path(out_dir) / f"{output_stem}_visualized.mp4"
    if output.exists() and not overwrite:
        print(f"  [跳过] 已存在 {output.name}")
        return output

    if pad_top or pad_bottom:
        # 上下加黑边，把字幕（图例在上、时间轴在下）放到黑边里
        vf = f"pad={width}:{height}:0:{pad_top}:color=black,subtitles=overlay.ass"
    else:
        # 无黑边：直接缩放 + 叠加字幕
        vf = f"scale={width}x{height},subtitles=overlay.ass"

    # 字幕复制到固定临时名，避免路径空格/引号被滤镜语法解释
    with tempfile.TemporaryDirectory(prefix="vistal_") as temp_dir:
        shutil.copyfile(subtitle, Path(temp_dir) / "overlay.ass")
        cmd = [
            ffmpeg, "-hide_banner", "-nostdin", "-y" if overwrite else "-n",
            "-i", str(video),
            "-vf", vf,
            "-c:v", "libx264", "-crf", "18", "-preset", "medium",
            "-c:a", "copy", "-movflags", "+faststart", str(output),
        ]
        # 让 fontconfig/libass 在 FONT_DIR 里找中文字体，并把字体缓存写到仓库内（/home 已满）
        env = dict(os.environ)
        env["XDG_DATA_HOME"] = str(FONT_DIR.parent)
        env["XDG_CACHE_HOME"] = str(FONT_DIR.parent / ".cache")
        subprocess.run(cmd, cwd=temp_dir, check=True, env=env)
    print(f"  [烧入] {output.name}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--gt", type=Path, nargs="?", const=DEFAULT_GT, default=None,
                        help="额外画 GT 时间轴：--gt 用默认 hok_18_merged.json，或 --gt <json路径>")
    parser.add_argument("--video-dir", type=Path, default=DEFAULT_VIDEO_DIR)
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="输出目录，默认写到 json 同级的 visualized/ 下")
    parser.add_argument("--limit", type=int, default=5, help="只处理前 N 个视频")
    parser.add_argument("--videos", nargs="+", default=None, help="显式指定视频 id 列表（覆盖 --limit）")
    parser.add_argument("--burn", action="store_true", help="生成 ASS 后用 FFmpeg 烧入 MP4")
    parser.add_argument("--font", type=str, default="Noto Sans SC", help="ASS 使用的字体家族名")
    parser.add_argument("--overwrite", action="store_true",
                        help="覆盖已存在的同名输出文件（ASS/MP4，默认跳过）")
    parser.add_argument("--hd", action="store_true",
                        help="用 kpl_original_video 下的 720p 高清视频，输出文件名加 hd 后缀")
    args = parser.parse_args()

    data = json.load(open(args.json, encoding="utf-8"))
    meta = data["meta"]
    results = data["results"]
    label_names = meta["class_names"]  # list，index 即 label_id
    n_classes = len(label_names)

    # 决定处理哪些视频
    if args.videos:
        video_ids = args.videos
    else:
        video_ids = list(results.keys())[: args.limit]

    if args.gt:
        gt_db = json.load(open(args.gt, encoding="utf-8"))["database"]

    # 18 类配色（GT 和 PRED 共用同一套颜色）
    colour_scheme = ColourScheme(n_colours=n_classes, random_seed=42)

    out_dir = args.output_dir or (args.json.parent / "visualized")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.hd:
        manifest = json.load(open(MANIFEST, encoding="utf-8"))

    for vid in video_ids:
        if args.hd:
            # 通过 manifest 找到对应的高清视频（720p 原始视频）
            match_name = manifest[vid]["match"].split("/")[-1]
            part = vid.split("_")[-1]  # part1 / part2 / ...
            video_path = Path(HD_VIDEO_DIR) / match_name / f"{part}.mp4"
            scale = 1
            suffix = f"_{HD_SUFFIX}"
            pad_top, pad_bottom = HD_PAD_TOP, HD_PAD_BOTTOM
        else:
            video_path = Path(args.video_dir) / f"{vid}.mp4"
            scale = 2
            suffix = ""
            pad_top = pad_bottom = 0

        if not video_path.exists():
            print(f"[跳过] 找不到视频 {video_path}")
            continue

        duration, width, height = read_mp4_info(video_path)
        # 画布尺寸：非高清为 2 倍放大；高清为原尺寸 + 上下黑边（放图例/时间轴，不遮挡画面）
        canvas_w = width * scale
        canvas_h = height * scale + pad_top + pad_bottom
        pred = [(d["segment"][0], d["segment"][1], d["label_id"])
                for d in results.get(vid, [])]

        temporal = {"PRED": pred}
        if args.gt and vid in gt_db:
            gt = [(a["segment"][0], a["segment"][1], a["label_id"])
                  for a in gt_db[vid]["annotations"]]
            temporal = {"GT": gt, "PRED": pred}

        sub = vistal(
            temporal_list_dict=temporal,
            label_names=label_names,
            colour_scheme=colour_scheme,
            video_duration=duration,
            display_width=canvas_w,
            display_height=canvas_h,
            timeline_height=max(TIMELINE_HEIGHT_MIN, round(height * TIMELINE_HEIGHT_RATIO)),
            font_size=max(FONT_SIZE_MIN, round(height * FONT_SIZE_RATIO)),
            font_name=args.font,
            text_outline=TEXT_OUTLINE,
            show_legend=SHOW_LEGEND,
            legend_font_size=max(LEGEND_FONT_SIZE_MIN, round(height * LEGEND_FONT_SIZE_RATIO)),
            legend_per_line=LEGEND_PER_LINE,
        )
        out_stem = f"{vid}{suffix}"
        ass_path = out_dir / f"{out_stem}.ass"
        if ass_path.exists() and not args.overwrite:
            print(f"[跳过] 已存在 {ass_path.name}")
        else:
            sub.save(ass_path, confirm_overwrite=False)
            print(f"[ASS] {ass_path}  ({width}x{height}, {duration:.1f}s, "
                  f"{'GT+PRED' if args.gt else 'PRED'} 时间轴)")

        if args.burn:
            burn_subtitles(video_path, ass_path, canvas_w, canvas_h,
                           out_dir, out_stem, overwrite=args.overwrite,
                           pad_top=pad_top, pad_bottom=pad_bottom)

    print(f"\n完成：共处理 {len(video_ids)} 个视频，输出目录 {out_dir.resolve()}")


if __name__ == "__main__":
    main()
