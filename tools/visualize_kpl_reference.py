"""生成 KPL 视频的 VISTAL 字幕。

仅生成 ASS：conda run -n actionformer python visualize_kpl.py
同时烧入 MP4：conda run -n actionformer python visualize_kpl.py --burn
烧入结果保存为视频旁的 <视频名>_visualized.mp4，已有文件不会被覆盖。
参考 README：ffmpeg -i INPUT -vf "scale=WIDTHxHEIGHT,subtitles=SUBTITLE" OUTPUT
播放器打开原视频后加载同名 .ass，即可看到时间轴和移动游标。
GT / PRED 均为展示布局的虚构数据，不代表真实标注或模型输出。
"""

import argparse
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vistal import Colour, ColourScheme, vistal


DEFAULT_VIDEO = Path(__file__).resolve().parents[1] / 'data/hok/videos/kpl_001_part1.mp4'


def read_mp4_info(path):
    """使用 OpenCV 读取尺寸，以帧数 / FPS 估算时长（适用于恒定帧率视频）。"""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f'无法打开视频：{path}')
        width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        fps = capture.get(cv2.CAP_PROP_FPS)
        frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not all(math.isfinite(v) and v > 0 for v in (width, height, fps, frames)):
            raise ValueError(f'无法读取有效的视频尺寸、FPS 或帧数：{path}')
        return frames / fps, round(width), round(height)
    finally:
        capture.release()


def burn_subtitles(video, subtitle, width, height):
    """按照 README 的 scale + subtitles 滤镜烧入字幕，输出尺寸与 ASS 画布一致。"""
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg is None:
        raise RuntimeError('找不到 ffmpeg，请在安装了 ffmpeg 的 actionformer 环境中运行。')
    video = video.resolve()
    output = video.with_name(f'{video.stem}_visualized.mp4')
    if output.exists():
        raise FileExistsError(f'输出文件已存在，请先移走或重命名：{output}')
    # 将字幕复制到固定的临时文件名，避免路径中的空格、引号等被滤镜语法解释。
    with tempfile.TemporaryDirectory(prefix='vistal_') as temp_dir:
        shutil.copyfile(subtitle, Path(temp_dir) / 'overlay.ass')
        command = [
            ffmpeg, '-hide_banner', '-nostdin', '-n', '-i', str(video),
            '-vf', f'scale={width}x{height},subtitles=overlay.ass',
            '-c:v', 'libx264', '-crf', '18', '-preset', 'medium',
            '-c:a', 'copy', '-movflags', '+faststart', str(output),
        ]
        subprocess.run(command, cwd=temp_dir, check=True)
    print(f'MP4: {output}')
    return output


def example_annotations(duration):
    # 英文显示名称可避免播放器缺少中文字体；以下类别仅用于演示。
    label_names = {
        0: 'Background',  # TODO: 替换为实际背景类别名称。
        1: 'Action A',  # TODO: 替换为实际动作类别名称。
        2: 'Action B',  # TODO: 替换为实际动作类别名称。
        3: 'Action C',  # TODO: 替换为实际动作类别名称。
    }
    # (开始秒, 结束秒, 类别 ID)，相对于当前视频片段的起点。
    gt = [
        (0, duration * 0.15, 0),
        (duration * 0.15, duration * 0.35, 1),
        (duration * 0.35, duration * 0.45, 0),
        (duration * 0.45, duration * 0.68, 2),
        (duration * 0.68, duration * 0.80, 0),
        (duration * 0.80, duration * 0.95, 3),
        (duration * 0.95, duration, 0),
    ]  # TODO: 用真实 GT 标注替换这些示例区间，时间单位为秒。
    pred = [
        (0, duration * 0.18, 0),
        (duration * 0.18, duration * 0.38, 1),
        (duration * 0.38, duration * 0.48, 0),
        (duration * 0.48, duration * 0.72, 2),
        (duration * 0.72, duration * 0.78, 0),
        (duration * 0.78, duration * 0.92, 3),
        (duration * 0.92, duration, 0),
    ]  # TODO: 用 ActionFormer 的真实预测替换；若时间为帧索引，先除以 FPS。
    return label_names, gt, pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, default=DEFAULT_VIDEO)
    parser.add_argument('--output', type=Path, help='默认写入视频旁的同名 .ass')
    parser.add_argument('--burn', action='store_true', help='生成 ASS 后，用 FFmpeg 烧入新 MP4（默认关闭）')
    args = parser.parse_args()
    duration, width, height = read_mp4_info(args.video)
    label_names, gt, pred = example_annotations(duration)
    colour_scheme = ColourScheme(colours=[
        Colour(r=90, g=100, b=115, alpha=80),
        Colour(r=65, g=195, b=255),
        Colour(r=255, g=185, b=65),
        Colour(r=195, g=115, b=255),
    ])
    # 使用视频尺寸的两倍作为 ASS 画布，保持原始宽高比。
    sub = vistal(
        temporal_list_dict={'GT (DEMO)': gt, 'PRED (DEMO)': pred},
        label_names=label_names,
        colour_scheme=colour_scheme,
        video_duration=duration,
        display_width=width * 2,
        display_height=height * 2,
        timeline_height=max(8, round(height * 0.045)),
        font_size=max(16, round(height * 0.05)),
        font_name='DejaVu Sans Mono',
        text_outline=2,
        show_legend=True,
    )
    output = args.output or args.video.with_suffix('.ass')
    if output.resolve() == args.video.resolve():
        parser.error('--output 不能与输入视频相同')
    output.parent.mkdir(parents=True, exist_ok=True)
    sub.save(output, confirm_overwrite=False)
    print(f'Video: {width}x{height}, {duration:.3f} seconds')
    print(f'ASS: {output.resolve()}')
    print('GT / PRED 为示例，请替换 example_annotations() 中的 TODO 数据。')
    if args.burn:
        burn_subtitles(args.video, output, width * 2, height * 2)


if __name__ == '__main__':
    main()
