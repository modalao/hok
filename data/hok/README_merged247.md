# 老数据 + 新增 247 视频

原有 `hok_18`、`hok_24` 标注、类别表、训练配置及 `video_manifest.json` 均保留。
新增视频解压到共享目录 `data/hok/videos/`，保留 JSON 中的中文视频名。

| 版本 | 标注文件 | 训练视频 | 验证视频 | 总视频 | 标注数 |
| --- | --- | ---: | ---: | ---: | ---: |
| 18 类 | `hok_18_merged/annotations/hok_18_merged.json` | 257 | 111 | 368 | 2856 |
| 24 类 | `hok_24_merged/annotations/hok_24_merged.json` | 258 | 111 | 369 | 6100 |

两个版本的视频数相差 1，是因为原 24 类数据比原 18 类多一个仅有线优/线劣标注的视频。
新数据沿用输入文件的 173 training / 74 validation 划分，旧数据也保持原划分。
两份新增 `category_idx.txt` 分别与旧版本完全一致；合并文件所有 `label_id`
统一为对应类别表的从 0 开始的行号。OpenTAD 本身也是按标签字符串和类别表取索引。
标注时间单位仍为视频内的秒，保留输入的 duration、fps 和真实 frame。

24 类版本现使用新上传的 `kpl_new_video/hok_24_247.json`，包含新视频的全部
4341 条标注（2037 条事件 + 2304 条线优/线劣），与旧 24 类的 1759 条标注合并。
新文件的 `label_id` 按标签名称转换到旧类别表：线优/线劣仍为 0–5，
“团战”从 6 转为 23，击杀类从 7–23 转为 6–22。原始输入文件不修改。
此前缺少新线优/线劣的合并版已备份为
`hok_24_merged/annotations/hok_24_merged.before_full24.json`，旧统计报告备份为
`merge_247_report.before_full24.json`。18 类合并文件保持原样。

旧 24 类 `kpl_018_part1` 的一条 `中路线劣` 标注 `[300, 301]` 超过视频长度
300.167 秒，仅在新增合并文件中裁为 `[300, 300.167]`，未改动原文件。
源文件 SHA256、统计和修复详情见 `merge_247_report.json`。

已检查全部 369 个视频的真实帧数、帧率、224×224 尺寸和首尾帧解码。
两个配置的 train / val / test 数据集均已构建，并各自实际加载了新旧视频样本。
用于 mAP 的 test 管线包含全部 111 个验证视频，沿用原项目逻辑。
这里只完成数据准备和加载检查，尚未启动完整训练。

## 启动 AdaTAD

在仓库根目录执行，使用现有 `opentad` 环境。这两份新增配置使用 VideoMAE V1 Base、
224 分辨率、768 帧窗口、adapter、AMP，训练 100 轮，每 10 轮保存 checkpoint。
沿用已有学习率及 5 轮 warmup / 100 轮余弦计划；第 42 轮起每两轮评估一次 mAP。
配置所需的 K400 预训练权重已存在于 `pretrained/`。

```bash
cd /data0/zhouruixiao/OpenTAD
source /data0/zhouruixiao/miniconda3/etc/profile.d/conda.sh
conda activate opentad

# 18 类：单卡
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nnodes=1 --nproc_per_node=1 \
  tools/train.py \
  configs/adatad/hok/e2e_hok_merged_videomae_b_768x1_224_adapter_18cls.py \
  --seed 42

# 24 类：单卡（与上面的命令分别执行）
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nnodes=1 --nproc_per_node=1 \
  tools/train.py \
  configs/adatad/hok/e2e_hok_merged_videomae_b_768x1_224_adapter_24cls.py \
  --seed 42
```

输出分别为：

- `exps/hok/adatad_18cls_merged247_videomae_b_768x1_224_adapter/gpu1_id0/`
- `exps/hok/adatad_24cls_merged247_videomae_b_768x1_224_adapter/gpu1_id0/`

默认 batch_size=2 是所有 GPU 的总 batch，单卡显存不足时在命令末尾追加：

```bash
--cfg-options solver.train.batch_size=1 solver.val.batch_size=1 solver.test.batch_size=1
```

双卡可改为 `CUDA_VISIBLE_DEVICES=0,1`、`--nproc_per_node=2`，默认总 batch=2
即每卡 1。使用更多卡时需显式设置三个 batch_size 为 GPU 数的整数倍。
重新开一组实验可加 `--id 1`，输出到新的实验目录。
断点续训在对应命令末尾追加 `--resume <该合并版本的checkpoint路径>`。

## 重新执行数据准备

```bash
python tools/prepare_data/hok/merge_hok_new.py
```

脚本只接受内容一致的已有输出，遇到不同内容的同名文件会报错，不覆盖原标注。
从之前的部分 24 类合并版升级时使用 `python tools/prepare_data/hok/merge_hok_new.py --update-24`，
仅允许备份并更新派生的 24 类合并 JSON 和统计报告；本次升级已完成，之后可正常重复执行。
它使用新数据的视频 ID 匹配压缩包，并核对 mapping 中的 subset；mapping 内
`source_annotation_ids` 是新导出来源编号，不作为与旧视频去重或重命名的依据。
