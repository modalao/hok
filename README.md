# OpenTAD 王者荣耀视频事件检测

本项目输入王者荣耀比赛视频，输出事件类别、起止时间和置信度。**18 类模型**检测野怪击杀与团战。**24 类模型**另外检测上、中、下三路的线优和线劣。

## 1. 获取代码和放置下载包

~~~bash
git clone https://github.com/modalao/hok.git OpenTAD
cd OpenTAD
~~~

标注和索引随代码一起下载。网盘下载的 TAR 包可放在任意目录，**解压时统一选择 OpenTAD/ 根目录**。

| 下载包 | 解压后的文件位置 | 用途 |
| --- | --- | --- |
| HOK_发布模型.tar | exps/hok/ 下的 71_best.pth 和 81_best.pth | 评测、推理 |
| HOK_训练视频.tar | data/hok/videos/ | 评测、推理、训练 |
| HOK_训练初始化.tar | pretrained/ 下的 VideoMAE 初始化权重 | 复训时需要 |
| HOK_原始输入.tar | kpl_original_video.zip 和 kpl_new_video/videos_224.zip | 查阅原片或重新整理数据 |
| SHA256SUMS.txt | 与下载的 TAR 包放在一起 | 校验下载 |

查看高清旧视频时，再把 kpl_original_video.zip 解压到 OpenTAD/kpl_original_video/。新增视频的 videos_224.zip 保持在 kpl_new_video/，合并脚本直接读取这个 ZIP。

~~~text
OpenTAD/
├── configs/adatad/hok/
│   ├── hok_18cls.py
│   └── hok_24cls.py
├── data/hok/
│   ├── hok_18_merged/annotations/hok_18_merged.json
│   ├── hok_24_merged/annotations/hok_24_merged.json
│   └── videos/                       ← 视频包
├── exps/hok/                         ← 模型包
│   ├── adatad_18cls_merged247_videomae_b_768x1_224_adapter/gpu2_id0/checkpoint/71_best.pth
│   └── adatad_24cls_first_person_videomae_b_768x1_224_adapter/gpu2_id0/checkpoint/81_best.pth
├── pretrained/                       ← 可选，训练初始化包
│   └── vit-base-p16_videomae-k400-pre_16x4x1_kinetics-400_20221013-860a3cd3.pth
├── kpl_new_video/
│   ├── hok_18_247_video_mapping.json
│   └── videos_224.zip                ← 可选，原始输入包
├── kpl_original_video.zip            ← 可选，原始输入包
└── kpl_original_video/               ← 可选，解压旧视频 ZIP 后生成
~~~

## 2. 安装运行环境

建议使用 Linux、NVIDIA GPU、Python 3.10 和 CUDA 11.8。系统需有可用的 NVIDIA 驱动和 C++ 编译器，后者用于安装一维 NMS 扩展。以下命令在 OpenTAD 根目录运行：

~~~bash
conda create -n opentad python=3.10 -y
conda activate opentad

python -m pip install torch==2.1.0 torchvision==0.16.0 \
  --index-url https://download.pytorch.org/whl/cu118
python -m pip install openmim
mim install mmcv==2.1.0
python -m pip install --no-build-isolation -r requirements.txt
~~~

## 3. 用现有权重复评

两套模型都在各自的合并标注上评测，覆盖**同一批 111 段混合视角验证视频**。按需要运行 18 类或 24 类命令。示例使用 GPU 0，可按机器情况替换。

~~~bash
WEIGHTS18=exps/hok/adatad_18cls_merged247_videomae_b_768x1_224_adapter/gpu2_id0/checkpoint/71_best.pth
WEIGHTS24=exps/hok/adatad_24cls_first_person_videomae_b_768x1_224_adapter/gpu2_id0/checkpoint/81_best.pth

# 18 类
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc-per-node=1 tools/test.py \
  configs/adatad/hok/hok_18cls.py --checkpoint "$WEIGHTS18" \
  --cfg-options model.backbone.custom.pretrain=None post_processing.save_dict=True

# 24 类
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc-per-node=1 tools/test.py \
  configs/adatad/hok/hok_24cls.py --checkpoint "$WEIGHTS24" \
  --cfg-options model.backbone.custom.pretrain=None post_processing.save_dict=True
~~~

- 18 类结果在 exps/hok/eval_18cls/gpu1_id0/，24 类结果在 exps/hok/eval_24cls/gpu1_id0/。
- log.json 记录各 tIoU 阈值的 mAP 和平均值，result_detection.json 保存每个视频的预测区间和分数。
- 18 类发布权重在这 111 段视频上的历史平均 mAP 为 49.79%。24 类发布权重按之前的候选对比选出，完整 111 段视频的区间 mAP 待用上述命令计算。

## 4. 导出预测并生成可视化

以下用 18 类权重对验证集中的 kpl_002_part1 做推理，导出预测 JSON，再生成这个视频的 ASS 字幕。运行前沿用上节设置的权重变量。需要导出整个验证集时，省略导出命令的 --videos 参数。

~~~bash
python tools/export_detections.py --checkpoint "$WEIGHTS18" --gpu 0 \
  --videos kpl_002_part1 --output exps/hok/demo_18cls/predictions.json

python tools/visualize_detections.py \
  --json exps/hok/demo_18cls/predictions.json \
  --gt data/hok/hok_18_merged/annotations/hok_18_merged.json \
  --videos kpl_002_part1 --output-dir exps/hok/demo_18cls
~~~

查看 24 类时，使用 WEIGHTS24，把输出目录改为 demo_24cls，并给 --gt 传入 data/hok/hok_24_merged/annotations/hok_24_merged.json。烧录 MP4 时加入 --burn，并安装支持 libass 和 libx264 的 FFmpeg 以及 Noto Sans SC 字体。高清旧视频按第 1 节放好原片，再加 --hd。

## 5. 需要重新训练时

按第 1 节把初始化权重解压到 pretrained/ 后，运行下面的两卡训练示例。训练 24 类时换成 configs/adatad/hok/hok_24cls.py，并指定一个新的输出目录。

~~~bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 tools/train.py \
  configs/adatad/hok/hok_18cls.py \
  --cfg-options work_dir=exps/hok/retrain_18cls
~~~

24 类配置沿用发布权重的原始训练集。两类模型的评测仍使用混合视角验证集，复训时选出的最佳轮次可能和历史发布权重不同。
