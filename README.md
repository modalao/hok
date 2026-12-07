# OpenTAD 王者荣耀视频事件检测

本项目输入王者荣耀比赛视频，输出事件类别、起止时间和置信度。**18 类模型**检测野怪击杀与团战。**24 类模型**另外检测上、中、下三路的线优和线劣。

## 1. 获取代码、模型和数据

从 GitHub 克隆项目。把下面的示例地址换成交接人提供的仓库地址。代码、标注 JSON、类别表和视频索引会一起从 GitHub 下载。运行现有模型还需要从网盘下载模型包和视频包。

~~~bash
git clone https://github.com/your-account/your-repo.git OpenTAD
cd OpenTAD
~~~

### 第一步：把下载包放到 hok-downloads/ 目录

在克隆后的 OpenTAD 根目录执行 mkdir -p ../hok-downloads，然后在浏览器里把网盘文件保存到这个新目录。hok-downloads/ 和 OpenTAD/ 是并排的两个目录。

~~~text
你的工作目录/
├── OpenTAD/                       ← 从 GitHub 克隆的项目
└── hok-downloads/                 ← 下载的压缩包和校验文件
    ├── HOK_发布模型.tar             ← 必需，两个模型权重
    ├── HOK_训练视频.tar             ← 必需，处理好的视频
    ├── SHA256SUMS.txt              ← 建议下载，用于校验
    ├── HOK_训练初始化.tar           ← 复训时下载
    └── HOK_原始输入.tar             ← 需要原片时下载
~~~

### 第二步：把包解压到 OpenTAD/ 根目录

在有 README.md 和 tools/ 的 OpenTAD 根目录运行以下命令。若压缩包存到了别处，把 ASSETS 那一行换成实际的下载目录绝对路径。

~~~bash
PROJECT_ROOT="$PWD"
ASSETS="$PROJECT_ROOT/../hok-downloads"

if [ -f "$ASSETS/SHA256SUMS.txt" ]; then
  (cd "$ASSETS" && sha256sum --ignore-missing -c SHA256SUMS.txt)
fi

tar -xf "$ASSETS/HOK_发布模型.tar" -C "$PROJECT_ROOT"
tar -xf "$ASSETS/HOK_训练视频.tar" -C "$PROJECT_ROOT"
~~~

每个包已包含所需的目录层级，以上命令会直接把文件解压到正确的位置。

| 下载包 | 解压目标 | 解压后的文件位置 |
| --- | --- | --- |
| HOK_发布模型.tar | OpenTAD/ | exps/hok/ 下的两个实验目录，分别包含 71_best.pth 和 81_best.pth |
| HOK_训练视频.tar | OpenTAD/ | data/hok/videos/ 下的 369 段 MP4 |
| HOK_训练初始化.tar | OpenTAD/ | pretrained/ 下的 VideoMAE K400 初始化权重 |
| HOK_原始输入.tar | OpenTAD/ | kpl_original_video.zip 和 kpl_new_video/videos_224.zip |
| SHA256SUMS.txt | 保存于 hok-downloads/ | 和下载包放在一起，供校验命令读取 |

### 可选：解压训练初始化包

从头复训时，把 HOK_训练初始化.tar 下载到 hok-downloads/。在 OpenTAD 根目录沿用上面的 PROJECT_ROOT 和 ASSETS 执行：

~~~bash
tar -xf "$ASSETS/HOK_训练初始化.tar" -C "$PROJECT_ROOT"
~~~

解压后，训练配置会从下面的路径读取初始化权重：

~~~text
OpenTAD/
└── pretrained/
    └── vit-base-p16_videomae-k400-pre_16x4x1_kinetics-400_20221013-860a3cd3.pth
~~~

### 可选：解压原始输入包

把 HOK_原始输入.tar 下载到 hok-downloads/，然后在 OpenTAD 根目录执行：

~~~bash
tar -xf "$ASSETS/HOK_原始输入.tar" -C "$PROJECT_ROOT"
~~~

这一层解压会得到两个 ZIP：

~~~text
OpenTAD/
├── kpl_original_video.zip         ← 旧比赛原片和标注
└── kpl_new_video/
    └── videos_224.zip             ← 新增 247 段处理后的视频
~~~

- 要做旧比赛的高清可视化，再把 kpl_original_video.zip 解压进 OpenTAD/kpl_original_video/，让 --hd 找到里面的比赛子目录。
- 要重新合并新增数据，把 videos_224.zip 保持在 OpenTAD/kpl_new_video/。合并脚本会从该位置直接读取 ZIP，并将视频写入 data/hok/videos/。

~~~bash
mkdir -p "$PROJECT_ROOT/kpl_original_video"
unzip "$PROJECT_ROOT/kpl_original_video.zip" -d "$PROJECT_ROOT/kpl_original_video"
~~~

### 第三步：检查模型和视频的位置

模型包和视频包解压后，检查下面的路径。标注 JSON 和类别表在克隆时已放到 data/hok/，新增视频索引在 kpl_new_video/。

~~~text
OpenTAD/
├── configs/adatad/hok/
│   ├── hok_18cls.py
│   └── hok_24cls.py
├── data/hok/
│   ├── hok_18_merged/annotations/hok_18_merged.json  ← GitHub 已提供
│   ├── hok_24_merged/annotations/hok_24_merged.json  ← GitHub 已提供
│   └── videos/kpl_002_part1.mp4                     ← 解压视频包后出现
├── kpl_new_video/hok_18_247_video_mapping.json      ← GitHub 已提供
└── exps/hok/
    ├── adatad_18cls_merged247_videomae_b_768x1_224_adapter/gpu2_id0/checkpoint/71_best.pth
    └── adatad_24cls_first_person_videomae_b_768x1_224_adapter/gpu2_id0/checkpoint/81_best.pth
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

查看 24 类时，使用 WEIGHTS24，把输出目录改为 demo_24cls，并给 --gt 传入 data/hok/hok_24_merged/annotations/hok_24_merged.json。烧录 MP4 时加入 --burn，并安装支持 libass 和 libx264 的 FFmpeg 以及 Noto Sans SC 字体。高清旧视频按上面的「可选：解压原始输入包」准备原片，再加 --hd。

## 5. 需要重新训练时

按上面的「可选：解压训练初始化包」准备权重后，运行下面的两卡训练示例。训练 24 类时换成 configs/adatad/hok/hok_24cls.py，并指定一个新的输出目录。

~~~bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 tools/train.py \
  configs/adatad/hok/hok_18cls.py \
  --cfg-options work_dir=exps/hok/retrain_18cls
~~~

24 类配置沿用发布权重的原始训练集。两类模型的评测仍使用混合视角验证集，复训时选出的最佳轮次可能和历史发布权重不同。
