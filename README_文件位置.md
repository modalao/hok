# 项目文件位置与发布清单

这份说明供项目维护者查找本机文件。接手人的操作步骤见 [README.md](README.md)。

## 1. 先找哪个目录

| 本机目录 | 现在放什么 |
| --- | --- |
| OpenTAD/ | 当前项目。源码、配置、标注和索引用于提交 GitHub，本地还保留了日常运行所需的视频和两个发布权重。 |
| ../OpenTAD_HOK_网盘文件/ | 已经打好的网盘归档及 SHA-256 清单。需要上传模型或数据时从这里拿。 |
| ../OpenTAD_整理备份_20261207/ | 第一次整理时移出的 THUMOS、VideoMamba、其他无关实验，以及旧交接副本。 |
| ../OpenTAD_模型筛选备份_20261207/OpenTAD/ | 第二次整理时移出的旧 HOK 配置、额外模型、训练日志、独立点模型和历史评测。 |
| ../OpenTAD_模型筛选备份_20261207/OpenTAD_HOK_网盘文件/ | 已归档的旧版多模型网盘包。 |

历史第一视角说明在模型筛选备份的 OpenTAD/docs/hok_first_person.md。历史训练对比在同一备份的 OpenTAD/README_HOK.md 和 OpenTAD/exps/analysis/。当前运行入口以项目根目录的 README 为准。

## 2. 两个发布模型和它们对应的文件

以下路径都从当前 OpenTAD 根目录算起。

| 项目 | 18 类 | 24 类 |
| --- | --- | --- |
| 运行配置 | [hok_18cls.py](configs/adatad/hok/hok_18cls.py) | [hok_24cls.py](configs/adatad/hok/hok_24cls.py) |
| 最佳权重 | exps/hok/adatad_18cls_merged247_videomae_b_768x1_224_adapter/gpu2_id0/checkpoint/71_best.pth | exps/hok/adatad_24cls_first_person_videomae_b_768x1_224_adapter/gpu2_id0/checkpoint/81_best.pth |
| 历史训练标注 | data/hok/hok_18_merged/annotations/hok_18_merged.json | data/hok/hok_24_first_person/annotations/hok_24_first_person.json |
| 当前评测标注 | data/hok/hok_18_merged/annotations/hok_18_merged.json | data/hok/hok_24_merged/annotations/hok_24_merged.json |
| 新评测输出目录 | exps/hok/eval_18cls/gpu1_id0/ | exps/hok/eval_24cls/gpu1_id0/ |

历史训练的 log.json 和当时的配置副本在各自权重目录的上一级 gpu2_id0/。两个发布模型共用 data/hok/videos/ 中的 MP4。两者当前评测均采用 111 段混合视角验证视频。24 类权重所在目录的 first_person 记录训练数据来源。

## 3. 其他文件放在哪里

| 路径 | 内容 |
| --- | --- |
| configs/_base_/、configs/adatad/thumos/ | 两套 HOK 配置继承的通用视频处理、模型结构、训练参数和数据格式配置。 |
| opentad/datasets/、opentad/models/ | 视频读取、时序特征提取、动作区间预测和后处理。 |
| opentad/cores/、opentad/evaluations/、opentad/utils/ | 训练和评测循环、mAP、日志、EMA 与 checkpoint 管理。 |
| tools/、vistal/、tests/ | 数据准备、训练、评测、导出、字幕和回归测试。 |
| data/hok/hok_*/annotations/ | 六套标注及其类别表，包含旧版、合并版和第一视角历史版本。 |
| data/hok/videos/、data/hok/video_manifest.json | 369 段处理后 MP4 和旧视频映射表。 |
| kpl_new_video/ | 新增 247 段视频的原始交付标注、视角映射、统计和处理后视频 ZIP。 |
| kpl_original_video/、kpl_original_video.zip | 旧比赛原片、224 处理版和人工文本标注。前者是已解压的目录，后者用于传输。 |
| pretrained/ | 用于复训的 VideoMAE K400 初始化权重。 |
| fonts/ | 本机可视化使用的 Noto Sans SC 中文字体。 |
| exps/hok/ | 两个发布权重、原训练记录，以及以后运行生成的预测、评测日志和字幕样例。 |

## 4. 上传时怎么选

**GitHub** 上传源码、配置、测试、依赖、说明，以及 data/hok/ 下的标注、类别表、视频索引和审计报告、kpl_new_video/ 下的 JSON。视频、权重、压缩包、实验输出、原始素材、字体和构建产物由 .gitignore 排除。

**网盘** 从 ../OpenTAD_HOK_网盘文件/ 上传以下两个包。对方克隆 GitHub 仓库后，解压这两个包即可复评。

| 网盘文件 | 内容 |
| --- | --- |
| HOK_发布模型.tar | 18 类 71_best.pth 和 24 类 81_best.pth。 |
| HOK_训练视频.tar | 供模型读取的 369 段视频。 |

有复训需求时加发 HOK_训练初始化.tar，有原始素材追溯或高清展示需求时加发 HOK_原始输入.tar。把 SHA256SUMS.txt 一并分享。确定网盘访问范围后，将下载链接补到对外 README 的获取文件一节。

## 5. GitHub 提交命令

在 GitHub 创建空仓库。从当前 OpenTAD 根目录执行以下命令，检查待提交列表里是否有误加入的视频、权重或归档，再提交并推送。

~~~bash
git status --short
git add -A
git diff --cached --name-only --diff-filter=ACM
git commit -m "整理王者荣耀 18 类和 24 类模型"
git remote add github git@github.com:你的账号/你的仓库.git
git push -u github HEAD:main
~~~

如果希望 GitHub 仓库只带本次整理后的源码历史，先完成上面的本地提交，再在新目录导出并创建首次提交：

~~~bash
mkdir ../OpenTAD-HOK-publish
git archive HEAD | tar -x -C ../OpenTAD-HOK-publish
cd ../OpenTAD-HOK-publish
git init -b main
git add -A
git commit -m "发布王者荣耀 18 类和 24 类模型"
git remote add origin git@github.com:你的账号/你的仓库.git
git push -u origin main
~~~
