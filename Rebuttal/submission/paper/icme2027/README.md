# How Many Rounds of Validation Feedback Does Training Data Selection Need?

**选择训练数据需要几轮验证反馈？** 本文从一个具体的选择出发。前 15 个分类器的验证结果已知，还有 10 次训练机会。如果等下一个结果再决定后面的组合，最终会留下不同的模型吗？

中文版第 1 页对比同等预算下两种不同的决策，第 2 页图 2 演示验证损失如何改变下一次选择，第 6 页列出站点 171 的两条完整追加名单。英文版图 1、图 2 和表 2 分别给出核心对照、单次更新和跨预算结果。

本目录是一份独立的 ICME 常规论文工作稿。英文稿用于作者审阅，中文稿便于内部讨论。两份稿件共用数值表、矢量图和引文库。尚未向任何会议提交。

## 文件入口

| 文件 | 用途 |
| --- | --- |
| [英文匿名 PDF](one_round_image_source_selection.pdf) | 六页 US Letter，含五张图、六张表和 18 条参考文献 |
| [英文主文件](one_round_image_source_selection.tex) | 编辑正文、公式、图注和表头 |
| [英文 LaTeX 压缩包](one_round_image_source_selection_latex.zip) | 仅含排版所需的 16 个文件。可在标准 TeX Live 环境用 pdfLaTeX 和 BibTeX 编译 |
| [中文阅读稿](one_round_image_source_selection_zh.pdf) | 八页 A4 单栏，另列站点 171 两种策略的逐项选择记录 |
| [中文主文件](one_round_image_source_selection_zh.tex) | 用 XeLaTeX 编译 |
| [参考文献](references.bib) | 原始条目保留核查链接，正文按 IEEE 数字顺序引用 |
| [分析代码](analysis/) | 数据提取、选型重放、图表重绘和交付前检查 |

## 如何核对实验

- 主方法一次性选择后 10 个组合，变量名为 `batch25`。对照 `init_mmd25` 使用相同的首批 15 个组合。`sequential25` 每训练一个组合就更新一次。三种方法都在 25 个实际训练过的分类器中按实测验证损失选型。
- 每个配置的 `full455` 代表验证损失最低的模型。留出集只用于评估已选定的模型。离线评估共享完整候选库，独立计时执行各自策略实际请求的拟合。
- 相机站 143、171、320 等权平均，66 为单列试点。四站第二批排序中，穷举验证最优组合的位置依次为 5、10、1、28。前三站留出损失的平均降幅为 0.011439，正确预测数从 65/144 增至 66/144。
- 图 1 固定总预算为 25 次。DomainNet 的 48 个配置来自六个目标域，部分图像在多个配置间复用。同一份反馈排名决定 0、1、10 个名额，其余用 MMD 补齐，分别命中 15、25、37 次。让反馈决定全部十个名额，分 1、2、5、10 轮更新，分别命中 37、40、38、39 次。中间设置只重放已有的验证损失。
- 图 3 的累计曲线随追加训练增加总预算。首批 15 次已命中 8 个，增加 1 次后累计 21 个，增加 10 次后累计 37 个。与图 1 只让反馈决定一个名额、另补九个的 25 次命中区分开。
- 表 2 比较 20、25、50、100 次拟合下试过的组合与最终保留的模型。预算为 25 时，一轮和逐次更新在 43 个配置中尝试了不同的组合，在 41 个配置中选中了同一模型。其中 32 个共同选择来自追加训练。
- 命中指找到穷举验证损失最低的组合。泛化表现单独看留出集。相对共享首批 MMD，一轮反馈的 DomainNet 平均 Brier 损失从 0.919671 降至 0.916088，平均负对数似然从 3.922 升至 3.948。
- 编号重排、去掉杠杆项和两两交互分析都使用现有验证记录。512 次重排没有产生新目标域或额外测试样本。配对变量诊断的每一折用了 364 个候选，不属于 25 次预算方法。
- 岭回归在 6 个域和 5 个维度上比较三组设置。调参组每个组合拟合 3 次，选 25 个组合需要 75 次拟合。

## 编译和复核

在本目录下执行。仅编译正文时直接使用已生成的表格和矢量图，无需额外安装科学计算包。

```sh
python3 build.py
python3 build.py --zh
```

排版依赖标准 TeX Live、latexmk、BibTeX、booktabs、cite、comment、lineno 和 etoolbox。中文另需 ctex、XeLaTeX、Fandol 和 TeX Gyre 字体。本机精简 TeX 环境缺少的三个宏包放在忽略目录 `.local-tex/`，构建脚本只在本项目中加载。源文件压缩包使用标准 TeX 环境提供的宏包。英文稿参考文献位于第六页右栏，增删正文后请一并检查分栏和页数。

复核与重绘使用 Python 3.12、NumPy、Matplotlib 和 PyMuPDF。记录的构建版本见 [analysis/requirements.txt](analysis/requirements.txt)。以下命令使用压缩的数值快照，不重新训练分类器。

```sh
python3 -B analysis/replay.py
python3 -B analysis/figures.py
python3 build.py
python3 build.py --zh
python3 -B analysis/package.py
python3 -B analysis/verify.py
```

`analysis/extract.py` 是从原始归档重新提取数值快照的可选步骤。运行前应具备下面三个目录。脚本会先复核已有决策锁、结果表哈希、预算及验证选择，再重建 `analysis/measurements.json.gz`。本稿的快照校验值固定在 `analysis/replay.py`，归档变更后须先审阅差异。

| 原始归档（相对本目录） | 对应材料 |
| --- | --- |
| `../../../iwildcam_20261201/results/` | 相机站清单、预先划分、查询轨迹、最终结果和计时 |
| `../../../runs/fresh-20261117/` | DomainNet、Optdigits、岭回归、独立计时和原始手写数字样本 |
| `../../../runs/linear-bai-20261117/` | 共享选型依据的 D 设计及固定预算 LinGapE 对照 |

## 稿件说明

按 [ICME 2027 初稿指南](https://2027.ieeeicme.org/authors/initial-author-instructions) 使用 [IEEE SPS 双栏模板](https://www.overleaf.com/latex/templates/ieee-signal-processing-society-conference-and-workshop-template/xdqvgfmfghwj) 的 10 pt 双匿名模式。样式文件取自[公开模板副本](https://github.com/LinkDry/Robust-Multimodal-Semantic/commit/1bb5ab24f4e7860ffa8505a0345096778fba0a69)。用官方样例源码重编后，三页样例的 1,976 个词及其坐标与官方样例 PDF 一致，坐标核对至 0.1 pt。仅主文件把作者占位文字设为 Anonymous ICME Submission，未改样式文件。

英文第六页保留了匿名的 AI 使用说明。作者应在正式上传前核对 [IEEE 相关说明](https://open.ieee.org/author-guidelines-for-artificial-intelligence-ai-generated-text/)、文稿内容、投稿系统要求以及是否仍有重叠稿件在审。中文稿、内部分析记录和本说明未放入英文源码压缩包。
