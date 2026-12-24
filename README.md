# 多模态机器学习课程作业

本仓库收录两次作业的源代码、实验报告和实测结果。**报告和结果可直接在线查看，复核作业一清单与运行作业二测试均无需下载模型。**

| 作业 | 实验报告 | 主要结果 | 代码与复现 |
| --- | --- | --- | --- |
| 一　基于 CLIP 的噪声标签检测 | [PDF 预览](assignment1/report.pdf) / [Word 下载](assignment1/report.docx) | [50 条修正标签 JSON](assignment1/results/noisy_labels.json) / [CSV](assignment1/results/noisy_labels.csv) | [作业一目录](assignment1/) |
| 二　本地 AI 智能文献与图像管理助手 | [PDF 预览](assignment2/report.pdf) / [Word 下载](assignment2/report.docx) | [检索与归档结果](assignment2/results/) / [运行截图](assignment2/docs/) | [作业二目录](assignment2/) |

## 作业一　从 441 张图片中定位 50 张错标图片

使用 CLIP ViT-B/32 将图像与 97 个候选类别投影到同一空间。将最高相似度减去原标签相似度，按差值降序排列。模型首选与原标注不同的图片有 56 张。根据题目给定的错标数量，复核并修正其中 50 张，共涉及 44 个目标类别。

| 排名 | 最高相似度与原标注的差值 | 处理 |
| --- | ---: | --- |
| 第 50 名 | 0.128635 | 采用模型首选类别 |
| 第 51 名 | 0.015318 | 保留原标注 |

[四组对照实验](assignment1/ablation/ablation_summary.csv)改变了图像视图和提示模板数量，均得到相同的 50 个文件名和修正类别。该结果反映名单的稳定性，不能代替独立真值评估。完整英文标签见 [JSON 清单](assignment1/results/noisy_labels.json)，全部预测见 [441 张图片评分表](assignment1/results/all_scores.csv)。

## 作业二　用中文检索论文、归档 PDF 和查找图片

- **文献检索**使用 multilingual-e5-small 对文献片段与问题编码。在 50 篇论文、1,672 页正文中查询 8 个调试样例，结合最高段落分与全文平均分后，首位命中从 4/8 提升到 6/8，前三位命中 7/8。[排序对比](assignment2/results/ranking_comparison.csv)
- **主题归档**支持单篇处理、批量预览和实际移动。6 份测试副本的目标路径与预览一致。跨主题论文建议先复核分类，例如 CLIP 在本次测试中归入了 CV。[批量归档记录](assignment2/results/organize_papers.json)
- **以文搜图**使用 CLIP 视觉编码器和多语言文本编码器，在 SQLite 存储向量。128 张图片中有 126 张能匹配同名标注，31 个中文类别的平均前五精确率为 40.6%。[逐类结果](assignment2/results/image_metrics.csv)

查询“Transformer 的核心架构是什么？”时，系统定位到《Attention Is All You Need》第 1 页，并显示支持原句。更多图像检索与分类截图见[作业二运行演示](assignment2/README.md#运行演示)。

![检索问句、命中论文、页码和原文](assignment2/docs/papers.png)

## 运行与复核

推荐 Python 3.10。下列命令均从仓库根目录执行。仓库保留两次作业的独立依赖文件，也可用根目录的 `requirements.txt` 安装全部依赖。

```bash
git clone https://github.com/GS1106/local-multimodal-assistant.git
cd local-multimodal-assistant
python -m venv .venv
```

在 Windows PowerShell 中运行 `.\.venv\Scripts\Activate.ps1`，在 macOS 或 Linux 中运行 `source .venv/bin/activate`。也可直接使用已有的独立 Python 环境。

### 复核清单与测试接口

```bash
# 作业一只需 Python 标准库，使用已有预测重新导出 50 条记录
python assignment1/finalize.py

# 安装依赖后，检查作业二的命令及 8 项离线测试
python -m pip install -r requirements.txt
python main.py --help
python -m unittest discover -s assignment2/tests -v
```

### 从原始数据运行

**作业一**将课程提供的 `experiment_1_infos.json` 和 `Experiment1_Image.zip` 放在 `assignment1/data/` 中，保留原始压缩包。重新推理会更新预测文件。参数、对照实验和 HTML 报告生成方法见[作业一说明](assignment1/README.md)。

```bash
python assignment1/detect.py
python assignment1/finalize.py
```

**作业二**的六个命令在根目录直接可用。请把示例路径替换为实际的 PDF、图片和待整理副本路径。首次使用时程序按需下载固定版本模型，模型就绪后可离线使用。

```bash
python main.py index_papers "data/papers"
python main.py index_images "data/images"
python main.py search_paper "Transformer 的核心架构是什么？" -k 3
python main.py search_image "一架飞机" --html output/images.html
python main.py add_paper "data/inbox/new.pdf" --topics "CV,NLP,RL" --dry-run
python main.py organize_papers "data/inbox" --topics "CV,NLP,RL,Robotics,Multimodal" --dry-run
```

最后两条命令只预览分类。确认目标目录后，去掉 `--dry-run` 即可实际移动文件。使用 `--files-only` 可只返回检索路径。参数与模型配置见[作业二说明](assignment2/README.md)。

公开版保留实验报告中的示例图和运行截图，完整数据集、模型权重、个人信息和本机索引均未打包。
