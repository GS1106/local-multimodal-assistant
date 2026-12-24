# 作业二　本地 AI 智能文献与图像管理助手

[PDF 报告](report.pdf)　[Word 报告](report.docx)　[实测结果](results/)　[返回两份作业总览](../README.md)

在本机用中文或英文搜索 PDF 和图片。输入“Transformer 的核心架构是什么？”，程序会列出论文路径、命中页码和原文。输入“一架飞机”，程序会从图片库返回最相关的照片。为一批 PDF 指定候选主题后，还可以先预览，再按主题归档。

目录中的 `main.py` 和仓库根目录的 `main.py` 支持相同的六个命令。模型首次使用时下载，此后的推理、SQLite 索引和 HTML 预览都能离线运行，无需 API Key。程序不上传资料。仓库包含代码、测试与演示截图，使用者自备 PDF 和图片。

## 安装与快速验证

推荐 Python 3.10 或 3.11、8 GB 以上内存。CPU 可运行，检测到 CUDA 时默认使用显卡。留出至少 3 GB 空间存放模型，另需为 Python 依赖和索引预留空间。

```bash
git clone https://github.com/GS1106/local-multimodal-assistant.git
cd local-multimodal-assistant/assignment2
python -m venv .venv
```

在 Windows PowerShell 中运行 `.\.venv\Scripts\Activate.ps1`，在 macOS 或 Linux 中运行 `source .venv/bin/activate`。若已使用独立的 Conda 环境，可跳过创建及激活 venv 的步骤。

```bash
python -m pip install -r requirements.txt
python main.py --help
python -m unittest discover -s tests -v
```

自动化测试会在临时目录生成 PDF 和图片，并注入固定向量来测试六个命令、缓存、路径更新和异常处理。无需下载模型。下面的指令使用真实模型。若需 GPU 加速，可先安装与硬件匹配的 PyTorch 2.6 或更新的 2.x 版本。

## 六个评测命令

先把 PDF 放入 `data/papers`，把图片放入 `data/images`。目录名可以替换为任意本地路径，带空格的路径需加引号。分类示例使用 `data/inbox` 下的**副本**。

| 命令 | 功能 | 输出 |
| --- | --- | --- |
| `index_papers` | 递归读取 PDF，按页切分文本 | 文件名、标题、页数及索引状态 |
| `index_images` | 递归读取 JPG、PNG、WebP、BMP、GIF、TIFF 等 | 图片路径及索引状态 |
| `search_paper` | 以问题匹配论文，按文件去重 | 路径、标题、页码、原文及排序分 |
| `search_image` | 以文本匹配本地图片 | 文件路径与图文余弦相似度 |
| `add_paper` | 将一篇论文移入主题子目录 | 原路径、目标路径、主题与得分 |
| `organize_papers` | 扫描整个目录并按指定主题归档 | 分类清单、状态与失败原因 |

### 1. 建库与检索

```bash
python main.py index_papers "data/papers"
python main.py index_images "data/images"
python main.py search_paper "Transformer 的核心架构是什么？" -k 3 --html output/papers.html
python main.py search_paper "How does residual learning help deep networks?" --files-only
python main.py search_image "一架飞机" --top-k 5 --html output/images.html
python main.py search_image "海边的日落" --json
```

重复索引会复用路径、大小、修改时间和模型版本相符的记录。删除或改动文件后，请重新执行对应的索引命令。搜索会跳过丢失或已更改的文件。扫描版 PDF 需要先做 OCR。检索返回最接近的内容，库中没有对应主题时也可能返回弱相关结果。

### 2. 分类预览与实际归档

```bash
python main.py add_paper "data/inbox/new.pdf" --topics "CV,NLP,RL" --dry-run
python main.py add_paper "data/inbox/new.pdf" --topics "CV,NLP,RL"
python main.py organize_papers "data/inbox" --topics "CV,NLP,RL,Robotics,Multimodal" --dry-run
python main.py organize_papers "data/inbox" --topics "CV,NLP,RL,Robotics,Multimodal" --html output/organize.html
python main.py index_papers "data/inbox"
```

去掉 `--dry-run` 后会实际移动文件。单篇默认以所在目录为根，批量以传入目录为根。已在目标目录的文件保持原位，重名自动追加 ` (2)` 等序号。已有索引随移动同步更新。新论文归档后再运行 `index_papers` 即可纳入检索。

可用自定义中英文主题，也可使用 CV、NLP、LLM、RL、Robotics、Multimodal、Generative 等内置主题。每篇只选一个最高分主题，建议先预览跨学科论文。

### 3. 参数与存储

- `--top-k N` 或 `-k N` 控制检索条数，默认 5。`--files-only` 只输出路径，配合 `--json` 可得到字符串数组。
- 所有子命令均支持 `--json`、`--html 文件.html`、`--device auto|cpu|cuda` 和 `--home 目录`。参数放在子命令后。
- 默认目录为仓库下的 `.library`。可用环境变量 `LIBRARY_AI_HOME` 指定统一存储目录，`--home` 优先。建库、分类与检索应使用同一目录。
- 首次使用相关能力时，从 Hugging Face 下载固定版本的模型到 `models/`，并校验权重的 SHA-256。离线运行前可从已联网机器复制该目录。`library.sqlite3` 保存绝对路径，资料换位置后需重新索引。
- 退出码 0 表示成功，1 表示部分文件处理失败，2 表示参数或运行错误。HTML 结果页嵌入缩略图和文本片段，分享前请自行检查内容。

## 运行演示

下图是实际命令生成的离线 HTML 结果页截图。原始论文来自 arXiv，图片来自 [COCO128](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip)。

### 文献检索

以中文提问时，[Attention Is All You Need](https://arxiv.org/abs/1706.03762) 排在首位。第 1 页的命中句明确说明 Transformer 使用注意力机制，读者可以直接打开对应 PDF 核对。

![中文问题匹配英文论文，显示页码、文件和原文](docs/papers.png)

本次导入 50 篇论文，共 1,672 页、5,687 个文本片段。在相同的 8 个问题上，按最高段落分排序时首位命中 4 次，加入全文平均分后首位命中 6 次。两种方法都在 7 个问题的前三位找到了目标。残差网络与 PPO 两题从第 2 位升至第 1 位，变分自编码器原论文从第 7 位升至第 5 位，仍未进入前三。

可使用 `python evaluate_papers.py --output paper_metrics.csv` 比较两种排序。脚本预设 8 个中文问题和对应论文的 arXiv 编号。建库时请在 PDF 文件名中保留编号，例如 `11_1706.03762.pdf`，其余编号见 `evaluate_papers.py`。编号仅用于核对排名，检索模型只读取问题及论文内容。这组题也用于调试排序，结果仅用于功能验证。

### 以文搜图

在 128 张图片中查询“一架飞机”，前五张均出现飞机。若要复核整体效果，索引解压后的 `coco128/images/train2017`，保留原始压缩包，再运行以下命令。

```bash
python evaluate_images.py "coco128.zip" --output metrics.csv
```

按文件名配对后有 126 张图片具备同名标注。评测从中选择正例至少 5 张的 31 类，每类使用“一张包含〈类别〉的照片”查询。实测首位命中 14/31，前五项命中 63/155，平均 P@5 为 40.6%。飞机、狗、披萨各命中 5/5，手提包和飞盘均为 0/5。这个指标衡量指定类别能否在返回图中找到，不能直接反映复杂场景描述的匹配质量。

![输入一架飞机后返回的五张照片及相似度](docs/images.jpg)

### 单篇与批量归档

单篇 BERT 进入 NLP 目录。批量测试使用六份 PDF 副本，预览后执行归档，再次运行未发生重复移动。CLIP 论文进入了 CV，若按图文联合建模划分则更适合 Multimodal，说明候选主题相近时需要人工复核。

![BERT 单篇分类结果](docs/single.png)

![六篇论文的目标目录和移动结果](docs/organize.png)

## 技术实现

| 环节 | 选型与方法 |
| --- | --- |
| PDF 提取 | PyMuPDF 保留物理页码，优先读取元数据标题，缺失时利用首页大字号文本。按页生成有重叠的文本片段。 |
| 文献检索 | [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) 将查询和文本编码为 384 维单位向量。以余弦分为基础，加入英文术语匹配、首页加分和数字密集段落降权。论文排序分为 60% 最高段落分与 40% 全文平均段落分之和，支持句取自最高分段落所在页。 |
| 主题分类 | 取前两页的标题和摘要，与候选主题描述匹配。综合分为 0.93 × 语义余弦值 + 0.07 × 主题词覆盖分。 |
| 图文检索 | [CLIP ViT-B/32 视觉编码器](https://huggingface.co/openai/clip-vit-base-patch32) 与[多语言文本编码器](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1) 输出对齐的 512 维单位向量，按点积排序。 |
| 持久化 | SQLite 存文件信息、片段及 float32 向量。NumPy 分批计算精确相似度，无需启动服务。 |

`library_ai/encoders.py` 封装模型，`documents.py` 负责文件读取，`storage.py` 管理索引，`retrieval.py` 实现检索，`organize.py` 完成归档，`preview.py` 输出离线页面。替换模型时实现 `text`、`image_query` 和 `images` 三个接口，分别返回按行归一化的 NumPy 矩阵，并更新 `storage.VERSIONS` 后重建相应索引。
