# 作业一 · 用 CLIP 检测错标图片

[PDF 报告](report.pdf)　[Word 报告](report.docx)　[50 张错标图片清单（JSON）](results/noisy_labels.json)　[同一清单（CSV）](results/noisy_labels.csv)　[全部图片评分](results/all_scores.csv)　[返回总览](../README.md)

课程数据包含 441 张图片、97 个候选类别，已知有 50 张图片标注错误。CLIP 的首选类别与原标注不一致的有 56 张。按图文相似度差值排序并复核后，修正前 50 张，涉及 44 个不同的修正类别。其余 6 张保留原标注。

两份清单均按原标注文件的顺序排列，`filename` 是图片文件名，`true_label` 是原词表中的完整英文类别。部分名称包含逗号，读取 CSV 时请使用标准 CSV 解析器。

## 离线复核

在仓库根目录执行下列命令。第二条命令只用 Python 标准库，读取已保存的预测和复核记录，重新生成 `results/noisy_labels.json`、`results/noisy_labels.csv`、`results/all_scores.csv` 和 `results/summary.json`。无需原始图片、模型或网络。

```bash
cd assignment1
python finalize.py
```

## 从原图复现

以下命令在 `assignment1` 目录执行。实测环境为 Python 3.10.21、PyTorch 2.7.1、Transformers 4.53.3。建议在独立虚拟环境中安装依赖。

1. 将课程提供的 `experiment_1_infos.json` 和 `Experiment1_Image.zip` 原样放入 `data/`，无需解压。标注字段为 `filename` 与 `annotation_cls`。
2. 运行以下命令。初次推理会从 [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268) 下载固定版本模型并校验权重，已有完整模型时也可用环境变量 `CLIP_MODEL_DIR` 指定其目录。

```bash
python -m pip install -r requirements.txt
python detect.py
python finalize.py
python make_report.py
python ablation/ablation.py
```

`detect.py` 优先使用 CUDA，也可加 `--device cpu`。原始文件放在其他目录时，给 `detect.py`、`make_report.py` 和 `ablation/ablation.py` 各自传入 `--data "目录路径"`。完整推理会更新 `results/` 中的预测和矩阵，建议在仓库副本中复现。不同硬件上的浮点数可能略有差异。

## 判定方法

1. 用 8 个英文提示模板描述每个候选类别。归一化各条提示的文本向量，按类别求平均并再次归一化。
2. 对每张图片分别计算中心裁剪视图和全幅缩放视图的特征。归一化后取平均，再将结果归一化。
3. 计算图像与 97 个类别的余弦相似度。用最高相似度减去原标注相似度，得到差值 `gap`。按差值从大到小选取课程指定数量的 50 张，采用对应的模型首选类别。
4. 对比边界样本。第 50 名的差值为 0.128635，第 51 名为 0.015318。文件名前缀只用于事后分组核对，未参与模型推理和排序。该核对衡量数据内部一致性，不能据此推算真实准确率。

## 对照实验

在相同模型和图片上，仅改变图像视图与提示模板数量。四种配置选出的前 50 个文件及修正类别都与提交清单一致。下表中的分歧数指模型首选类别与原标签不同的图片数量。

| 图像视图 | 提示数 | 分歧数 | 第 50 名差值 | 第 51 名差值 |
| --- | ---: | ---: | ---: | ---: |
| 中心裁剪 | 1 | 58 | 0.129023 | 0.020141 |
| 中心裁剪 | 8 | 57 | 0.132347 | 0.017945 |
| 中心裁剪与全幅缩放 | 1 | 55 | 0.125423 | 0.017482 |
| 中心裁剪与全幅缩放 | 8 | 56 | 0.128635 | 0.015318 |

## 文件说明

| 文件 | 内容 |
| --- | --- |
| [detect.py](detect.py) | 校验输入、编码图文特征并计算候选排名 |
| [finalize.py](finalize.py) | 导出两列修正清单，核对各组标注并记录统计 |
| [make_report.py](make_report.py) | 使用原图生成可检索的离线 `results/report.html`，可点击缩略图查看样本 |
| [review.csv](review.csv) | 代表性样本的复核观察，仅供解释 |
| [results/clip_predictions.csv](results/clip_predictions.csv) | 全部 441 张图片的前三个候选、原类别排名和相似度差值 |
| [results/similarities.npz](results/similarities.npz) | 441 × 97 余弦相似度矩阵 `scores`，按 `filenames` 和 `labels` 定位行列 |
| [results/summary.json](results/summary.json) | 类别数、修正数、排序边界和分组复核统计 |
| [ablation/ablation.py](ablation/ablation.py) | 离线对照实验，复用主实验的模型和矩阵，输出写入 `output/ablation/` |
| [ablation/ablation_summary.csv](ablation/ablation_summary.csv) | 四组配置的对照结果 |
