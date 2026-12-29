# 在 Apple Silicon MacBook Air 上使用 figure-screen

本工具筛查 PDF 内和论文之间可能重复的图片、镜像、局部复制及曲线。命中后请核对图注、实验方法和原始材料。共用对照组、局部放大等情况也可能命中。

## 快速体验

推荐使用 macOS 14 或更新版本、原生 arm64 Python 3.12 和 Git。终端执行以下命令。已下载源码时直接进入项目目录。

```bash
git clone https://github.com/ljxrrcj/figure-screen.git
cd figure-screen
PYTHON=python3.12 ./install.sh
.venv/bin/python quickstart.py
```

已安装时在仓库内运行 `git pull --ff-only`，再运行最后一行即可。示例在本地生成一页 PDF，用同一张合成图模拟 A、B 两个区域。看到 `dup` 即表示找到了重复图。macOS 会自动打开首组候选对照图。下图为 CPU 实测结果，匹配点数量可能因设备和版本而异。

![示例中 A 和 B 两个区域的重复图](docs/quickstart.png)

也可以输入自己的 PDF。键入命令和末尾空格后，把 PDF 拖入终端即可填入路径。

```bash
.venv/bin/python quickstart.py "/path/to/paper.pdf"
```

每次运行在项目下的 `data/quickstart/` 新建单独目录，终端会打印完整路径。查看 `result.json` 获取所有候选。有命中时会生成 `review.png`。添加 `--no-open` 可关闭自动预览。传入单个文件时只检查单篇 PDF 内的图片。

## 安装说明与自检

运行 `.venv/bin/python -m unittest discover -s tests -v` 可执行全套测试。如果系统只有 `python3`，确认版本后直接运行 `./install.sh`。每次新开终端，回到仓库目录并执行 `source .venv/bin/activate`。安装脚本打印匹配设备、特征提取设备和内存档位。若提示架构不符，退出 Rosetta 终端并使用原生 arm64 Python。

## 先筛查本地 PDF

以下示例使用项目内的 data 目录，无需数据库或 API 密钥。请将文件路径替换为实际路径，使用不同的文件名和小写 .pdf 扩展名。

```bash
export SA_DATA="$PWD/data"
mkdir -p "$SA_DATA/demo/pdf"
cp "/path/to/paper.pdf" "$SA_DATA/demo/pdf/"
python img_forensics.py demo
python plot_forensics.py demo
```

图片结果在 `data/demo/imgf/paper.json`，曲线结果在 `data/demo/plotf/paper.json`。查看 detections 中的类别、页码、区域坐标和内点数。只分析一篇可执行 `python img_forensics.py demo paper`。已有 JSON 会跳过，换文件或对比设备时请使用新的数据集名。

## 一条命令查重整个文件夹

在项目目录执行以下命令，把路径换成你的论文文件夹。也可以输入命令和空格后，从 Finder 拖入文件夹。

```bash
.venv/bin/python quickstart.py "$HOME/Downloads/论文"
```

没有现成论文时，用两篇共用一张合成图的示例论文试跑。

```bash
.venv/bin/python quickstart.py --cross-demo
```

![两篇示例论文的对照报告](docs/cross-report.png)

- 将至少两篇文件名不同的 PDF 放在文件夹顶层。支持中文、空格和大写 .PDF，跳过隐藏文件和子目录。完全一样的文件、疑似页眉和同位置的模板可能被过滤。
- 默认按原版跨论文流程检查图片和曲线，包含镜像与反色检测。按文件逐篇提取特征，大文件夹可能耗时较长。建议先用 2–5 篇。
- Mac 自动用默认浏览器打开本地 `review.html`。按内点数从高到低展示所有候选的原始图块、文件名和页码。镜像与反色会在标题中标出。命中需要人工核实。加 `--no-open` 可只保存结果。
- 终端打印报告路径。每次在 `data/quickstart/` 下生成独立目录，包含可单独打开的 HTML 和 `matches.json`。临时索引自动清理。报告内含论文图片，请注意保密。

## 跨论文检索（手动保留索引）

将至少两篇不同的 PDF 放在同一输入目录。建议从几篇论文开始。

```bash
python img_index.py build demo --invert "$SA_DATA/demo/pdf"
python img_index.py query demo
python img_index.py sheet demo review.png
```

索引和结果位于 `data/imgindex/demo/`。首步生成每篇论文的 .pt 文件，也会跳过已有索引。只加载自己生成的可信索引。第二步输出 matches.json。第三步在有匹配时生成对照图，生成时需要原 PDF 仍在原路径。去掉 `--invert` 可减少计算和存储，但会失去反色检测。切换该选项时请另取索引名。

## 设备与内存

默认 `SA_DEVICE=auto` 依次选择 CUDA、MPS、CPU。显式指定不可用设备时会报错。以下命令任选一种，在运行检测前执行。

```bash
export SA_DEVICE=mps
# export SA_DEVICE=cpu
# export SA_DEVICE=cuda
```

Apple Silicon 使用 MPS 加速距离、相似度和聚类中的矩阵计算。Kornia SIFT 由 CPU 执行，避免 Metal 算子兼容性问题。只运行 build 时不会使用 MPS 匹配。CUDA 仍在 GPU 上提取特征和匹配，安装时请按 [PyTorch 官网](https://pytorch.org/get-started/locally/)为当前驱动选择对应的 PyTorch 包。

| SA_MEMORY_GB | 每块查询数上限 | 每块候选数上限 | 单个满块 float32 分数矩阵 |
|---|---:|---:|---:|
| 8 | 256 | 8192 | 8 MiB |
| 16 | 512 | 16384 | 32 MiB |

默认 auto 按物理内存选择档位，低于 16 GiB 或读不到容量时使用 8 档。可以执行 `export SA_MEMORY_GB=8` 强制小块。表中数字不包含掩码、临时张量、图像和索引。CPU/MPS 的归一化描述符超过 512 MiB（8 档）或 1 GiB（16 档）时使用临时磁盘映射，每百万个描述符约需 244 MiB 临时空间。请确保系统临时目录有足够空间，可用 TMPDIR 指向空间充裕的本地目录。

分块限制匹配临时内存。超大 PDF、索引元数据和大量候选仍可能耗尽内存。8 GB 机器建议串行运行，退出其他高内存应用。内存仍紧张时可缩小论文集合，但独立查询不同集合会漏掉集合之间的匹配。

## 算法与验证范围

保留 200 dpi 渲染、最长边 1600 像素、RootSIFT、邻域排除、Lowe 比率、跨论文近邻检验、IVF 启用阈值和 RANSAC。按块合并全局最近邻，未在每块内单独判定命中。浮点误差、等距近邻排序和不同后端的聚类初始化可能影响临界结果。

[macOS 工作流](https://github.com/ljxrrcj/figure-screen/actions/workflows/macos.yml)检查 arm64、安装脚本及两种内存档位。虚拟机没有 Metal 设备时只验证 CPU 回退。可在有 GPU 的实体 Mac 上执行以下测试，确认 MPS 可用并运行相同用例。

```bash
SA_DEVICE=mps SA_MEMORY_GB=8 python -m unittest discover -s tests -v
SA_DEVICE=mps SA_MEMORY_GB=16 python -m unittest discover -s tests -v
```
