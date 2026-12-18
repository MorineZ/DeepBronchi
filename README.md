# DeepBronchi

DeepBronchi: a high-precision AI tool for automated airway modeling.

从 CT DICOM 序列或 HU NIfTI 输入生成气道二值分割。`deepbronchi_infer.py` 是完整单文件实现：包含网络结构、模型加载、预处理、滑窗推理、后处理和保存，无需导入原工程，也不自动下载权重。

## 文件与安装

```text
DeepBronchi/
├── deepbronchi_infer.py
├── requirements.txt
├── tests/test_inference.py
├── PROVENANCE.json
├── VALIDATION.md
└── SHA256SUMS
```

Python 3.10 / 3.11，在本目录安装依赖：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

PyTorch 的 CUDA 构建应与运行机器驱动匹配。本机验证环境与依赖安装验证范围见 `VALIDATION.md`。

## DICOM CT 推理

本仓库及发布包不包含模型权重。请自行在本地放置兼容权重至 `weights/model_weight.ckpt`，或用 `--checkpoint /path/to/model.ckpt` 指定。`weights/` 和常见模型权重扩展名已加入 `.gitignore`。

将一个完整 CT 序列的 DICOM 切片放在同一个目录，传给 `--input`。切片不需要按文件名排序，也不要求 `.dcm` 扩展名；程序使用 GDCM 按序列 UID 分组并按影像几何排序，读取时应用 Rescale Slope / Intercept 得到 HU。

```bash
python deepbronchi_infer.py \
  --input /path/to/dicom_series \
  --output-dir /path/to/results/case001 \
  --device cuda:0
```

输出目录必须尚不存在，程序拒绝覆盖。一次调用处理一个病例。目录包含多个序列时，错误信息会列出 UID，使用 `--series-uid <SeriesInstanceUID>` 显式选择。程序不递归合并分散在子目录的切片。

这里的输入接口接受已经传输到本机/服务器磁盘的 DICOM 目录，不包含 PACS DICOM C-STORE 接收、HTTP 上传或 ZIP 解压服务。后端保存文件后可调用下述 Python API。

CPU、NIfTI 或其他权重示例：

```bash
python deepbronchi_infer.py \
  --input /path/to/ct_hu.nii.gz \
  --output-dir /path/to/results/case002 \
  --checkpoint ./weights/model_weight.ckpt \
  --device cpu --save-probability
```

NIfTI 必须是原始 HU 的标量 3D CT；不要将已归一化的 `[0,255]` 或 `[0,1]` CT 输入此入口，否则会再次进行 HU 窗变换。自定义 checkpoint 必须与这里固定的 UNet + s_d 结构严格兼容。

## Python API

```python
from deepbronchi_infer import predict

result = predict(
    input_path='/path/to/dicom_series',
    output_dir='/path/to/results/case001',
    checkpoint='./weights/model_weight.ckpt',
    device='cuda:0',
    save_probability=True,
)
print(result['outputs']['airway_largest_cc'])
```

`predict()` 包含完整流程，每次调用加载一次模型，失败时抛出异常。命令行失败返回退出码 1，成功返回 0。不要让多个请求共用同一个输出目录。

## 处理流程

1. 读取 DICOM CT，验证 CT modality、标量三维图像和有效值。
2. 按原部署流程截断 HU 至 `[-1000,400]`，映射并量化为 uint8 `[0,255]`，转 float32 后除以 255。
3. 实例化 UNet + s_d，CPU 读取 checkpoint、去除 `module.` 前缀，以 `strict=True` 加载，再切换到指定设备和 `eval()` 模式。
4. 在 `torch.inference_mode()` 下使用默认 `128×128×128` 窗口、`64×64×64` 步长。尺寸不足的轴在末端补零，重叠区域概率取算术平均，恢复原尺寸。网络主分割头已应用 sigmoid，不重复执行 sigmoid。
5. 概率 `> 0.5` 得到气道掩膜，再提取最大 26 连通域。无前景时返回全零掩膜。
6. 保存 NIfTI，复制输入的 size、spacing、origin 和 direction；不自动重采样或重定向。

可用参数：`--cube-size Z Y X`、`--stride Z Y X`、`--batch-size`、`--threshold`、`--save-probability`。窗口各轴必须至少 32 且是 16 的倍数，步长必须大于 0 且不超过窗口。调整窗口可能改变预测。概率累加和连通域处理使用主机 RAM，完整 CT 的内存需求随体积增加。

## 输出

| 文件 | 内容 |
| --- | --- |
| `airway.nii.gz` | 阈值化气道掩膜，uint8，0/1 |
| `airway_largest_cc.nii.gz` | 最大 26 连通域掩膜，uint8，0/1 |
| `probability.nii.gz` | 可选 float32 概率图 |
| `metadata.json` | 空间参数、推理配置、权重 SHA-256、输出路径和前景体素数 |

最大连通域可能去除与主气道断开的真实分支，因此同时保留后处理前的掩膜。此入口仅实现气道二值分割，不包含肺野分割、气道解剖分段和参数分析。

## 验证与来源

```bash
sha256sum -c SHA256SUMS
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m unittest discover -s tests -v
```

涉及真实权重的测试在本地权重缺失时标为 skip。来源及改动见 `PROVENANCE.json`；本次执行验证见 `VALIDATION.md`。权重仅保留在本地，不随代码公开或打包；本地准备好权重后，推理可离线执行。目录不包含患者影像，默认忽略 DICOM、NIfTI 和推理输出。不要公开上传患者数据或运行产生的 metadata。

代码许可证沿用本仓库现有的 Apache License 2.0，见 `LICENSE`。模型权重未发布，不随本仓库代码授权提供。执行测试不构成临床性能验证。
