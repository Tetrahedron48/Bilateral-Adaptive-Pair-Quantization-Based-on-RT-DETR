# 基于 RT-DETR 的双侧自适应对数量化

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-PTQ-orange.svg)](https://pytorch.org/)

本项目面向 RT-DETR 轻量化部署，采用基于中位数划分的正负双侧对数量化方法，对卷积层和全连接（Linear）层权重进行后训练量化（PTQ）。项目同时包含量化流程、观察器与伪量化实现、RT-DETR 算子融合/替换逻辑，以及基于 PyQt6 的量化数据与误差分析工具。

论文名称：**《基于 RT-DETR轻量化部署的双侧自适应对数量化方法》**  
英文名称：*Bilateral Adaptive Logarithmic Quantization Method for Lightweight Deployment of RT-DETR*

> 本仓库中的量化主流程主要采用 Fake Quantization（伪量化），用于验证量化参数与重构误差；它不等同于直接生成可在边缘推理框架部署的整数模型。

## 核心方法

- **对称长尾权重建模**：统计 RT-DETR 中卷积层与 Linear 层权重，利用其中位数划分正负区域。
- **双侧独立对数映射**：正负权重分别使用尺度、偏置和对数基数调节因子进行映射与反映射。
- **自适应参数搜索**：由 `OptLogObserver` 在候选对数底数（代码候选池为 `{1, 2, 4}`）中搜索，并通过 Adam 与余弦退火优化尺度和偏置，最小化量化前后张量的 L2 重构误差。
- **STE 近似**：对取整操作使用 Straight-Through Estimator，使伪量化过程可以参与参数优化。
- **掩码融合**：正负区域分别置零后合并，避免中位数外无关区域对另一侧的干扰。

对应实现主要位于：

- [advanced_ptq_rtdetr.py](QuantRTDetr/advanced_ptq_rtdetr.py)：量化配置、模型融合、算子替换、校准和验证入口。
- [observer.py](QuantRTDetr/mqbench/observer.py)：包含 `OptLogObserver` 等观察器。
- [log.py](QuantRTDetr/mqbench/fake_quantize/log.py)：包含 `LogQuantizer`。
- [quant_model.py](QuantRTDetr/mqbench/quant_model.py)：观察器、伪量化器注册及模块替换。
- [Loss_Analysis_UI.py](QuantRTDetr/Loss_Analysis_UI.py)：PyQt6 可视化与误差分析界面。

## 实验结果

论文采用 RT-DETR-R18 backbone，在 COCO2017 上对权重进行 4/6/8 bit PTQ；激活保持 32 bit。实验中量化卷积层与 Linear 层（论文描述为 68 个卷积层、36 个 Linear 层）。

| 量化方案 | 比特数 | AP | AP50 | APs | APl |
|---|---:|---:|---:|---:|---:|
| FixedFake + MinMax | 8 | 0.461 | 0.634 | 0.282 | 0.625 |
| FixedFake + MSE | 8 | 0.460 | 0.633 | 0.278 | 0.626 |
| **Log + OptLog（本文）** | **8** | **0.464** | **0.637** | **0.282** | **0.629** |
| FixedFake + MinMax | 6 | 0.313 | 0.505 | 0.116 | 0.514 |
| FixedFake + MSE | 6 | 0.352 | 0.565 | 0.137 | 0.561 |
| **Log + OptLog（本文）** | **6** | **0.459** | **0.630** | **0.279** | **0.621** |
| FixedFake + MinMax | 4 | 0.000 | 0.000 | 0.000 | 0.000 |
| FixedFake + MSE | 4 | 0.033 | 0.091 | 0.028 | 0.030 |
| **Log + OptLog（本文）** | **4** | **0.234** | **0.399** | **0.072** | **0.399** |

上述数值来自论文实验表；摘要中的 4 bit 0.399 对应表格中的 AP50/APl 结果，不能与表格中的 AP（0.234）混用。

## 仓库结构

```text
QuantRTDetr_stu/
├── README.md
└── QuantRTDetr/
    ├── advanced_ptq_rtdetr.py       # 主 PTQ 入口
    ├── Loss_Analysis_UI.py          # PyQt6量化分析界面入口
    ├── UI.ui                         # Qt Designer 界面
    ├── rtdetr/                       # RT-DETR 模型、数据加载与训练/评估框架
    ├── mqbench/
    │   ├── observer.py               # 观察器，包括 OptLogObserver
    │   ├── quant_model.py            # 算子替换与量化组件注册
    │   ├── fake_quantize/log.py      # 对数量化器
    │   └── reconstruction/           # 重构相关实验代码
    ├── pre_model/                    # 预训练权重及模型列表
    ├── prepare_dataset/              # 校准集准备脚本
    └── utils/                        # 融合、Hook、分析和可视化工具
```

## 环境要求

仓库未提供完整、固定版本的 `requirements.txt`。以下依赖根据代码导入可作为起始清单：

- Python 3.8+
- PyTorch、Torchvision
- NumPy、PyYAML
- SciPy
- Pillow
- Matplotlib
- tqdm
- pycocotools
- PyQt6

建议在支持 CUDA 的环境中安装与本机 CUDA 工具链兼容的 PyTorch/Torchvision。PyTorch quantization API 与模型代码可能依赖特定版本，首次运行前应以实际报错和本机环境为准完成兼容性调整。

例如可先安装通用依赖（CUDA 版 PyTorch 请参考官方说明另行安装）：

```bash
pip install numpy pyyaml scipy pillow matplotlib tqdm pycocotools PyQt6
```

## 数据与权重准备

默认配置期望从 `QuantRTDetr/` 目录运行。COCO 路径在 [config.yml](QuantRTDetr/rtdetr/config.yml) 中以相对工作目录配置：

```text
QuantRTDetr/
├── pre_model/
│   └── rtdetr_r18vd_dec3_6x_coco_from_paddle.pth
└── ../data/coco/
    ├── annotations/
    │   ├── instances_train2017.json
    │   ├── instances_val2017.json
    │   └── instances_calib2.json
    └── images/
        ├── train2017/
        ├── val2017/
        └── calib2/
```

即仓库相对布局为：

```text
QuantRTDetr_stu/data/coco/{annotations,images}
QuantRTDetr_stu/QuantRTDetr/pre_model/
```

若数据集目录或文件名不同，请同步修改 [config.yml](QuantRTDetr/rtdetr/config.yml) 中的 `train_dataloader`、`calib_dataloader` 和 `val_dataloader` 路径。

仓库已包含 `pre_model/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth`；若替换权重，请使用与配置相匹配的 RT-DETR-R18 模型，并通过 `--resume` 指定。

## 运行量化主流程

Windows PowerShell 示例：

```powershell
cd QuantRTDetr
$env:PYTHONPATH=".."
python .\advanced_ptq_rtdetr.py `
  --config rtdetr/config.yml `
  --resume pre_model/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth
```

也可以使用模块方式运行：

```powershell
cd QuantRTDetr
$env:PYTHONPATH=".."
python -m advanced_ptq_rtdetr `
  --config rtdetr/config.yml `
  --resume pre_model/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth
```

如果使用不同的量化位宽或方案，请修改 [advanced_ptq_rtdetr.py](QuantRTDetr/advanced_ptq_rtdetr.py) 顶部的 `qconfig`：

- 权重量化器：`w_fakequantize`
- 权重观察器：`w_observer`
- 激活量化器/观察器：`a_fakequantize`、`a_observer`
- 权重位宽：`w_qscheme.bit`
- 优化迭代次数：`w_qscheme.iters`
- 对称量化、逐张量/逐通道等设置：`w_qscheme`

当前配置片段重点为：

- 权重：`OptLogObserver + LogQuantizer`
- 权重位宽：4 bit
- 激活：32 bit（代码未量化或视为全精度配置）

主流程包含：算子融合、量化算子替换、校准、启用伪量化、验证。部分重构代码目前被注释；使用时需结合数据加载和显存情况检查。

## 启动量化分析工具

在 `QuantRTDetr/` 目录运行：

```powershell
$env:PYTHONPATH=".."
python .\Loss_Analysis_UI.py
```

界面支持导入：

1. 全精度模型权重；
2. 全精度模型输入；
3. 全精度模型输出；
4. 量化模型输入；
5. 量化模型输出。

分析功能包括：

- 全局量化前后数据比较；
- 卷积层与 Linear 层分组比较；
- 整体、卷积层、Linear 层 MSE 与 SNR；
- 不同层的量化误差可视化。

部分示例数据位于 `QuantRTDetr/utils/analyse/`；具体格式需与 [Loss_Analysis.py](QuantRTDetr/utils/Loss_Analysis.py) 和界面导入逻辑一致。

## 校准集与可复现性

论文使用 COCO 训练集随机选取的 1024 张图像作为校准集。仓库默认校准数据由 `calib_dataloader` 和 `instances_calib2.json` 指定，默认 batch size 为 8；实际随机采样、校准集生成及当前配置应以 [config.yml](QuantRTDetr/rtdetr/config.yml)、[create_calib_dataset.py](QuantRTDetr/prepare_dataset/create_calib_dataset.py) 和运行时日志为准。

建议记录以下内容以提高复现实验稳定性：

- 随机种子；
- COCO 与预训练权重版本；
- 校准集文件及图像数量；
- PyTorch/CUDA 和 Torchvision 版本；
- `qconfig` 的全部设置；
- 是否启用 EMA、算子融合或重构。

## 已知限制与注意事项

- 仓库中的配置、旧版 PyTorch quantization API 和第三方 RT-DETR 实现可能存在版本兼容问题。
- 当前主脚本默认参数、相对路径和工作目录需要匹配；建议始终在 `QuantRTDetr/` 下运行并设置 `PYTHONPATH=..`。
- `LogQuantizer` 属于伪量化与重构误差研究实现，不是完整的低比特整数推理后端。
- 部分实验脚本和重构分支处于注释或研究性状态，运行前需核对入口和参数。
- 如果只需要使用分析界面，需要准备格式兼容的模型、输入和输出 `.pth` 文件，而不是直接导入任意 checkpoint 或张量。

## 引用

如需在论文、报告或代码中引用本项目，请以实际发表版本为准填写会议/期刊、页码和 DOI，并可参考以下形式：

```bibtex
@article{quant_rtdetr_bilateral_log,
  title   = {基于RT-DETR轻量化部署的双侧自适应对数量化方法},
  author  = {申宇轩 and 李晓萌 and 陶卓 and 霍瑛},
  journal = {},
  year    = {}
}
```
