# my-materials-scripts

材料模拟数据处理与分析脚本。运行前先查阅对应目录的输入格式、单位和依赖说明。

| 目录 | 用途 |
| --- | --- |
| [temperature-labeling](temperature-labeling/) | 根据可核对的来源写入温度，或将已记录的温度估计写入结构文件 |
| [pca-analysis](pca-analysis/) | NEP 描述符、PCA、FPS 划分及基于固定 PCA 坐标的温度评估 |
| [dataset-processing](dataset-processing/) | 格式转换和元素能量偏移 |
| [trajectory-analysis](trajectory-analysis/) | 按模型偏差筛选轨迹、按元素统计 MSD |

脚本以 Python 3.10 或更新的版本为入口。各目录列出额外依赖和示例。示例路径指向用户自己的输入，运行结果请写到独立的数据或输出目录。

温度字段按数据来源解释。DeepMD 示例中的电子温度以 K 记，Fermi–Dirac 展宽 `sigma` 以 eV 记。PCA 得到的是参考温度的估计值，写入结构帧头时保留估计来源标记。
