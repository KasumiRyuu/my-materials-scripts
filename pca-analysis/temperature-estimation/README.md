# 利用参考温度评估缺少标签的结构

`estimate_pca_temperature.py` 从冰体系的固定二维 PCA 估温脚本提取。参考帧和待评估帧须事先用同一描述符和同一个 PCA 变换得到 `pc1`、`pc2`。脚本在该空间按距离找近邻，用逆距离加权得到温度估计。依赖 NumPy。

参考表使用 `pc1,pc2,temperature_K,source_group`。`source_group` 填原始独立轨迹、源文件或数据批次。待评估表使用 `frame_one_based,pc1,pc2`，帧号与后续需要写入的 XYZ 一致。

```bash
python estimate_pca_temperature.py --reference reference.csv \
  --queries missing.csv --output estimates.csv
```

脚本逐组留出已知温度数据，默认从 1、8、16、32 个近邻中选择各组平均 MAE 最小的候选值。近邻数受最小训练折的样本数约束。需要至少两个独立来源组。输出 CSV 含近邻距离、邻居温度范围和加权离散度，可交给 [温度写入脚本](../../temperature-labeling/extxyz-annotations/)。

按相、组成及计算条件准备可比参考数据。留出误差衡量已知来源上的表现，邻居温度离散度用于查看参考邻域。原冰体系算例还比较过不同参考集合，并把写回值按 100 K 取整。通用版保留估计值原精度。
