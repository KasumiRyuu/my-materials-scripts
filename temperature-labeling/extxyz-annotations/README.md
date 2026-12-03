# 写入扩展 XYZ 温度

`annotate_extxyz.py` 读取逐帧 CSV 后生成一个新的扩展 XYZ。坐标、晶胞、能量和原子行保持原样。只使用 Python 标准库。

CSV 中的帧号从 1 开始，对应这个输入文件的帧顺序。

```csv
frame_one_based,temperature_K,temperature_estimated
1,3000,false
4,2730,true
```

```bash
python annotate_extxyz.py --input input.xyz --annotations temperatures.csv --output annotated.xyz
```

估计值要求帧头已有 `config_type`，写入时在其末尾添加 `_temperature_PCA_estimated`。已知值保留原来的 `config_type`。脚本发现已有温度或重复帧号时会终止。
