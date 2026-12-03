# DeepMD 温度标记与扩展 XYZ 导出

`deep2xyz_temperature.py` 读取常规或 mixed DeepMD NPY 系统。温度来自系统目录名中的 `3000k` 等标记。如果存在 `fparam_meta.json`，脚本会检查 Fermi–Dirac 电子展宽和温度是否一致，并与 `fparam.npy` 的 eV 数值交叉核对。原始能量、力和位力保持原定义。

```bash
python deep2xyz_temperature.py /path/to/systems ./output --output train_temperature.xyz
```

依赖 NumPy。每个系统需要 `type.raw`、`type_map.raw` 和包含坐标、能量、力和晶胞的 `set.*`。输出包括扩展 XYZ 和同名 `.manifest.json`，其中记录源文件 SHA-256、帧区间和元数据。输入有位力时会一并写入。

`reorder_temperature_data.py` 是含水硅酸盐项目的排序脚本，按缺陷机制、含氢量和温度排序。它要求原始 XYZ、对应 manifest 和同一次转换时的 systems 目录。分组要求原数据同时含 Ca-pv 与尾部连续的水体系。`project_paths.py` 和 `xyz_metadata.py` 提供目录解析与帧来源读取。

```bash
python reorder_temperature_data.py --input ./output/train_temperature.xyz \
  --output ./output/train_temperature_sorted.xyz --systems /path/to/systems
```
