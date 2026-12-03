# 按模型偏差筛选轨迹

`extract_traj.py` 按 `model_devi.out` 的第一列步号和第五列数值选帧。区间包含端点，按原表顺序合并相应的 `traj/<步号>.lammpstrj` 文件。默认跳过原算例的 22 行表头，可通过 `--skip-lines` 调整。只使用 Python 标准库。

```bash
python extract_traj.py --low 0.10 --high 0.25 \
  --deviation model_devi.out --traj-dir traj --output selected.lammpstrj
```

用前先确认第五列与本次需要的模型偏差指标一致。
