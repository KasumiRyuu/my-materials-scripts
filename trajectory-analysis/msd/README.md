# 按元素计算均方位移

`calc_msd_all.py` 从当前目录的 `dump.xyz` 读取等时间间隔轨迹，按元素计算三方向及总 MSD，输出数值和图。依赖 NumPy、Matplotlib、MDAnalysis、tidynamics、tqdm。

```bash
python calc_msd_all.py
```

输入应当已经展开周期边界，且各帧的原子顺序一致。运行前根据实际采样间隔检查脚本末尾传给 `calc_msd_current_dump` 的 `frame_time_ps`，原参数为 0.05 ps，表示相邻保存帧的时间。
