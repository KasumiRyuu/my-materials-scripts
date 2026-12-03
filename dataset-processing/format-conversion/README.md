# 轨迹格式转换

| 脚本 | 输入 | 输出 | Python 依赖 |
| --- | --- | --- | --- |
| `lmp2exyz.py` | LAMMPS 文本 dump，元素按类型编号顺序传入 | `dump.xyz` | ASE |
| `xdat2exyz.py` | 固定晶胞、Direct 坐标的 `XDATCAR` | `traj.xyz` | NumPy |

```bash
python lmp2exyz.py dump.lammpstrj Si O
python xdat2exyz.py
```

在独立目录中运行。两个来源脚本采用固定输出文件名，已有同名文件会被覆盖。LAMMPS 的类型编号从 1 开始按调用参数映射。VASP 脚本适用于使用正比例因子的固定晶胞直接坐标轨迹。
