# 元素能量偏移

`shift_energy_to_zero.py` 用最小二乘按各元素原子数拟合每元素能量偏移，只更新扩展 XYZ 帧头的总能量字段。依赖 NumPy。

```bash
python shift_energy_to_zero.py train.xyz --output train_shifted.xyz
python shift_energy_to_zero.py val.xyz --offsets-in train_shifted.offsets.json --output val_shifted.xyz
```

模型训练和验证使用同一组由训练数据拟合的偏移。一起保存偏移 JSON，以便后续核对或换算能量基准。
