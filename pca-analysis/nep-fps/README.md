# NEP 描述符、PCA 和 FPS

`pca_sampling.py` 通过 calorine 的 CPUNEP 计算平均原子描述符，在中心化后的 PCA 坐标空间做最远点采样，输出训练、验证和测试子集。需已有可用于这些元素的 NEP 模型。依赖 NumPy、SciPy、ASE、calorine、scikit-learn、Matplotlib、tqdm。

```bash
python pca_sampling.py --input train.xyz --model nep.txt --output-dir ./split \
  --train-ratio 0.90 --val-ratio 0.03 --test-ratio 0.07 --seed 42
```

输出包括三个 XYZ 子集、描述符缓存、采样索引与 PCA 坐标、统计 JSON 和图。拆分比例之和须为 1。默认用整个输入池建立 PCA 坐标，适用于几何覆盖的样本挑选。源 XYZ 的已选帧按原始字节写出。
