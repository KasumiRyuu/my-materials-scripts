# PCA 与参考温度评估

- [nep-fps](nep-fps/) 从结构和 NEP 模型得到平均描述符，用 PCA 和最远点采样划分数据。
- [temperature-estimation](temperature-estimation/) 在同一套已经确定的二维 PCA 坐标中，使用已知温度的参考帧作近邻估计，并按来源整组留出检查误差。

数据划分和温度评估用到的拟合范围不同。做独立模型评估时，应从训练或参考集合拟合描述符变换和 PCA，再用同一变换投影留出样本。
