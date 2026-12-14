# RoboCalib

[English](README.md) · [图像处理示例](examples/vision.py) · [自动化测试](tests)

RoboCalib 通过成对的机械臂位姿和标定板位姿求解手眼外参，再用独立留出的数据检查结果。工具箱还提供图像偏移检测和深度图对齐。

所有示例使用合成数据。程序离线运行，不连接机械臂或相机，不改写现有标定。真实数据需要先在采集端完成标定板位姿估计和时间配对。

## 快速体验

建议用 Python 3.10 及以上版本创建独立环境，避免与现有 OpenCV 安装冲突。

```bash
git clone https://github.com/itao031016/RoboCalib.git
cd RoboCalib
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
robocalib demo --mode eye_in_hand --save sample.json
robocalib solve sample.json --method kron
python examples/vision.py
```

示例生成 12 组训练位姿和 6 组独立验证位姿。第一条标定命令用默认的 Park 方法求解，并输出已知真值 `synthetic_truth`。第二条用 Kronecker 积法复算。两个方法都通过最小二乘法求平移。无噪声示例的残差应接近零。重复生成数据时，请使用新文件名。

## 如何准备自己的位姿

复制生成的 `sample.json` 作为模板。坐标变换采用列向量和 4×4 齐次矩阵，**平移单位为米**。`A_from_B` 表示把 B 系坐标转换到 A 系。训练集 `train` 和验证集 `holdout` 各有两个数组，同一下标代表同一时刻。

| 输入 | 变换方向 |
| --- | --- |
| `base_from_gripper` | 机械臂末端 → 机器人基座 |
| `camera_from_target` | 标定板 → 相机光学坐标系 |

根据安装方式填写顶层字段 `mode`。

| 模式 | 安装方式 | 输出外参 | 应保持不变的位姿 |
| --- | --- | --- | --- |
| `eye_in_hand` | 相机装在末端，标定板固定在工作区 | 相机 → 末端 | 标定板 → 基座 |
| `eye_to_hand` | 相机固定在外部，标定板装在末端 | 相机 → 基座 | 标定板 → 末端 |

至少需要三组不同的训练位姿，旋转要覆盖两个或更多独立轴。建议选取能代表工作区域的多组姿态。求解使用两两相对运动，计算量和内存需求随位姿数量的平方增长，长视频请先选取代表帧。

## 如何判断结果

验证集沿用训练阶段估计的固定参考位姿。假设验证集所有标定板位置都偏移了 10 毫米，即使这些位置彼此一致，这个系统偏差仍会出现在验证结果中。

- `translation_mm` 和 `rotation_deg` 分别报告毫米和角度误差，包含逐帧值、均方根和最大值。重点检查验证集中偏差最大的样本。
- `translation_system_condition` 是平移方程的条件数，数值较大时应检查姿态是否过于相似。
- 命令行会拒绝重复使用训练位姿的验证集。仍需自行选择独立视角。残差反映一致性，共同的系统误差可能不会显现，实际应用前应通过独立测量核验精度。

```python
import json
from pathlib import Path
from robocalib import calibrate

data = json.loads(Path("sample.json").read_text())
fit = calibrate(**data["train"], mode=data["mode"])
print(fit.x)
print(fit.evaluate(**data["holdout"])["translation_mm"]["rms"])
```

## 图像偏移与深度对齐

完整可运行代码见 [examples/vision.py](examples/vision.py)。

- **图像偏移**。向 `check_drift` 传入两张同尺寸的 uint8 灰度图或 BGR 图。选择有纹理的刚性区域，使用 `(x0, y0, x1, y1)` 表示矩形，右边界和下边界不包含在内，四周需留足搜索余量。水平向右、竖直向下为正。匹配弱、存在相近峰值或落在搜索边界时返回 `uncertain`。即使返回 `stable`，也不能单凭二维图像判断三维外参是否有效。
- **深度对齐**。向 `align_native_depth` 传入 uint16 毫米深度图、两台相机的针孔内参、4/5/8 项 OpenCV 畸变系数、深度系到彩色系的变换 `T_C_D`（平移用米）和目标尺寸 `(高, 宽)`。输入 0 和 65535 视为无效。投影重叠时保留彩色相机坐标系中最近的 Z 值，空洞为 0。默认取最近像素，`footprint=2` 覆盖相邻 2×2 像素。目标图已去畸变时，彩色畸变系数应填零。

## 测试与反馈

运行 `python -m pip install '.[test]'` 和 `python -m pytest -q`。反馈问题时请附上 Python、NumPy、OpenCV 版本和合成数据复现示例，避免提交真实标定文件、图像及设备日志。

采用 [Apache-2.0](LICENSE) 许可证。
