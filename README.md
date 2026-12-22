# 机器人视觉与语音抓取实验

从一张图上识别 ArUco 标记，到把“抓蓝色方块”转换成机械臂能使用的六维位姿。这里整理了 10 个实验的 Python 实现，保留原来的实验编号，方便分模块阅读和调试。

## 先跑一个不需要硬件的例子

建议使用 Python 3.11 或 3.12。以下命令从仓库根目录执行。基础依赖只涵盖离线示例与测试。

~~~sh
python -m pip install -r requirements.txt
python lab09/exp09.py aruco-generate --name demo --student-id 007
python lab09/exp09.py aruco-detect lab09/results/aruco_ID7.png
python -m unittest discover -s tests -v
~~~

打开 `lab09/results/aruco_detect_aruco_ID7.png`，可以看到标记边界和编号。旁边的 CSV 有四行，每行记录一个角点的像素坐标。示例使用 `DICT_6X6_1000` 字典，编号取输入数字末三位对 250 的余数。使用示例数字即可。

离线测试还覆盖了指令校验、图像与标注配对、Kabsch 刚体变换、工作空间检查和模拟发送。测试只用合成数据。

## 实验索引

| 目录 | 实现内容 | 需要自行准备 |
| --- | --- | --- |
| [lab02](lab02) | Whisper 中文转写，Ollama 与 LangChain 抓取指令解析 | 语音模式需要麦克风，语义解析需要本地模型 |
| [lab08](lab08) | 相机参数检查、对齐彩色图与深度数据采集 | Gemini 2 L、SDK 和本地相机封装 |
| [lab09](lab09) | 棋盘格角点、圆点阵列、ArUco、RANSAC 平面分割 | 自选标定板照片或 PCD、PLY 点云 |
| [lab10](lab10) | 棋盘格内参标定、图像去畸变 | `calib_images/calib_*.png`，按标定板设置内角点数与格长 |
| [lab11](lab11) | YOLO 实例分割的数据划分、训练、验证和预测 | `raw_data/images` 及 `raw_data/labels` 下同名图像与多边形标注 |
| [lab12](lab12) | 读写相机内外参，反投影生成彩色点云 | 相机及封装，内参导出至 `camera_param.yaml` |
| [lab13](lab13) | 转台标定、多视角点云配准与工件尺寸测量 | 三组标定图与点云、六个视角的工件点云 |
| [lab14](lab14) | 由 ArUco 图像与 KUKA 末端位姿求解手眼变换 | `camera_intrinsics.yaml`、`images/`、`robot_poses.csv` |
| [lab15/exp15](lab15/exp15) | 圆心三维定位、正运动学、手眼标定 | 成对 BMP 与 PCD、关节角表 `joint_angles.csv` |
| [lab16](lab16) | 语音选取目标、RGB-D 定位、手眼变换与抓取位姿输出 | 见下方的配置与标定说明 |

### 按模块安装依赖

- 点云与标定可按脚本需要安装 `scipy open3d matplotlib plotly`。
- 语音与语义解析使用 `faster-whisper sounddevice pynput langchain-core langchain-ollama`，另需本地 Ollama 服务及配置中的模型。`lab02/step3_speech_to_text.py` 可选用 `pyperclip`，传入 `--no-clipboard` 可关闭复制。
- 实例分割需要适配本机的 `torch` 和支持所选模型的 `ultralytics`。模型、数据集和权重需另行准备。
- 相机相关脚本需要能导入 `pyorbbecsdk` 的 Orbbec SDK 环境。自行提供兼容的 `lab08/main.py` 和 `lab12/camera_utils.py`，两者需提供 `OrbbecCamera`，后者还需提供 `frame_to_bgr_image`。相机需支持初始化、参数读取与对齐 RGB-D 采集，调用示例见 [test_camera.py](lab08/test_camera.py) 和 [task2_pointcloud.py](lab12/task2_pointcloud.py)。

### 数据组织

- **实验十一**　先执行 `python lab11/src/dataset_split.py`，默认按 7∶2∶1 划分至空的 `lab11/dataset`。核对 `lab11/config.yaml` 的类别顺序和图像路径，再运行 `python lab11/src/run_all.py`。默认顺序为红、绿、蓝、黄。
- **实验十三**　将 `plate1_0deg`、`plate1_30deg` 和 `plate1_60deg` 各自的 BMP、PCD 放入 `lab13/实验任务一`，运行 `calibrate.py`。在 `lab13/实验任务二` 放置 `view_000.pcd` 到 `view_300.pcd`，间隔 60°。在实验任务三中依次运行 `task3_reconstruct.py` 和 `task3_measure.py`，可选填 `CALIPER` 实测值。
- **实验十四与十五**　实验十四的位姿表头为 `id,image,x_mm,y_mm,z_mm,a_deg,b_deg,c_deg`。实验十五的关节角表用 `group` 加 `theta_1_deg` 至 `theta_6_deg`，每组关节角与同一姿态下的图像和点云配对。不同机器人的坐标轴、角度顺序和工具参考点需要分别确认。

## 实验十六 · 从指令到位姿

~~~mermaid
flowchart LR
    A[语音] --> B[Whisper 转写]
    B --> C[颜色规则与 Qwen 解析]
    D[键盘文本] --> C
    C --> E[YOLO 目标掩膜]
    F[对齐的 RGB-D 图像] --> E
    E --> G[三维定位]
    H[手眼标定矩阵] --> G
    G --> I[抓取点与悬停点]
    I --> J[工作空间检查与模拟输出]
~~~

以“抓蓝色方块”为例，[语音模块](lab16/src/voice_module.py) 核对原句中的颜色与模型输出，将 `blue_cube` 交给[视觉模块](lab16/src/vision_module.py)。视觉模块利用分割掩膜和对齐深度定位方块。[坐标变换模块](lab16/src/transform_module.py) 用 `T_base_cam` 把相机系的点变换到基座系。若视觉模块已经给出基座系中心，则直接使用该中心。之后计算抓取点和悬停点，按 `X,Y,Z,Rx,Ry,Rz` 组织输出，单位为毫米和度。

### 本地配置与标定

首次配置可以在 Windows PowerShell 中从仓库根目录复制示例。已有本地配置时跳过对应命令。

~~~powershell
Copy-Item lab16/config/system_config.example.yaml lab16/config/system_config.yaml
Copy-Item lab16/config/hand_eye.example.yaml lab16/config/hand_eye.yaml
~~~

手眼示例为单位矩阵，`calibrated` 默认关闭。实际定位需用本机标定结果。将同一次采集的 `pose_01_Color.png`、`pose_01_Depth.npy`、`pose_01_PointCloud.ply`（ASCII）放到 `lab16/calib_data/`，后续编号依次递增。`robot_poses.csv` 放在同一目录，表头如下。

~~~csv
pose_id,x_mm,y_mm,z_mm,rx_deg,ry_deg,rz_deg
~~~

每组图像与示教器位姿按编号配对。准备好实验十二导出的相机参数后，运行 `python lab16/src/calibrate_hand_eye_aruco.py`，检查 `lab16/results/hand_eye_recomputed.yaml` 和误差统计，再将验证过的矩阵用于本机配置。相机安装发生变化时应重新标定。

### 模拟运行

在 Windows 上准备相机、相机封装、实测标定矩阵、本地 Ollama 及分割权重，核对 `system_config.yaml` 中的路径，然后运行下方命令。

~~~sh
python lab16/src/main.py --text --dry-run
~~~

`--text` 用键盘输入代替语音，`--dry-run` 保留视觉定位并在本地模拟发送。主程序默认关闭真机发送。只有显式指定 `--execute` 且通过标定检查才会启用通信。独立工具 `test_send_pose.py` 会实际发送指定报文，不属于离线测试。

**设备注意事项**　示例地址只指向本机。示例高度、姿态和工作空间仅演示配置格式。实机使用前需复核本机坐标系、工具偏移、工作空间、运动路径和控制器程序。软件中的坐标范围检查无法验证整条运动路径。

## 发布范围与许可

[MIT License](LICENSE) 适用于仓库内的自编代码和文档。课程指导书、课程提供的源码、实验报告、原始采集文件、设备配置和模型权重均未随仓库发布。外部 SDK、模型和依赖遵循各自的许可。
