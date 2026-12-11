# vggt_omega

VGGT-Omega 多视图重建 + COLMAP 对照，所有只在本机直跑的内容都放在这个目录。

## 目录

```text
vggt_omega/
├── download.sh              # 下载权重到 /home/hrzn/D/models/pipline_3D/VGGT-Omega
├── setup_env.sh             # 创建 .venv、clone 上游仓库、安装依赖
├── test.sh                  # 冒烟测试（默认 VGGT + 无窗口 + 输出到 outputs/）
├── scene_reconstruction.py  # 推理 / 可视化 / GLB 导出入口
├── samples/images/          # 14 张工业机房样例图
├── samples/images_lite/     # 轻量样例图
├── outputs/                 # GLB、截图等运行产物
├── third_party/vggt-omega/  # 上游仓库（editable 安装，无法打包进镜像）
└── .venv/                   # Python 3.12 运行环境
```

## 使用

```bash
./download.sh        # 首次：下载权重（约 6GB）
./setup_env.sh       # 首次：准备 .venv 与上游仓库
./test.sh            # 冒烟测试
```

常用参数：

```bash
./test.sh --method both            # VGGT + COLMAP
./test.sh --method colmap
./test.sh --surface --glb auto     # Poisson 表面重建并导出 GLB
./test.sh --images a.jpg b.jpg --glb outputs/scene.glb
```

## 说明

- 权重默认路径：`/home/hrzn/D/models/pipline_3D/VGGT-Omega/vggt_omega_1b_512.pt`。
- 两种方法都只恢复到相似变换，输出尺度未知；RTX 3090 上 14 帧的准备时间约 15.1 秒
  （import、建模型、读权重、预处理），预热后 14 帧前向约 1.2 秒。
- COLMAP 依赖 `pycolmap`，已包含在 `.venv` 中。
- 默认测试使用 `--no-show`，不会打开 Open3D 窗口；需要交互查看时去掉该参数。
