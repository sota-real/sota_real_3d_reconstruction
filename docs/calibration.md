# 相机标定（内参）对比

> 环节定位：标定是整条流水线的**输入**。前馈模型（VGGT-Omega / ZipMap）会顺带预测内参；Any3R 把内参当**输入**；
> COLMAP 用 BA 联合求解。本页比较它们在同一批 14 张影像上的表现，并给出「没有标定怎么办」的结论。

## 结果

全部换算到**原图像素**（6220×4141），视场角按针孔模型 `2·atan(W/2/fx)` 计算。

| 方案 | 内参来源 | fx (px) | fy (px) | 水平视场 | 垂直视场 | 焦距误差 vs COLMAP | 备注 |
|---|---|---:|---:|---:|---:|---:|---|
| **COLMAP（14 张）** | BA 标定 | **3430.4** | 3430.4 | 84.39° | 62.23° | 0.00% | 参考；`SIMPLE_RADIAL`，k₁ = 0.00136 |
| **VGGT-Omega（14 张）** | 模型预测 | 3438.9 | 3430.9 | 84.25° | 62.22° | **+0.25%** | 主点固定在图心 |
| VGGT-Omega（7 张） | 模型预测 | 3437.9 | 3434.9 | 84.27° | 62.16° | +0.22% | 帧数减少几乎不影响内参 |
| COLMAP（7 张） | BA 标定 | 3421.4 | 3421.4 | 84.54° | 62.36° | −0.26% | 与 14 张版差 0.26% |
| **Any3R + COLMAP 标定** | 输入 | 3430.3 | 3430.3 | 84.39° | 62.23° | −0.00% | 标定直接作为输入 |
| **Any3R（无标定，猜 84°）** | 输入 | 3454.0 | 3454.0 | 84.00° | 61.88° | +0.69% | 只给水平视场角 |
| ZipMap（14 张） | 模型预测 | 3384.6 | 3331.1 | 85.16° | 63.73° | −1.33% | fx/fy 不相同（-1.6%） |

> GLUEMAP（−4.80%）、ABot-Recon（无内参输出）、DA3（未实测）未进主榜，见 [appendix/](appendix/)。

原始数据：[metrics/raw/calibration.json](metrics/raw/calibration.json)

## 结论

1. **前馈模型的内参可以直接用**：VGGT-Omega 与 BA 标定只差 0.25%（≈ 8.6 px 焦距，视场差 0.14°），对本项目的重投影 / 表面重建没有可见影响。
2. **Any3R 对标定输入不敏感**：完全没有标定、只猜一个 84° 水平视场时，焦距误差 0.69%，位姿指标几乎不变（5.12% → 5.08%）。
   这意味着在「没有 EXIF、没有标定板」的现场采集里，Any3R 可以零配置启动。
3. **GLUEMAP 的内参最不可靠**（−4.8%，见 [../methods/gluemap/README.md](../methods/gluemap/README.md)），因为它把内参作为优化变量并受网络输入分辨率影响；用它出表面时需要先重标定。
4. **本数据是轻畸变针孔**（k₁ ≈ 0.0014）：所有前馈模型都假设针孔，误差可忽略；换成鱼眼必须改用 Any3R，或先做去畸变再送给其他模型。

## 用法

```bash
# 1) 打印标定对比表（读取重建缓存 + 各方案导出的 npz）
uv run sota-real-3d-reconstruction calibration

# 2) 重新跑 14 张 COLMAP 以取得完整相机模型（含畸变），并导出 Any3R 的 cameras.json
uv run sota-real-3d-reconstruction calibration --export-any3r --refresh-colmap
#    -> methods/colmap/outputs/colmap_cameras.json

# 3) 用标定跑 Any3R；或不给标定、只猜视场
uv run sota-real-3d-reconstruction baseline any3r --camera colmap --calib methods/colmap/outputs/colmap_cameras.json
uv run sota-real-3d-reconstruction baseline any3r --camera fov --hfov 84
```

`cameras.json` 按图像名索引，每条为 `{"model": "SIMPLE_RADIAL", "width": 6220, "height": 4141, "params": [f, cx, cy, k1]}`，
经 `any3r.cameras.from_colmap` 转成 Any3R 的相机对象；`--camera fov` 走 `any3r.cameras.from_fov`（垂直视场由水平视场按宽高比换算）。
