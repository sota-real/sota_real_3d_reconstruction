# 附录：未进入主榜的实测方案

主文档每个环节只保留**按用途分档的前两名**（精度 / 速度 / 覆盖 / 密度 / 颜色）。
其余实测方案没有删除，完整报告移到这里，供追溯、特定场景选型与后续复测使用。

| 方案 | 环节 | 本机结论 | 未进主榜的原因 | 报告 |
|---|---|---|---|---|
| GLUEMAP | 位姿 | 14 张 2.66% / 0.84°，37.4 s（端到端），2.4 万 SIFT 点 | 精度 第三、速度慢一个量级、点云稀疏 | [../../methods/gluemap/](../../methods/gluemap/) |
| ABot-Recon | 位姿 | 7 张 5.91%；**14 张 29.10% / 71° 整段漂移** | 长序列失效，不能作为通用方案 | [../../methods/abot/](../../methods/abot/) |
| Depth Anything 3 | 位姿 / 深度 | **未实测**（1.64 GB 权重未到位） | 无本机数据，不能进榜 | [../../methods/da3/](../../methods/da3/) |
| NKSR | 表面 | **未实测**（wheel 源不可达） | 无本机数据，不能进榜 | [../../methods/nksr/](../../methods/nksr/) |

> 以上方案和其他方案一样放在 `methods/<name>/`，`method.json` 中 `status=appendix`。
> RIMLS 的实测数据保留在 [../../methods/meshlab/README.md](../../methods/meshlab/README.md) 的「已弃用」小节（p90 1.08%，表面破碎）。

## 重新进主榜的条件

1. 在 `data/images`（14 张）与 `data/images_lite`（7 张）上都有完整实测；
2. 至少一个维度进入该环节前两名，且其他维度不回退 > 10%；
3. 报告与原始指标 JSON 已归档到 `methods/<name>/results/`（`metrics.json` 供 `report` 汇总）。

判定口径见 [../../AGENTS.md](../../AGENTS.md) §4。
