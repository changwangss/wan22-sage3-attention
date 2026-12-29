# MiniMax H3 实验版本记录

按 [runs.csv](runs.csv) 的 backend 查找版本。同一个 backend 在该表的所有行共用下面的记录。视频由 backend、case、seed、frames 和 MP4 SHA-256 标识。A 至 F 对应 seed 1101、TP=2 的六组计划。表内数量仅统计已发布的 59 条视频。

BF16 三项指 BF16 Exp、BF16 Row Sum 和 BF16 模拟 K64 累加。C–F 均关闭 QK HMT。D、E 的 P 使用 Group 512 Dynamic Max 融合内核，启用 rowbf 和 `num_stages=1`。C、F 的 P 保持 Group 16。

|组别|Attention 配置|backend|已归档|能核实的运行代码|首次公开的复现代码|
|---|---|---|---:|---|---|
|A|Native SageV3|native|9|SageAttention 源码基线 [d1a57a5](https://github.com/thu-ml/SageAttention/commit/d1a57a546c3d395b1ffcbeecc66d81db76f3b4b5)，本机构建有编译选项调整|[d827e6b][original]|
|B|Native SageV3 + BF16 三项|native-bf16|9|18 份 rank 记录均指向 [SageAttention 066c7a9](https://github.com/changwangss/SageAttention/commit/066c7a99ed1375de80b5d1f0b7169aeee03d14af)，扩展摘要见下表|[d827e6b][original] 和 [原生检查器 d223e0d](https://github.com/changwangss/SageAttention/commit/d223e0dc9ef2b16fe5c7f2dddc11d05cc703ee4a)|
|C|NVFP4 E5M3 + BF16 三项|e5m3|9|本地 precision_only.py|[d827e6b][original]|
|D|NVFP4 E5M3 + BF16 三项 + P512 + V|pv-p512|1|本地 exact32.py，033、243 帧、Dynamic Max|[e347847][p512]|
|E|NVFP4 E5M3 + BF16 三项 + P512 + V + Disable Q Smooth|暂无独立 CLI|0|已验证 D 的内核关闭 Q Smooth 后的输出，尚未生成视频。旧 `pv-no-q` 使用 Group 16|[e347847][p512] 内核，设 `q_smooth=False`|
|F|NVFP4 E5M3 + BF16 三项 + V + Disable Q Smooth|v-only-no-q|0|[0737c4a][f] 已跑内核测试，尚未生成视频|[0737c4a][f]|
|其他|BF16 cuDNN SDPA|bf16|9|PyTorch cuDNN SDPA|[d827e6b][original]|
|其他|NVFP4 E5M3 + BF16 三项 + HMT + P16 + V|hmt-pv、hmt-pv-no-q|18|本地 sage3_e5m3_quality.py 和 hadamard.py|[d827e6b][original]|
|其他|NVFP4 E5M3 + BF16 三项 + P16 + V|pv、pv-no-q|4|本地 sage3_e5m3_quality.py，无 HMT|[d827e6b][original]|

最初 58 条和后续 1 条动态版使用独立脚本生成。当时未在视频目录中记录本仓库的运行 HEAD，因此只列已知的源码版本、文件摘要和之后的复现提交。下面的 SHA-256 来自归档文件或随实验保存的清单。P512 Fixed Max 1.0 是报告中的额外对照，未计入 runs.csv。

|用途|归档文件|SHA-256|
|---|---|---|
|B|fp4attn_cuda 扩展| `c1ed88a09157a1f752c08a1d6ef4d2e79e8488661ac6051dbd3a57bb13d464f9` |
|C|precision_only.py| `2598547dab92898e4e27ca2c245b3d5452c2a7fd2492928ac660dec1940253f6` |
|D|exact32.py| `7bbe5651bc3be3725e4b9df3faa2f4522b705a8f6b5fda561b1a53842e765ff2` |
|P512 固定版|fixed512.py| `da6e3c297392ded5e9324a5f2cb801c9cce5e01a844da2b8b776cc2148adad34` |
|P512 两组|generate.py| `c95467d52691b097758e7f40caf2e02e9b2b8bcdf30e5fd7b693a8dd04f6e5f2` |
|Group 16 的 +P +V|sage3_e5m3_quality.py| `9b26cfdbb234a89cfa4008c5fe866e262b00f82089fe46f21377d878c3272a90` |
|HMT|hadamard.py| `13253858092bd2dd66a6694b73b31c86a09de9aa635fe4ff0d4d9c491d80128b` |

## F 的实测范围

实际内核测试提交为 `0737c4abaded988aeea438b5a87e60f9c326f3f9`，工作区已跟踪文件无修改。e5m3.py 的 SHA-256 为 `aebaa300942edf0031d54a212d8e8d9fb50f39cd79fa5f9a32ba7575db14801c`。

- [check_v_only.py](check_v_only.py) 在长度 2、513、2049 检查了非单位均值补偿、尾部遮罩和跨 16 个 tile 合并。
- 033 首个去噪步的调用 1、2、13、26、52，取 rank 0 的 4 个头，输出形状正确且全部有限。序列长度为 72 或 68274。
- 同一提交通过原精度测试和 P512 的 5 份归档输入回归。以上均为内核测试。9 条 F 视频只列在运行计划中。

## 后续运行如何查 commit

每条新视频的两个 rank 分别保存 `source-0.json` 和 `source-1.json`，记录本仓库 HEAD、已跟踪文件是否修改及相关脚本和已加载模块的 SHA-256。外部依赖的摘要只标识相应文件。两个 rank 的来源必须一致。运行结果的 `rank0.json`、`rank1.json` 和验证导出的 CSV 也记录 commit、dirty。dirty 为 true 时要同时保留本地改动和文件摘要。缺少 Git 信息时字段为空，不能据此推断运行提交。

[original]: https://github.com/changwangss/wan22-sage3-attention/commit/d827e6b755d3c24037986ec0992193c2f3d67ab9
[p512]: https://github.com/changwangss/wan22-sage3-attention/commit/e347847b7dc0d4e7f48ac5184b6c668dd5aab387
[f]: https://github.com/changwangss/wan22-sage3-attention/commit/0737c4abaded988aeea438b5a87e60f9c326f3f9
