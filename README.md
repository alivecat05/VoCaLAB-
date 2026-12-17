# AliveCat VocalLab

从歌曲中提取人声，导出与原曲对齐的 **44.1 kHz / 24-bit WAV**。程序会跟踪人声的位置，识别尖锐杂音和重复片段。处理完成后，可以在本地试听页同步切换音轨。

## 快速开始 · Windows

1. 安装 64 位 [Python 3.12](https://www.python.org/downloads/windows/)，保留 `py` 启动器。
2. [下载源码 ZIP](https://github.com/alivecat05/VoCaLAB-/archive/refs/heads/main.zip) 并解压，把歌曲或文件夹拖到 **`Drop_A.cmd`**。首次运行会自动安装依赖并下载模型。
3. 在 `output` 下打开对应曲目的 `index.html`。选好音轨后，将 WAV 从同一起点导入 FL Studio 等音频工作站。

| 想要的效果 | 先听这条 |
| --- | --- |
| 清晰的单声道主声 | `A.wav` |
| 保留和声与空间感的立体声人声 | `Vocals.wav` |
| 压低高音采样，突出念白或说唱 | `A_Speech.wav`，可能削弱歌唱高音 |

## 两种处理方式

- **A · 本地分离**　`Drop_A.cmd` 使用 Kim Vocal 2 和 HTDemucs FT，再按固定规则清理。无需 API 密钥，模型下载后可离线使用。
- **B · GPT 调参**　`Drop_AB.cmd` 先生成 A，再由 GPT 根据分段统计提出参数，本地重跑并比较，输出 `B.wav`。自动模式需要 `OPENAI_API_KEY`，可能产生费用。只发送统计与调参记录，音频留在本地。未配置密钥时会保存调参请求，供手动回放。

建议先用 **A**。在 50 段音乐的配对测试中，B 的平均 SI-SDR 比 A 低 0.13 dB。可在试听页比较具体段落，再决定保留哪一版。

[安装与命令行 · Linux / Windows](docs/guide.md) · [Studio 去混响与外部分轨](docs/guide.md#模型选择与缓存) · [测试结果与复现](benchmark/README.md)
