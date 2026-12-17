# 本地复现 50 组人声分离测试

这些样本来自 SiSEC18-MUS 的公开片段包，选用 MUSDB18 的全部 50 首测试曲目，每首一段。在项目根目录执行下列命令。脚本需要 Python、NumPy、SoundFile，以及系统 FFmpeg 或 imageio-ffmpeg。项目的 `requirements-separate.txt` 包含所需 Python 依赖。

## 准备输入

联网下载约 147 MB，自动校验并解码。请把数据目录放在项目外，预留约 400 MB 空间。

```bash
python benchmark/prepare.py ../bench/ref --download
```

如果已经有 [MUSDB18-7-STEMS.zip](https://github.com/sigsep/sigsep-mus-db/releases/download/v0.4.0/MUSDB18-7-STEMS.zip)，也可以完全离线准备数据。

```bash
python benchmark/prepare.py ../bench/ref --archive ../MUSDB18-7-STEMS.zip
```

两条命令任选一条。脚本只创建新目录，已有输出时会退出。解码前会核验压缩包 SHA-256。

```text
365f66acffc57282e474a4c24b32afec3678258c50b8d45646ac849b0a287df3
```

脚本按压缩包中 `test/*.stem.mp4` 的文件名升序编号。官方将片段包标为 7 秒。本次使用的测试片段取每路前 299,880 帧，即 6.800 秒，去掉末尾 AAC 补齐样本。输出为双声道、44.1 kHz、32 位浮点 WAV，保留原始电平。50 对合计覆盖 340 秒音乐。

| 输出路径示例 | 用途 |
| --- | --- |
| `../bench/ref/all/01/mix.wav` | 原始混音，音频流 0，分离器的唯一音频输入 |
| `../bench/ref/all/01/vocals.wav` | 对齐的参考人声，音频流 4，仅用于评分和描述测试条件 |
| `../bench/ref/all.csv` | 重算的逐曲统计，编号为 01 至 50 |

## 怎么看测试样本

本目录内的 [all.csv](all.csv) 记录了本次解码的统计量。[meta.csv](meta.csv) 按相同编号列出曲名、曲风、来源、原曲授权标记和人声活动区间。曲风取自 SigSep 曲目表，含流行与摇滚 36 段、电子 4 段、重金属 4 段、说唱 3 段、雷鬼 2 段和单列摇滚 1 段。不同 FFmpeg 版本的浮点解码结果可能有微小差别。

| 字段 | 含义 |
| --- | --- |
| `vocal_dbfs`、`mix_dbfs` | 双声道所有采样的均方根电平，单位 dBFS，以 1.0 为满幅 |
| `vocal_to_other_db` | 参考人声与“混音减去参考人声”的能量比，单位 dB。原始流分别经过 AAC 编码，差值只是伴奏的近似 |
| `mix_side_to_mid_db`、`vocal_side_to_mid_db` | 左右声道之差与之和的能量比，单位 dB。正值表示侧声道能量更高 |
| `vocal_windows_200ms` | 按时间排列的 34 位字符串。每 0.2 秒无重叠分窗，参考人声高于 −42 dBFS 且相对同窗混音高于 −20 dB 时记 1 |
| `vocal_pct`、`vocal_active_s` | 满足上述阈值的时间占比和区间，区间端点以秒计。只用于描述样本，弱声和混响可能影响判定 |

适合单独复查的样本包括侧声道突出的 05 和 40、人声居中的 17、人声比伴奏低约 11 dB 的 25，以及人声间歇出现的 28 和 29。官方勘误还提到 02、12、13、29 的整曲可能存在分轨归类或混音问题。短片段无法全面检验整曲结构、长期重复或长时间运行时的内存占用，曲风分布也偏向流行与摇滚。

## 数据出处与许可

- Fabian-Robert Stöter、Antoine Liutkus、Nobutaka Ito（2019），[SiSEC18-MUS 7s Excerpts](https://doi.org/10.5281/zenodo.3270814)。[DataCite 记录](https://api.datacite.org/dois/10.5281/zenodo.3270814) 将该片段数据集标注为开放访问、[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
- [SigSep 官方配置](https://github.com/sigsep/sigsep-mus-db/blob/master/musdb/configs/mus.yaml) 给出了下载地址和音频流编号。[MUSDB18 说明与勘误](https://sigsep.github.io/datasets/musdb.html) 说明了完整数据集的学术用途及各来源权利限制。
- [SigSep 原曲清单](https://github.com/sigsep/website/blob/master/content/datasets/assets/tracklist.csv) 将其中 48 首原曲标为 Restricted，另外 2 首（41 和 42）标为 [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)。本项目仅提供代码、曲目信息和测试统计，不含测试压缩包、录音、参考人声或分离音频。下载后请在本地评估，另行发布或作商业用途前请核对相关权利和适用许可。

## A 和 B 的配对结果

在根目录执行以下命令。请用尚未创建的结果目录。初次运行需要下载 balanced 的两份模型，已提前下载时可加 `--offline`。没有联网调用 GPT。脚本载入 [plans.json](plans.json) 里保存的逐段方案，按照实际渲染和回退逻辑重跑，最后读取参考轨评分。

```bash
python benchmark/compare.py ../bench/ref ../bench/results
python benchmark/compare.py ../bench/ref ../bench/results --score-only
```

这是开发期压力测试。每段单独解码并独立推理。运行 A 后，测试人员将分段统计交给 ChatGPT，获得第一轮参数。第二轮再提供候选音频的残留、损失、断续和风险标记，供 ChatGPT 修订。两轮均从默认参数开始，参考分轨不进入控制器。本次采用手动 JSON 交互。自动化测试覆盖了模拟 API 响应和参数回放，尚未验证真实 API 调用。该结果不代表某个 API 型号的性能。开发中曾用部分样本（含 05、09、18）检查频谱保护，不能视为独立盲测集。

| 被测音频 | 对齐的参考 | SI-SDR 均值 | SI-SDR 中位数 |
| --- | --- | ---: | ---: |
| 立体声混音 | 立体声人声 | −5.279 dB | −4.586 dB |
| 共用立体声 Vocals | 立体声人声 | 9.342 dB | 9.868 dB |
| 混音 Mid | 人声 Mid | −5.436 dB | −4.525 dB |
| A 固定主声 | 人声 Mid | 8.915 dB | 10.075 dB |
| B 调参主声 | 人声 Mid | 8.787 dB | 10.101 dB |
| 同一首的 B 减 A | 逐段差值 | −0.128 dB | −0.029 dB |

每路先移除直流分量，取参考信号对估计信号的最小二乘投影，再计算投影与误差的能量比。立体声两路共用一个缩放系数。Mid 表示左右声道的算术平均值。逐段等权，指标越高表示与所选参考越相似。参考是全人声，可能包含和声和混响，无法精确衡量干声主唱。特别是 05 的声道反相很强，恢复侧声道可能反而降低与 Mid 的相似度。

- 共用立体声相对原始混音的逐段提升中位数为 14.475 dB。两组分数的中位数之差与逐段差值的中位数定义不同。
- B 在 46 段采用了新参数，4 段退回 A。与 A 相比，13 段提高、4 段相同、33 段降低。若以 ±0.1 dB 为统计区间，1 段提高超过 0.1 dB，13 段下降超过 0.1 dB，其余 36 段落在区间内。这个区间用于描述数值，不是可闻阈值。
- 05 的 B 比 A 低约 2.08 dB。28 与 25 的立体声人声评分也低于 0 dB。对于弱声、宽声场和多人采样，需要同时试听 Vocals、A 与 B。无参考分数在样本里并不稳定预测 SI-SDR。
- 50 段均输出 299,880 帧，检查了有限值和峰值。复用神经网络缓存回放，所得 CSV 与首次评测逐字节一致。跨平台或重新推理后可能有微小差异。详见 [scores.csv](scores.csv)。

## 另外三首网上下载的音乐

使用 balanced 对下表前两首整曲和第三首 48 kHz 节选分别跑完 A 和两轮 B。没有独立参考轨，观察时长、残留和试听，不纳入上表。音源依 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) 署名。原作经解码、重采样、截取及人声分离，仅作本地验证。原作者未参与或背书本工程。

| 作品 | 处理范围 | 检查位置 |
| --- | --- | --- |
| [Robbero · ccMixter Nation (remix)](https://ccmixter.org/files/Robbero/48769) | 全曲 179.49 秒 | 女声念白 110–118 秒，器乐段 57–65 秒 |
| [Kwame (DjiZ) feat. Clarance Boddyker · HOODDY SWEATER Clarance Boddyker remix by DjiZ](https://ccmixter.org/files/djiz/20066) | 全曲 81.74 秒 | 说唱 11.25–22.7 秒，开头 0–10.8 秒 |
| [Stefan Kartenberg feat. Azoora · Too Late](https://ccmixter.org/files/JeffSpeed68/51988) | 原曲 72–87.2 秒 | 48 kHz 转 44.1 kHz，密集伴奏下的演唱 |

在选定器乐段，第一首 A 和 B 的输出均约 −73.27 dBFS RMS，第二首为 −82.21 和 −84.72 dBFS RMS。输出电平受峰值保护影响，低电平不代表人声保真。试听与公开样本的版权信息见各自来源。本目录不包含任何音乐文件。
