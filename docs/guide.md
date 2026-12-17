# 使用指南

[返回项目首页](../README.md)

## 命令行

在项目根目录打开 PowerShell。首次安装会下载 CPU 版 PyTorch 和分离模型所需的依赖。

```powershell
.\setup.cmd
$py = ".\.venv\Scripts\python.exe"
& $py run.py "D:\Music\song.mp3" --mode a --speech
& $py run.py "D:\Music\album" --out "D:\Vocals"
```

需要自动 GPT 调参时，在同一窗口执行以下命令。如果已有环境变量，跳过第一行和最后一行。不要把密钥写入脚本、仓库或录屏。

```powershell
$env:OPENAI_API_KEY = [Net.NetworkCredential]::new("", (Read-Host "API key" -AsSecureString)).Password
& $py run.py "D:\Music\song.mp3" --mode ab --advisor api --rounds 2 --speech
Remove-Item Env:OPENAI_API_KEY
```

Linux 参考环境为 x86-64、Python 3.12、CPU。以下示例安装 CPU 版 PyTorch。Windows 批处理未在 Windows 实机运行测试。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python run.py song.wav --mode a --speech
python run.py --help
```

### 模型选择与缓存

- 默认 `balanced` 使用 Kim Vocal 2 和 HTDemucs FT 人声专用权重，约 144 MiB。两条完整分轨按 55% 和 45% 混合，用来跟踪声像和形成分析基准。
- `--profile studio` 加入 UVR Vocal FT、FoxJoy、MelBand Roformer 与 DeepFilterNet3，适合尝试压回声和混响。模型目录共约 706 MiB，另需安装包。首个分支为 78% Kim 加 22% Vocal FT。去混响参考由 65% Roformer 干声和 35% 减去 FoxJoy 混响后的 Kim 组成。语音增强可能削薄低音，Studio 并非总有优势。BF16 慢或不兼容时加 `--fp32`。
- 执行 `python run.py --profile studio --download` 预下载全部权重。网络受限时可在其他机器运行后拷贝 `models` 目录。权重会校验 SHA-256。用 `--offline` 防止程序下载模型或调用 API。Windows 初装依赖需另行联网。
- `--models`、`--work`、`--out` 可改目录。`work/v1` 按解码 PCM 的 SHA-256 缓存推理结果，可复用 A 和 B。改网络、权重或预处理后请另设缓存目录。只使用自己生成的缓存。完整歌曲以数组在内存里处理，模型内部分块，建议逐首运行。内存不足时优先使用 balanced，关闭其他推理任务，超长现场录音可分段处理。CPU 线程数可用 `--threads 4` 设置。
- 外部分轨示例为 `python run.py mix.wav --stems primary.wav support.wav --mode ab --offline`。两条输入均为人声估计，须与原曲等长、采样对齐并保持原有增益。两者分别接到 Kim 和 Demucs 的位置，参数名 `demucs` 此时表示第二条分轨的比例。此接口适用于单曲、balanced。仅使用外部分轨时可安装 `requirements-separate.txt`。

### 不接 API 的 B 模式

每轮都可以把完整的 `request_N.json` 交给 GPT，让它按其中的 schema 输出一份纯 JSON 参数文件。手动模式和 API 模式共用同一个解析器、渲染器和回退判断。以下命令中 `plan1.json`、`plan2.json` 为两次返回值，放在当前目录。第二轮要使用第二条命令生成的新请求。

```bash
python run.py song.wav --mode ab --advisor manual
python run.py song.wav --mode ab --advisor manual --plan plan1.json
python run.py song.wav --mode ab --advisor replay --plan plan1.json --plan plan2.json --offline
```

### 处理流程与约束

1. `audioio.py` 和 `models.py` 解码、检查权重和缓存。推理由 `mdx.py` 和 `engines.py` 执行。
2. `spatial.py` 跟踪局部 Mid/Side 主轴和置信度，处理偏移、反相和短声道延迟。对宽和声、反相特效和多人合唱，单声道投影可能改变音色。保留 `Vocals.wav` 作对照。
3. `spectral.py` 用时频局部峰值、谐波关系与第二个模型的支持度，建立窄带尖音和瞬态的衰减建议。`repeats.py` 在人声和伴奏估计里分别找重复片段，校验波形对齐和局部相干性，谨慎抑制泄漏。曲式重复、移调翻唱或节奏相似不等于波形重复。
4. `pipeline.py` 生成可独立混合的处理分量。约每 8 秒形成一个区间，最多 64 段，段间约 280 ms 交叉淡化。固定算法按声像和两模型一致性控制清理强度。B 复用这些分量，逐段改变第二模型比例、声像聚焦、分歧抑制、尖音及重复残留处理、去混响和语音增强。每轮从 A 的参数重新开始。B 不改写程序或模型权重。
5. `harness.py` 通过 [Responses API](https://developers.openai.com/api/docs/guides/structured-outputs/) 接受有范围限制的 JSON。默认 `gpt-5.4-mini`，可用 `--model` 或 `VOCALLAB_GPT_MODEL` 指定支持结构化输出的模型。`--rounds` 可选 1 到 4。每轮仅发送分段统计、参数和此前调参记录，设置 `store=false`。音频、歌词、文件名、路径和参考分轨留在本地。不要在调参理由里写敏感信息。建议用 `request_N.json` 核对发出的数据。
6. 无参考评分同时考虑高置信频谱的变化、低置信残留、疑似干扰相关性和音节断续。分数提高超过 0.01 且各段均通过损失、断续、音量和局部得分检查才会采纳。无改善时 `B.wav` 可与 `A.wav` 相同。检查 `report.json` 的 `winner`，0 代表 A。网络错误、拒答、越界参数会停止调优并记录失败。已导出的 A 保留。
7. `--speech` 可选输出 `A_Speech.wav` 和已生成 B 对应的 `B_Speech.wav`。它学习局部高音切片频谱，通过低频声体、窄峰和持续性抑制哨音及高音采样。此步骤在候选评估后执行，可能误删歌唱高音或损伤辅音。一般歌曲先听普通版。

页面上的事件数为算法检测结果，长事件可能跨块计数。代理分仅用于同曲筛选，不表示纯净度百分比。听感特别关注弱声、真假声切换、混响尾音和间奏漏鼓。极端失真、与主唱同音区的采样和被掩蔽的词不能保证还原。

## 测试和来源

在项目根目录执行 `python -m unittest discover -s tests`。音乐评测复现见 [benchmark](../benchmark/README.md)。

- [UVR 模型](https://github.com/TRvlvr/model_repo/releases/tag/all_public_uvr_models) 和 [MDX 参数](https://github.com/TRvlvr/application_data/blob/main/mdx_model_data/model_data.json)
- [Demucs](https://github.com/facebookresearch/demucs) 和 [DeepFilterNet-rs](https://github.com/di-osc/DeepFilterNet-rs)
- [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) 和 [去混响配置及权重](https://github.com/nomadkaraoke/python-audio-separator/releases/tag/model-configs)

`roformer_net` 保留从 audio-separator 0.49.1 精简的 CPU 代码与原 MIT 许可。第三方代码、权重和测试音乐各有自己的授权条款，分发或商用前请分别核对。
