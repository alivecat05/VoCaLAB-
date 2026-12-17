"""MelBand Roformer 推理模块。许可证见本目录中的 LICENSE。

来源为 audio-separator 0.49.1 的 audio_separator/separator/uvr_lib_v5/roformer
https://github.com/karaokenerds/python-audio-separator
保留 attend.py 和 mel_band_roformer.py，用于 CPU 推理。后者移除了专用于其他
设备的依赖，并用公式计算单边频谱的频点数。rotary.py 直接调用
rotary-embedding-torch 0.8.8 的位置编码接口。
"""
