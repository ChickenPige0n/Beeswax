# Beeswax

<p align="center">
  <img src="assets/icon.png" width="88" alt="Beeswax 图标" />
</p>

<p align="center">
  <strong>面向 Windows 的本地目标说话人虚拟麦克风</strong><br/>
  在通话与录音中只保留<em>你的</em>声音——100% 离线运行，无需上传云端。
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

<p align="center">
  <img src="assets/screenshot-zh.png" width="820" alt="Beeswax 中文界面" />
</p>

---

## 功能简介

Beeswax 会实时采集你的物理麦克风音频，分离并只保留**已录入的个人声纹**，再将纯净人声输出到虚拟麦克风（如 **VB-CABLE**）或直接输出到耳机监听。

- **只保留你的声音**：有效抑制背景交谈、室友说话、电视声以及环境噪音。
- **100% 本地离线与隐私保护**：全部处理均在本地电脑完成，你的声纹与麦克风音频绝不离开设备。
- **开箱即用**：Release 压缩包已内置 ONNX Runtime 与语音模型——解压即可运行 `beeswax.exe`。
- **双语界面**：内置 **English** 与 **简体中文（`中文`）** 界面，支持一键切换。

---

## 快速开始

1. **安装 VB-CABLE（可选，用于语音/会议软件）**  
   如果希望在 Discord、Zoom、Teams、腾讯会议、OBS 或游戏语音中将 Beeswax 作为麦克风使用，请下载并安装 [VB-CABLE](https://vb-audio.com/Cable/)。*（若仅通过耳机直接监听，可跳过此步。）*

2. **下载并启动**  
   从 [Releases](https://github.com/ChickenPige0n/Beeswax/releases/latest) 下载 `beeswax-windows-x64.zip`，解压到任意目录，双击运行 **`beeswax.exe`**。

3. **录制个人声纹（6 秒）**  
   在 **目标声纹** 卡片中点击 **录制声纹**，在安静环境下独自自然说话 6 秒。Beeswax 会自动截取最清晰的 3 秒片段。点击 **试听** 可回放确认效果。

4. **选择音频设备**  
   在底部的音频路由栏中，左侧选择你的 **物理麦克风**，中间 **虚拟输出** 选择 **`CABLE Input (VB-Audio Virtual Cable)`**（或选择耳机进行直接监听）。点击 **测试麦克风** 可检查输入音量电平。

5. **开始过滤**  
   点击 **开始过滤**，然后在 Discord、Zoom、Teams、腾讯会议或 OBS 中将麦克风输入设备设为 **`CABLE Output (VB-Audio Virtual Cable)`**。

---

## 使用提示与常见问题

- **麦克风电平条没有反应**：点击 **测试麦克风**。如果 Windows 拒绝访问麦克风（`0x80070005`），请点击右上角 **设置** 并打开 **麦克风权限 ↗**，确保已开启 *麦克风访问权限* 以及 *允许桌面应用访问你的麦克风*。
- **出现回声或啸叫**：直接监听时请务必佩戴耳机（切勿使用外放音箱），并关闭 Windows 声音设置中的 *"侦听此设备"*。
- **获得最佳音质**：录制声纹时请保持日常通话时的距离与音量；如果声音听起来处理过度，建议关闭 Windows 麦克风属性中自带的“音频增强”功能。

---

## 从源码构建与技术细节

项目架构、DSP/ONNX 推理流水线细节、可选的 NVIDIA CUDA 配置、命令行参数以及源码构建说明请参阅 **[AGENTS.md](AGENTS.md)**（英文）。

---

## 开源协议与致谢

Beeswax 基于 [MIT License](LICENSE) 开源发布。

本项目构建于 [gpui-fast](https://github.com/longbridge/gpui-fast)（Apache-2.0）、[ort](https://github.com/pykeio/ort) 与 [ONNX Runtime](https://github.com/microsoft/onnxruntime)（MIT），以及 [VoxLock](https://huggingface.co/arbazsiddiqui/voxlock) 目标说话人分离模型（Apache-2.0）。[VB-CABLE](https://vb-audio.com/Cable/) 是 VB-Audio 提供的独立产品。
