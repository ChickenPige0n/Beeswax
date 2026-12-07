<div align="center">
  <img src="assets/icon.webp" width="84" alt="Beeswax 图标" />
  <h1>Beeswax</h1>
  <p>
    <strong>通话与录音，只保留<em>你的</em>声音</strong><br />
    面向 Windows 的本地离线虚拟麦克风——不只降噪，还能过滤旁人的说话声。
  </p>
  <p>
    <a href="README.md">English</a> · <strong>简体中文</strong> ·
    <a href="https://github.com/ChickenPige0n/Beeswax/releases/latest">下载</a>
  </p>
  <img src="assets/screenshot-zh.webp" width="820" alt="Beeswax 中文界面" />
</div>

## 你为什么需要这个？

普通降噪只能区分“人声”和“环境噪音”（风扇、键盘等），室友交谈、同事讲话或电视对白依然会被收进去。Beeswax 只需录制 6 秒个人声音样本，就能从混合收音中**只提取你的声音**。

| 房间里的声音 | 普通降噪软件 | Beeswax |
| :--- | :---: | :---: |
| 风扇、键盘、车流等噪音 | 过滤 | 过滤 |
| 室友、旁人交谈声 | 仍会漏入 | 过滤 |
| 电视、视频、外放对白 | 仍会漏入 | 过滤 |
| 你的声音 | 保留 | 保留 |

- **100% 本地离线**：声纹样本与麦克风音频全程不离开电脑，无需联网或登录。
- **开箱即用**：解压即可运行 `beeswax.exe`，无需额外配置环境。
- **双语界面**：一键切换 **English / 简体中文**。

## 功能示意

<p align="center">
  <img src="assets/pipeline-zh.webp" width="820" alt="Beeswax 从混合输入中提取目标人声的示意图" />
</p>

## 快速开始

1. **安装 [VB-CABLE](https://vb-audio.com/Cable/)** *（可选，仅用耳机监听时可跳过）*。
2. **下载并启动**：从 [Releases](https://github.com/ChickenPige0n/Beeswax/releases/latest) 下载 `beeswax-windows-x64.zip`，解压后打开 `beeswax.exe`。
3. **录制声纹**：在 **目标声纹** 卡片点击 **录制声纹**，安静环境下独自说话 6 秒（自动截取最清晰的 3 秒），点击 **试听** 确认。
4. **选择设备**：**物理麦克风** 选你的麦克风，**虚拟输出** 选 **`CABLE Input (VB-Audio Virtual Cable)`**（或耳机），点 **测试麦克风** 检查电平。
5. **开始过滤**：点击 **开始过滤**，随后在 Discord、Zoom、Teams、腾讯会议、OBS 或游戏中将麦克风设为 **`CABLE Output (VB-Audio Virtual Cable)`**。

## 常见问题

| 现象 | 处理方式 |
| --- | --- |
| 电平条无反应（`0x80070005`） | 打开 **设置 → 麦克风权限 ↗**，开启 *麦克风访问权限* 与 *允许桌面应用访问你的麦克风*。 |
| 出现回声或啸叫 | 直接监听时仅使用耳机（勿用音箱），并关闭 Windows 声音设置中的 *“侦听此设备”*。 |
| 声音听起来处理过度 | 按日常通话距离重新录制声纹，并关闭 Windows 麦克风属性中的 *“音频增强”*。 |

## 技术文档与致谢

- 架构、可选 NVIDIA CUDA 配置、命令行参数与源码构建：**[AGENTS.md](AGENTS.md)**（英文）
- 性能基准测试：**[docs/inference-performance.md](docs/inference-performance.md)**（英文）

基于 [MIT License](LICENSE) 开源。使用 [gpui-fast](https://github.com/longbridge/gpui-fast) (Apache-2.0)、[ort](https://github.com/pykeio/ort) 与 [ONNX Runtime](https://github.com/microsoft/onnxruntime) (MIT) 以及 [VoxLock](https://huggingface.co/arbazsiddiqui/voxlock) (Apache-2.0)。[VB-CABLE](https://vb-audio.com/Cable/) 为 VB-Audio 独立软件。