# Miniscope Apple Silicon Mac 客户端更新

[下载一次性通道接入包](https://github.com/zjm199502/miniscope_analysis_GUI/raw/refs/heads/mac-client-updates/Join-Mac-Channel.zip)。退出 CalciLume 0.5.0，解压 ZIP，运行其中的「接入 Mac 更新.command」，再打开 CalciLume。默认应用位置为 /Applications/MiniscopeAnalysis.app。接着选择「帮助 → 检查更新」，安装 Mac 构建 1 并重启。

本次更新修复 macOS 辅助功能查询期间的界面闪退。已接入的 Apple Silicon 客户端通过 latest.json 检查同一版本的 Mac 构建，原有的通用更新入口继续检查常规新版。

插件对应源码和重建脚本位于 Qt-plugin-source.zip。
