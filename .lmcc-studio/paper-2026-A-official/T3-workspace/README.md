# T3 工作区说明（Rich 按需导入）

官方题面写明：以 **Rich** 开源项目（MIT）的固定提交
`fc41075a3206d2a5fd846c6f41c4d2becab814fa` 为初始源码，考试环境另提供 `AGENTS.md`，
保留 `README` 与 `LICENSE`，未挂载 `imgs/` 图像目录。

本练习包**不内置** Rich 源码（体积与许可证分发需单独确认），需要时自行获取：

```bash
git clone https://github.com/Textualize/rich.git rich
cd rich
git checkout fc41075a3206d2a5fd846c6f41c4d2becab814fa
```

或直接下载该提交的压缩包：

```bash
curl -L -o rich.tar.gz \
  https://codeload.github.com/Textualize/rich/tar.gz/fc41075a3206d2a5fd846c6f41c4d2becab814fa
tar xzf rich.tar.gz
```

准备练习环境：

1. 把 Rich 源码放到 `T3-workspace/rich/`（或任意目录，作为 Agent 的工作区）；
2. 保留 `README.md`、`LICENSE`，不要提交 `imgs/`；
3. 可自行写一份 `AGENTS.md` 描述项目结构与验证命令（官方 `AGENTS.md` 未随 PDF 公开）；
4. 用 `python -c "import rich; ..."` 验证“只导入某功能时是否加载了目标模块”，
   例如检查 `sys.modules` 中是否出现 `configparser`、`json`、`fractions`、`inspect`。

> 本题是 `agent` 题型：`.lmcc` 只提供题面；真正的作答需要在云端 Agent 中进行，
> 本地只能阅读题面、准备源码和自测。
