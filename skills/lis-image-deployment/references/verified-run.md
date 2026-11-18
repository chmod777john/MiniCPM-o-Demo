# 2026-11-17 全量构建与 LIS 记录

记录更新：2026-11-18。以下 ID 是历史定位参考，不是下一次部署的固定输入；运行状态必须实时查询。

## 物料与证据

| 项目 | 本次实际值 |
|---|---|
| HF | `fc@528cb102868278f276d99a562a67c8912eee8996` |
| Accel | `hf-fc-accel@93c5b7dc871a1b0805fedd83c5647c3037d25cd2` |
| Demo | `demo-adapter-fc@4ea57df1f6d953e52e4c734cd6dc72c5e8fe83c5` |
| 原 Dockerfile SHA256 | `74fba6a82174ce30c34c0d9239421eddea0219a32b9bf901494929f24a8602ed` |
| Pro5000 主机 / 目录 | `tke-pro5000-9` / `/data/weihongliang/o5-lis-from-scratch-20261117` |
| 本机证据 | `/user/weihongliang/deploy-runs/20261117-pro5000-lis-from-scratch` |

证据目录中的 `materials.json` 记录全量路径、SHA、打包文件与 mobile 构建哈希；`build-receipt.json` / `build-checks.json` 记录镜像、环境和 CPU 门；`lis-image-receipt.json` / `lis-template-receipt.json` 记录资产及模板；`lis-probe-blocker.json` 记录真实请求的阻塞。原命令见 `RUNBOOK.md`、`build.sh`、`publish.sh`、`probe-run.sh`。`runtime/` 存放原始日志和回执。

## 构建和上传已完成

- 原始全量 Dockerfile 与 Gateway role Dockerfile 均未修改；从固定 Python 基础镜像全新安装 Debian、CUDA、137 个 Python 包。
- 复用经哈希验证的原始下载包和此前固定源码编译的 native wheel；本次未重编译这些 wheel，未从旧 site-packages 恢复环境。
- 原 CUDA 编译检查、14 项 CPU 检查通过。metadata 例外仍保留，没有声称严格 `pip check` 通过。
- frontend assembler 首次发现两个 tracked 生成文件变化；用户确认后提交 Demo `4ea57df1`，再次生成稳定。没有跳过源码检查。
- 第一次构建发现部分 wheel 是指向构建 mount 外的 symlink；复制实际字节并核对哈希后重新完整构建成功，没有修改配方或依赖。

| 组件 | Worker | Gateway |
|---|---|---|
| 本地镜像 | `localhost/o5-worker:full-20261117-4ea57df1` | `localhost/o5-gateway:full-20261117-4ea57df1` |
| 本地镜像 ID | `3e9af807611c4579a0d5772eeb0c1ada56be0a2540ecf6d965e81764530e017c` | `7f88ec7b8ff185797e6eb1e26b2733536ff6ce32936596c88e0764a4776d4c76` |
| LIS dev 资产 UUID | `5da00c42-b3f9-413c-9745-dbcf597f8173` | `4ce3685d-9f48-44e1-840e-e893e5fbe441` |
| Registry digest | `sha256:c77bfdce611725e7f25170526d4d47bff7b819551250db2e7dae2a48f1151404` | `sha256:b44a745073b027f47d82c77f89e9f402b59624537df1eb7fc7af4022f70743f2` |

本地镜像 ID 与推送后的 registry manifest digest 不必相同；取值分别来自 build / LIS 回执。

## LIS 启动结果及未通过项

- 基座：`86fff1be-e0f2-4522-a116-8a20cdf477d3`，`o5-external-hf-prebuilt-20261016-r1-base`。
- 模板：`afcc66b9-4a83-46b3-bf28-e226cddf50e0`。
- 服务：`a5fa21ac-d501-463a-a816-781d11af6cfb`。
- 平台 served model：`o5-full-pro5000-20261117-4ea57df1`。
- 集群 `cls-gwkegbyv`，`runtime_provider=legacy`，1 Worker / 2 张 Pro5000。
- 复用现有权重 `minicpm-o5-live9045-iter500`，UUID `3b6cc6af-d725-437d-988a-b2a11999776a`；未上传新权重。新节点首次下载约 75 GB。
- 2026-11-17 检查时 Running/Available，Gateway 健康且 1 idle Worker 持续刷新注册。该服务当时仍保留；重试前查现状，不能重复创建。

真实音频／视频 probe 各发送 12 Unit 的计划被握手阶段阻断：

```text
/status: gateway_healthy=true, idle_workers=1
/v1/models: {"object":"list","data":[]}
error: model_required — The model query parameter is required
```

原 probe fixture 的 URL 没有 `model`；LIS 镜像 entrypoint 的旧 registrar 也没有 `model_id/model_info`。新 Gateway 因此没有完整模型目录。只给 URL 加参数不能证明问题已解决。

`proposed-gateway-env.json` 仅保存拟议的 `GATEWAY_SINGLE_MODEL_ID=o5-full-pro5000-20261117-4ea57df1`，尚未应用。平台可能剥离外部 model 参数的情况还需要核对单模型省略选择机制。没有因此修改 Dockerfile、镜像或平台配置。

另外，生成的 `service-a5fa21ac.bj.infer.modelbest.co` 从外部超时，平台自测也超时；内网 Gateway 可达。公开路由与模型身份是两个独立的待验项。Worker 还有 `Dense causal prefill unavailable; retaining original attention: prebuilt artifact unavailable` 警告，说明 native CPU 导入成功不能证明新 Accel 在 GPU 上启用了该优化。

后续真实 probe 可参考证据目录的 `probe/ordinary_speech_probe.py` / `api-payloads-speech.json`，但需要先修复模型选择、确认输入协议和目标端点。原 probe 不能不改 URL 就宣称适用新 Gateway；保存原 fixture，另留新配置与运行回执。真实验收要求实际会话、有效有限非零音频、Unit finalize 与正常 close；公开入口另验。不要把 fake Worker 或 CPU probe 结果算作模型推理通过。

## 已停止的旧 minicpm-o5-realtime 服务

2026-11-18 通过 `lisctl service status` / `template list` 只读核对：

- Service `aad452eb-3347-4118-8f77-8de4c3f56e6a`，Stopped；停止时间 2026-11-17 14:11:08 UTC（北京时间 22:11:08）。
- 模板 `1d0c6a57-af29-42f4-b64f-ed5a7d653df6`，`o5-premerge-20261109-exact9045-r1`。
- served model `minicpm-o5-realtime`，legacy / `minicpm_o_realtime_direct`。
- 2 Worker，各 2 Pro5000；Gateway 1 个；权重与本次相同。
- Worker 资产 `9f09ad77-2da0-47d7-9d15-8e2d3be93ee7`，Gateway 资产 `60dae0ac-2e14-4005-bbdb-34131a660082`。

按服务与模板记录重建的等价启动命令如下，**只用于解释历史配置，不自动恢复旧服务**：

```bash
lisctl service start 1d0c6a57-af29-42f4-b64f-ed5a7d653df6 \
  --served-model-name minicpm-o5-realtime --worker-count 2 \
  --target-cluster-name cls-gwkegbyv --wait --max-wait 20m --format=json
```

旧模板的成功经历不能替代新镜像验收。历史兼容记录见仓库 `LIS_SINGLE_MODEL_COMPATIBILITY.md` 和本机 `analysis-runs/20261105-lis-instrumented-rtt/gateway-compat-20261106/`；最新 stopped 服务状态中的最后一次 self-test 是 Failed/timeout，不能把早先通过记录当当前状态。
