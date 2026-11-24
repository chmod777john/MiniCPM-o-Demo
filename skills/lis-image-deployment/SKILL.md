---
name: lis-image-deployment
description: 在 Pro5000 按需构建或增量更新 O5 三物料 Worker/Gateway 镜像，使用 lisctl 上传 LIS、复用已有权重并派生模板启动服务；包含镜像复用、全量构建、Podman 远程上传和单模型注册排障。
---

# O5 镜像构建与 LIS 部署

适用于 HF `fc` + Accel `hf-fc-accel` + Demo `demo-adapter-fc` 的 Pro5000 TP2 镜像。Cybertron 直接运行源码用 [deploy-cybertron-service](../deploy-cybertron-service/SKILL.md)；Jemio 页面用 [app-server-deployment](../app-server-deployment/SKILL.md)。LIS 与 EA 是不同的服务登记系统，上传 LIS 不会自动完成 EA 注册。

## 构建策略（先读）

**默认优先复用已有的兼容镜像，不能因为看到本 skill 就每次从头构建。** 开始前先查已有 Worker/Gateway 资产、镜像 digest、物料 commit 和运行状态：

- 如果只是静态页面、配置或少量应用代码变化，且 HF、Accel、Python/CUDA 运行时、native wheel、端口和 LIS 合同都没有变化，优先以已验证的 Worker 镜像为 `BASE_IMAGE` 做小范围 overlay；Gateway 继续从对应 Worker 镜像派生。
- 复用已有镜像时记录基底镜像的不可变 digest、overlay 使用的文件清单、源码 commit 和新的镜像 digest。不得把未核验的旧镜像或不同 Worker/Gateway 配对直接登记到 LIS。
- 只有在 HF/Accel 运行时代码或 ABI 变化、依赖/CUDA/native wheel/base digest 变化、LIS 启动合同变化、已有镜像无法核验，或用户明确要求可复现全量重建时，才走下面的全量构建路线。
- 全量构建路线仍然使用固定输入、离线安装和无缓存构建；它是按需的验收手段，不是默认动作。

## 选择步骤与验收范围

按用户要求执行到对应阶段，不因补文档、构建或上传请求而自动申请 GPU、替换线上服务。

| 阶段 | 完成依据 |
|---|---|
| 镜像构建 | 原 Dockerfile 成功结束，记录物料和环境清单、CPU 检查及镜像 ID |
| 上传 LIS | Worker/Gateway 上传任务均完成，取得两个资产 UUID 与不可变 registry digest |
| 启动服务 | 模型下载完成，backend/worker 就绪，Gateway 持续收到健康 Worker 注册 |
| 真实推理 | 真实音频／视频输入收到有效输出和正常结束；另记公开路由是否通过 |

2026-11-17 已完成前三项；真实音视频 probe 被模型选择拦截，未完成推理验收。参考 [已验证记录与阻塞](references/verified-run.md)，不能把 Running/Available 或镜像 CPU 通过写成真实推理通过。

## 1. 固定三物料与构建边界

- 确认用户选定的分支与完整 commit，不用同名目录推断分支。本机 `/user/weihongliang/demo-adapter-fc` 是旧 archive checkout；2026-11-17 实际 `demo-adapter-fc` worktree 在 `/user/weihongliang/worktrees/demo-adapter-fc-external-only-20261019`。每次以 Git 为准。
- 建立独立 `$RUN` 和 Pro5000 `$P5_RUN`，本机通常在 `deploy-runs/`，Pro5000 在 `/data/weihongliang/`。记录 owner、源码状态、工具版本、命令和日志。新建 worktree 按工作区要求写 `worktree-readme.md`。
- 需要全量重建时使用仓库 [Dockerfile](../../docker/external-hf/Dockerfile)；它从固定官方 Python base 创建全新 venv，安装 Debian、CUDA 和锁定 wheel。小改动优先使用 `Dockerfile.overlay` 或 `Dockerfile.app-overlay`，并明确记录 `BASE_IMAGE` 和刷新文件清单。
- 复用经 SHA256 核验的原始下载包、固定源码编译的 native wheel 是本次已验证方式；没有恢复旧 site-packages。这不等于本轮重新编译了所有 native wheel。
- 遵守用户的原样重建要求：遇到需要修改 Dockerfile、依赖版本、构建逻辑或未验证平台配置的非简单问题，保存命令和原始错误后询问；不要自行切包版本、绕过检查或扩大改动。普通已授权的打包、上传及只读排障继续执行。

实际命令与环境输入见 [构建、连接与上传](references/build-and-upload.md)。先完成 source assembler，再准备离线包，最后同步到构建机。

## 2. Pro5000 构建与官方上传

Pro5000 当前无公网地址；优先使用已有连接。Mac 可达 `10.20.1.39:22` 时，用 Mac 到开发机的反向 SSH 转发；不要继续使用旧公网 IP。机器的 `docker` 可能只是 rootless Podman wrapper，先确认工具。

全量构建时 Worker 使用全量 Dockerfile；增量构建时 Worker 使用对应的 overlay Dockerfile。两种路线的 Gateway 都使用 `Dockerfile.gateway-role` 固定 `O5_ROLE=gateway`，不能把默认 Worker role 镜像直接登记为 Gateway。

上传使用 `lisctl image upload` 的官方 Docker API 入口。Pro5000 上启动任务专属 Podman Unix socket，通过 SSH 转发到本机，再设置 `DOCKER_HOST` 和 `DOCKER_API_VERSION=1.41`。镜像层由远端引擎直接推到 LIS 管理的 SWR；不需要再经 Docker Hub 中转，也不手工提取推送凭据。两个资产分别填 `--component-role worker|gateway`，共用实际 `--publisher-release-id`。

记录 UUID、版本、镜像 ID 和 registry digest，四者不能混用。等待期间保留原上传进程并看 stderr 进度；先查现有 job/资产再重试，避免重复上传。停止自己创建的 socket 服务与隧道，不停止用户的 Mac 反向隧道。

## 3. 复用权重、创建模板与启动

先查当前工具契约、已有服务和可调度资源：

```bash
lisctl service list --format=json
lisctl cluster describe "$LIS_CLUSTER" --format=json
lisctl template list --format=json
lisctl template create --help
lisctl service start --help
```

`list` 可能输出 NDJSON，不要当单个 JSON 文档解析。模型权重优先使用用户指定或 LIS 已有的兼容资产，不因重建镜像重复上传权重。需包含 `model.pt` 与 `token2wav_causal_vocoder/`，模型通过平台的 `MODEL_PATH` 挂载，不装进镜像。

以下变量均从本次回执和已核对的模板获取：

```bash
lisctl template create \
  --name "$RELEASE" --base-template-id "$BASE_TEMPLATE_ID" \
  --model-weight-id "$WEIGHT_ID" \
  --worker-image-id "$WORKER_ASSET_ID" --gateway-image-id "$GATEWAY_ASSET_ID" \
  --worker-count "$WORKERS" --gpu-type pro5000 --gpu-count 2 \
  --format=json > "$RUN/template.json" 2> "$RUN/logs/template.log"

# TEMPLATE_ID 取刚刚返回的 .data.id，不使用镜像 UUID。
lisctl service start "$TEMPLATE_ID" \
  --served-model-name "$SERVED_MODEL" --target-cluster-name "$LIS_CLUSTER" \
  --worker-count "$WORKERS" --wait --max-wait 20m --format=json \
  > "$RUN/service.json" 2> "$RUN/logs/service.log"
```

参考基座 `86fff1be-e0f2-4522-a116-8a20cdf477d3` 使用 `minicpm_o_realtime_direct` / `kubernetes_resource_bundle`，旧服务走 `legacy`。新部署应核对当前基座；不要随意加 `--cybertron` 或 `--serving-controller` 改变运行时。O 系列派生模板的 CPU/内存继承基座，本次接口不允许任意覆盖。

参考资源每 Worker 为 2 GPU、16 CPU、192 GiB；Gateway 单独运行且无 GPU。总 GPU 为 `2 × WORKERS`。空闲 GPU 总数不等于能放置 TP2 Worker 的节点数，还需核对节点空闲卡、内存、预留与调度限制。超时先恢复已有 service ID 并查看状态，不重复 start。

## 4. 模型目录、注册和公开路由

检查 Gateway `/health`、`/status`、`/workers`、`/v1/models`，以及当前服务的 `lisctl service status/diagnose/logs`。具体日志选择参数先看子命令帮助。正常参考注册是 `periodic_idempotent`，20 秒刷新；首次失败退避至最多 20 秒。Gateway 重启后可重新注册，但已中断的会话不会自动恢复。

**旧 LIS registrar 仅发送 endpoint/labels，没有 `model_id/model_info`。** 新 Gateway 可能有 idle Worker 但 `/v1/models` 为空。这是注册身份缺口，不是重新上传权重或盲目重启 Worker 能解决的。

- `GATEWAY_SINGLE_MODEL_ID`：对旧注册显式绑定实际内部模型 ID，使模型目录可形成；不是 checkpoint 路径，也不等于平台 `--served-model-name` 会自动注入它。相互矛盾的 Worker 身份会被拒绝。
- `GATEWAY_ALLOW_SINGLE_MODEL_DEFAULT=1`：只在模型目录恰好一个条目时允许省略上游 URL 中的 `model`；不会填充空目录，也不把任意外部名字当作别名。
- 直接请求 Gateway 时用其目录中的真实 ID。历史 LIS 路由会消费平台模型选择参数再转发，因此不能假定公网 URL 的 `model` 会原样到 Gateway。详见 [兼容机制](../../LIS_SINGLE_MODEL_COMPATIBILITY.md)。

这两个开关在 2026-11-17 全量镜像／测试部署中尚未启用。需要应用时，先核对当前 LIS 支持的 Gateway 配置方式；不能把拟议 env 当作已部署事实。若平台不支持注入，需要新的派生镜像时，按用户对原样构建的约束先确认再改。

`model_required`、`unknown_model` 等由 Gateway 在会话创建前返回，不代表权重推理失败。公开 hostname 超时也单独检查平台路由：内网 Pod HTTP/WS 可达，只能证明内部链路。

## 5. 交付与收尾

交付三物料完整 SHA、配方与安装输入哈希、Worker/Gateway 资产和 digest、权重 ID、模板及服务 ID、GPU 占用、日志目录与验收阶段。包含仍未解决的问题和仍运行的资源。

只要求打包上传时，到资产回执即可完成。要求 probe 时再做真实音视频与公开入口验证，保存 session ID、事件、有效音频／视频及退出结果。需要 EA 另按 [ea-service](../ea-service/SKILL.md) 操作；页面卡片另按 App server skill 操作，不把这些步骤混成 LIS 上传的隐含动作。
