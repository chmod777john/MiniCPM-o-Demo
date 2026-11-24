# Pro5000 按需构建与 LIS 上传命令

核对日期：2026-11-18。默认先复用已核验的兼容镜像做小范围 overlay；只有运行时、依赖、ABI、LIS 合同或可复现性要求发生变化时，才执行本文的全量构建命令。以下命令以这次实际执行的 rootless Podman 路线为例。路径与版本是变量，运行前按本次任务设置；只读 `--help` 确认当前 lisctl 支持的参数。

## 连接 Pro5000

Pro5000 的内网地址为 `10.20.1.39`。Mac 上先保持这条连接运行，将开发机 SSH 目标替换成 Mac 实际可用的别名或地址：

```bash
ssh -NT -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -R 127.0.0.1:12218:10.20.1.39:22 <开发机的SSH目标>
```

开发机上使用：

```bash
O5_SSH_TARGET=weihongliang@127.0.0.1
O5_SSH_PORT=12218
ssh -p "$O5_SSH_PORT" "$O5_SSH_TARGET" \
  'hostname; command -v podman; command -v docker; df -h /data'
```

只构建镜像不需要 GPU；不要为了构建占卡或停止现有进程。预留至少约 45 GiB 磁盘，并记录实际容量。依赖放项目 venv，不全局安装。若外网拉取失败，可使用授权的 host34（`weihongliang@34.66.244.63`）提供网络隧道，仍保持相同官方 URL 和 digest。SSH ControlPath 用短的任务专属路径，避免 Unix socket 路径过长。

## 本机固定源码、准备离线输入

设置本次实际 `HF_DIR`、`ACCEL_DIR`、`DEMO_DIR` 和新的绝对路径 `RUN`，不要覆盖已有任务 context：

```bash
mkdir -p "$RUN/logs" "$RUN/runtime"
git -C "$HF_DIR" status --short --branch
git -C "$ACCEL_DIR" status --short --branch
git -C "$DEMO_DIR" status --short --branch
git -C "$HF_DIR" rev-parse HEAD
git -C "$ACCEL_DIR" rev-parse HEAD
git -C "$DEMO_DIR" rev-parse HEAD

# 先在 frontend/mobile 按已提交 lockfile 准备依赖。
# 本次用 Node 20.19.4 / npm 10.8.2，依赖通过 bun install --frozen-lockfile 安装。
python3 "$DEMO_DIR/docker/external-hf/assemble_sources.py" \
  --hf "$HF_DIR" --accel "$ACCEL_DIR" --demo "$DEMO_DIR" \
  --output "$RUN/context" > "$RUN/logs/assemble-sources.log" 2>&1
```

assembler 会运行 `npm run build:static`，拒绝脏源码或构建后出现的 tracked 变化。生成文件变化时先看 diff，按用户授权提交再重跑；不删改 Git 检查。它完整替换 mobile/mobile-omni 构建树，避免旧 hash JS 残留，并生成 `materials/source-manifest.json`。

环境输入按 [pip 说明](../../../docker/external-hf/pip/README.md) 准备：

- `wheelhouse/`：官方原 wheel、内部原 wheel、固定源码编译的 FA2/causal/dense wheel；不是已安装目录快照。
- `sources/`：锁定的 CUDA redistributions 与源码归档。
- `apt-offline/`：固定 Debian 包、签名索引、manifest 和安装所需目录；Dockerfile 内验签验哈希。
- `native-wheel-inputs.json`：native wheel 哈希、源码、工具链、构建日志来源。

原始输入归档位于 `/user/weihongliang/analysis-runs/20261014-docker-pip-install/`。2026-11-17 的 `$RUN/stage_inputs.py` 演示如何复制原始输入并调用 assembler；它拒绝覆盖现有输入。**复制时解引用指向 pip cache 的符号链接**，否则 build mount 中找不到 host 外部文件。不能直接把整个旧 context（含旧源代码归档）当新源码发布。

包缺失时，可先下载公开锁定输入：

```bash
python3 "$DEMO_DIR/docker/external-hf/pip/download_locked.py" \
  --output "$RUN/context"
```

这个下载器不负责内部包、native wheel 和 Debian 包。内部来源见 `pip/internal-wheel-inputs.json`；native 编译脚本 `build_*_cpu.sh` 包含历史工具链／任务路径，不能不核对就原样执行。需要重编译时保持已资格验证的源代码、编译器、Torch/CUDA 组合，另留构建记录。

所有实际包就位后生成完整安装锁并复核源归档清单：

```bash
python3 "$RUN/context/docker/external-hf/pip/assemble_installation.py" \
  --context "$RUN/context" --native-manifest "$RUN/native-wheel-inputs.json" \
  > "$RUN/logs/assemble-installation.log" 2>&1
```

输出为 `requirements-install.lock` / `installation-manifest.json`。Dockerfile 的 pip 使用 `--no-index --no-deps --require-hashes`。当前配方有两项明确的 metadata 例外：utils 要求 librosa 0.9.0 而运行环境为 0.11.0，及原始 decord wheel 的内部平台 tag。不能写成 `pip check` 无冲突，也不能扩大允许列表。

## 同步与全量构建（仅在需要时）

如果只是应用代码、静态资源或配置的小改动，先选择已核验的 Worker 镜像 digest，按主 skill 的构建策略使用 `Dockerfile.overlay` 或 `Dockerfile.app-overlay`，并把 `BASE_IMAGE`、刷新文件清单和新 digest 写入运行记录。不要为了这类改动重新准备全部 apt、CUDA 和 wheel 输入。

以下是需要完整重建时的流程：

设置新任务的远端绝对路径 `P5_RUN`，示例 `/data/weihongliang/o5-lis-<release>`。路径保持无空格。创建自己的目录后同步源码和原始包字节：

```bash
ssh -p "$O5_SSH_PORT" "$O5_SSH_TARGET" "mkdir -p '$P5_RUN/context' '$P5_RUN/runtime'"
rsync -aL --info=progress2 -e "ssh -p $O5_SSH_PORT" \
  "$RUN/context/" "$O5_SSH_TARGET:$P5_RUN/context/"
```

在 Pro5000 的 `$P5_RUN` 执行；`RELEASE` 应是本次唯一版本，不能覆盖历史已交付 tag：

```bash
set -euo pipefail
mkdir -p logs
WORKER_IMAGE="localhost/o5-worker:$RELEASE"
GATEWAY_IMAGE="localhost/o5-gateway:$RELEASE"
sha256sum context/docker/external-hf/Dockerfile > logs/dockerfile.sha256

# 原 Dockerfile 的固定 base；先准备它，后续离线构建不改来源。
podman pull docker.io/library/python:3.10-slim-bookworm@sha256:5be5aaecb962a41567bc8041f1e9e3432cb085b037fe057f9a562630b2e4b370

podman build --pull=never --no-cache --layers=false --network=none --format=docker \
  -t "$WORKER_IMAGE" -f context/docker/external-hf/Dockerfile context \
  2>&1 | tee logs/build-worker.log

podman build --pull=never --no-cache --layers=false --network=none --format=docker \
  --build-arg WORKER_IMAGE="$WORKER_IMAGE" -t "$GATEWAY_IMAGE" \
  -f context/docker/external-hf/Dockerfile.gateway-role context \
  2>&1 | tee logs/build-gateway.log

podman image inspect "$WORKER_IMAGE" "$GATEWAY_IMAGE" > build-result.json
```

如果选用的 Dockerfile 更新了 base digest，按已提交配方调整上面的 pull 并记录，不能让 pull 与实际 FROM 不同。全量配方内执行 CUDA CPU 编译、137 包审计和 14 项原 CPU 检查；这些成功不证明 GPU 推理或新 Accel 的 dense artifact 资格匹配。

## Podman API 经 SSH 上传 LIS

保持以下两个长驻进程存活，结束后仅清理自己创建的服务。`$P5_RUN` 和 `$RUN` 都是任务专属目录；socket 已存在时先查 owner，不删别人的 socket。

Pro5000 的 `$P5_RUN` 中：

```bash
podman system service --time=0 "unix://$P5_RUN/runtime/podman.sock"
```

开发机上：

```bash
ssh -NT -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -L "$RUN/runtime/podman.sock:$P5_RUN/runtime/podman.sock" \
  -p "$O5_SSH_PORT" "$O5_SSH_TARGET"
```

另一个本机终端执行官方上传，身份缺失时按 lisctl 自己给出的认证流程续接：

```bash
set -euo pipefail
export DOCKER_HOST="unix://$RUN/runtime/podman.sock"
export DOCKER_API_VERSION=1.41
test -S "$RUN/runtime/podman.sock"

for O5_ROLE in worker gateway; do
  O5_NAME=minicpm-o-gateway
  if [ "$O5_ROLE" = worker ]; then O5_NAME=minicpm-o-worker-backend; fi
  lisctl image upload "localhost/o5-$O5_ROLE:$RELEASE" \
    --name "$O5_NAME" --version "$RELEASE" \
    --env dev --engine omni_duplex --component-role "$O5_ROLE" \
    --publisher-release-id "$RELEASE" --retention-days 7 \
    --wait --max-wait 30m --format=json \
    > "$RUN/runtime/upload-$O5_ROLE.ndjson" \
    2> "$RUN/logs/upload-$O5_ROLE.log"
done
```

`dev`、保留天数按本次交付目标设置；这次验证为 dev / 7 天，并非默认给所有交付只保留一周。`DOCKER_HOST` 指向远端引擎，本机没有 Docker daemon 也能上传。认证临时凭据由 CLI 管理，不写脚本或 Git。若需诊断 socket，只调用不返回认证信息的 Docker API `/version`，不导出引擎 auth。

最终从上传回执和资产列表核对 Completed、组件 role、release、UUID、digest。发布凭据与原始日志先脱敏再归档；只记录 token 的文件路径，不能把 token 内容作为证据提交。
