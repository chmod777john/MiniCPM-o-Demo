---
name: deploy-cybertron-service
description: 在 Cybertron deploy 池部署 O5 A100 双卡服务，独立管理 Gateway 和各 Worker Job，配置持久日志并接入 EA；支持 Worker 扩缩容。
---

# Cybertron O5 部署

拓扑：一个无 GPU Gateway Job；每个 Worker 独占一个双 A100 Job，Job 内运行 backend + worker。Gateway、地址转发和 EA 心跳都由普通长期 Job 托管。

## 参数参考 Job

默认参考 **1531587**（2026-11-10，双 A100、12 CPU、256 GiB），其 venv 和推理配置沿用 8 卡服务 1516032/1516033；Unit 1 秒、budget 45/25、quality、revised TTS、默认滑窗 off 与旧 9045 一致。

参考目录：`/user/weihongliang/deploy-runs/20261110-omni-dpo-1109-ea/step264/`。

- 读取 `job_entry.sh`、`config.json`、`profile.json`，继承 venv、基础镜像、TP2、加速配置和 Unit 策略。以 `instances/0/logs/backend.log` 的加载配置核对实际生效值，不能只看 shell 环境变量。
- 物料版本看 `effective-source-binding.json`：HF `528cb102`、Accel `93c5b7dc`，Demo 在 `ca995d2e` 基础上有 `a67fcf0b` 修复；Job 描述和 `source-freeze.json` 只写了 Demo 基准版本。
- 新部署替换权重及对应 Profile 身份、模型名、代码路径、运行目录、Job/Worker ID 和 EA 登记；不要默认复制参考 Job 的 step264 权重。推理参数有调整时列明与参考的差异。
- 参考 Job 的 Gateway、Worker、心跳同属一个 GPU Job，且未启用 `O5_NETWORK_TRACE_DIR`。新部署按本 skill 拆分 Job，并显式开启下表的时间轨迹。

## 1. 固定输入与环境

- 确认 checkpoint、实例数、配套 HF / Accel / Demo commit 和 FC Profile。先查 deploy 池空闲资源及自己的已有 Job，避免重复部署或影响已有服务。
- 建立 `/user/weihongliang/deploy-runs/<deployment>/`，下称 `$RUN`。在 `deployment.json` 记录三物料路径和完整 commit、工作区状态、权重路径及身份、venv、Profile、Job ID、端口、日志路径和 EA 回执。Jemio 若参与部署，另记其 commit。
- 当前 A100 参考 venv：`/user/weihongliang/environments/o5-3drope-fc-20261013/.venv`。在实际 Job 内确认 `sys.executable`、torch/CUDA/SDK 版本，以及实际加载的 HF / Accel 模块 `__file__`；不要只检查环境变量。依赖说明见 [README](../../README.md#2-python-环境)，不要直接重装根目录 requirements。
- Job 启动命令打印用途、物料 commit、权重、venv 和 `$RUN`；用固定源码快照，避免后续编辑改变运行代码。

各 Worker 共用已验收的环境文件，设置：

```text
PROJECT_DIR / O5_CANONICAL_PATH / O5_ACCELERATION_PATH
O5_CHECKPOINT_PATH / O5_ASSETS_DIR / FC_REF_AUDIO_PATH
O5_DEMO_CONFIG_PATH / FC_DEPLOYMENT_PROFILE / VENV_DIR
PYTHONPATH=$PROJECT_DIR
O5_DEPLOY_MODE=tp2 / O5_MOE_PARALLEL=tp / O5_ACCELERATION_HARDWARE=a100
```

使用调度器分配的两张卡；不要跨 Job 指定物理 GPU。完整加速开关按 [README](../../README.md#3-双卡启动-api-服务) 和配套部署配置继承。Profile 的路径、unit_policy、budget、tts_pad_protocol 必须与 checkpoint 对齐；字段见 [profiles.py](../../core/fc_duplex/profiles.py)。

## 2. 显式指定日志目录

| 进程 / 文件 | 启动时设置 | 路径约定 |
|---|---|---|
| Gateway 会话录制 | `O5_SESSION_DATA_DIR` 或 `--session-dir` | `$RUN/gateway/sessions/` |
| Gateway 时间轨迹 | `O5_NETWORK_TRACE_DIR` | `$RUN/gateway/traces/` |
| worker、backend 时间轨迹 | 两个进程均设置 `O5_NETWORK_TRACE_DIR` | `$RUN/worker-traces/` |
| backend FC 模型轨迹 | `FC_DUPLEX_TRACE_DIR` | `$RUN/model-traces/` |
| 各进程 stdout/stderr | supervisor 重定向 | `$RUN/logs/<worker-id>-<role>.log` |

会话录制默认开启，产物为 `<session_id>/{meta.json,stream.jsonl,blob/}`；网络时间轨迹默认关闭，必须显式启用。worker/backend 轨迹按角色分子目录；模型轨迹在会话结束写出 `fc_trace_<session_id>_<时间>.json`。所有 Worker 可以共用上述目录，进程日志文件名保留 Worker ID。普通 backend.log / worker.log 用于排障，断裂计算使用专门轨迹。

## 3. 分 Job 启动

用环境现有的 cctl 工具提交 Gateway 无 GPU Job 和 N 个双 A100 Worker Job，资源池为 deploy。工作目录为 `$PROJECT_DIR`；以下进程分别由所属 Job 的 supervisor 管理并重定向日志。

Gateway：

```bash
"$VENV_DIR/bin/python" -u gateway.py \
  --host 0.0.0.0 --port 20100 --http \
  --internal-host 0.0.0.0 --internal-port 20101
```

每个双卡 Job：

```bash
"$VENV_DIR/bin/python" -u -m py_backend.server \
  --host 127.0.0.1 --port 20110 --model-path "$O5_CANONICAL_PATH" \
  --pt-path "$O5_CHECKPOINT_PATH" --ref-audio-path "$FC_REF_AUDIO_PATH"

"$VENV_DIR/bin/python" -u worker.py \
  --host 0.0.0.0 --port 20120 --gpu-id 0 \
  --backend-server-url http://127.0.0.1:20110
```

先等 backend `/health` 的 `status=ready`，再启动 worker 并等其 `/health` 的 `model_loaded=true`。不同 Job 可复用相同端口。Gateway 内部注册端口没有鉴权，仅在私网开放。

## 4. 注册、扩缩容

向 Gateway 私网地址调用 `PUT /internal/workers/<worker-id>`，JSON 字段为：

| 字段 | 内容 |
|---|---|
| `endpoint` | Gateway 可达的 Worker Job 私网 `IP:20120`，不带 scheme |
| `gpu_group`、`endpoint_name` | 唯一 Worker ID、`default` |
| `model_id` | 本服务实际统一使用的模型 ID |
| `model_info` | 在 Worker 相同环境中应用 FC Profile 后，调用 `core.fc_duplex.model_info.worker_model_info()` 获取 |
| `labels` | Worker ID、Job ID 等实例信息 |

应用 Profile 使用 `load_fc_deployment_profile()` + `apply_fc_deployment_profile_environment()`。同池所有 Worker 的完整 `model_info` 必须一致，实例差异放 `labels`。检查注册回执、`/workers`、`/status` 和 `/v1/info` 的模型及容量；Gateway 重启后需要重新注册 Worker。

- 扩容：新建双卡 Job → 就绪 → PUT 注册。
- 缩容：`POST /internal/workers/<id>/drain`，体为 `{"draining":true}` → 等现有会话结束 → 停对应 Job。`false` 恢复接单。当前没有 HTTP DELETE Worker 接口。
- drain 后可用数立即减少，总注册数保留；例如空闲 8/8 摘流两个会变成 6/8，EA 探活后同步。

## 5. 接入 EA 并交付

为 Gateway 暴露 EA 可达的 HTTP info 与 WS 地址，记录实际地址；需要 FRP 时也由长期 Job 托管。按 [EA skill](../ea-service/SKILL.md) 注册整个 Gateway，维护一份注册心跳。

注册成功立即向用户交付模型名、池名、返回的 HTTPS/WSS 地址、就绪 Worker 数、Job ID 和心跳归属；尚在加载则说明并继续等待必要就绪。只做健康、注册与容量检查，不追加长 probe 或模型对话，用户会亲自体验。
