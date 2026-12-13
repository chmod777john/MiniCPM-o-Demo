# LIS C++ Gateway 迁移与端到端验证

日期：2026-12-13  
代码分支：`demo-adapter-fc-lis-cpp-gateway-20261213`  
Gateway 代码：`e040adf1`（基于 `demo-adapter-fc@6b1dccaf`）

## 部署产物

| 项目 | 值 |
|---|---|
| Gateway 镜像 | `minicpm-o5-realtime-cpp-gateway:demo-cpp-20261213-e040adf1` |
| LIS 镜像资产 | `1fd5100e-675b-45d3-b193-a8f1e696b809` |
| 镜像 digest | `sha256:c12606b919d67cae004c2384e8087a83b9b76fc5f868f15acddebe16e6bcda71` |
| 模板 | `91ee66ea-2abe-48b2-936a-16eeb682e132` |
| 测试服务 | `bf216007-fc7c-439c-9f96-8e44c279779e` |
| 对外 WebSocket 地址 | `wss://service-bf216007.bj.infer.modelbest.co/v1/realtime` |

Gateway 镜像由 37 机器上 Hesiru r4 Gateway rootfs 派生，替换 `/app` 为本仓库固定版本并保留 Opus 动态库。该方法避开了 37 上 Docker 容器 cgroup 的只读限制。镜像已在 37 的 chroot 环境检查 Python 模块与 Opus 动态链接。构建、上传和部署记录位于：

```text
/data/weihongliang/lis-cpp-gateway-20261213/
/user/weihongliang/deploy-runs/20261213-lis-cpp-gateway/
```

模板使用已有中文 r12-mon Worker 镜像 `ba1e444d-2a15-43af-9768-60751bf35af7` 和权重 `5ff1dbcc-bfe2-456d-879e-5e18a05474fa`。Worker 镜像与权重均未修改。模板资源为 1 个 Pro5000 Worker Pod，16 CPU、192 GiB 内存；Gateway 为 1 副本，4 CPU、8 GiB 内存。

## Gateway 迁移内容

- LIS Worker 连接路径使用旧 C++ Worker 的 `/v1/worker/duplex` 与 `/v1/worker/chat`。
- LIS 旧 registrar 不发送模型身份时，用专用部署绑定和单模型 selector 注册 served model。
- 将 `omni` source mode 映射成 Worker 使用的 `video`，并避免把 selector 字段意外转发给旧 Worker。
- `/status` 按 Pod 聚合 Worker slot，API-only 运行时也供 LIS readiness 使用。
- Worker 下行文本帧以原始 JSON 文本送回客户端，保留帧字段与顺序。

## 验证

本地 Gateway 自动化测试：

```text
101 passed
```

覆盖 Gateway endpoints、录制、session share、worker trace、capabilities、pool drain 和 realtime unified。另有全仓库测试结果为 685 passed、14 skipped、11 failed、63 errors。失败集中于本机缺少模型路径和 `O5_CANONICAL_PATH` 等模型测试依赖，不能视为全仓库通过。

LIS 服务自测和运行状态：

```text
Running / Available / self-test Passed
expected_workers=1, registered_healthy=1, idle=1, busy=0
```

通过 37 机器上的 kubectl port-forward 到 LIS 的 `service-bf216007-gateway-public:8006`，经迁移后的 Gateway、原 r12-mon Worker、C++ backend 回放真实媒体：

| 模式 | Session ID | 输入 Unit | 完成 Unit | 非空语音帧 | 关闭 |
|---|---|---:|---:|---:|---|
| FC audio | `d0841ccc0bff7af717697c120b9365d8` | 12 | 12 | 3 | `client_closed` |
| FC video | `fe9e08b69d83bc1527ace5d1cfb68276` | 12 | 12 | 3 | `client_closed` |
| 普通 audio | `dddc8c42550a1172f74c176c9b58fe27` | 6 | 6 | 6 | `client_closed` |
| 普通 video | `00c79b6f92c6c926d80d1c67d6006d68` | 6 | 6 | 6 | `client_closed` |

视频模式 C++ 指标包含 `vision_slices=3`、`vision_tokens=192`，证明视频帧进入推理。日志和完整事件在 37 的 `probe-pod/`、`probe-ordinary-six/` 与 `probe-pod-ordinary/` 子目录；回放输入复制自 `/user/weihongliang/deploy-runs/20261117-pro5000-lis-from-scratch/probe/api-payloads-speech.json`。额外经本机 SSH 隧道 port-forward 重放了 FC audio/video 各 12 Unit，结果在本地 `probe-via-portforward/`。

## Metrics 边界

- 普通模式真实 Worker 响应的 `response.output.delta` 和 `response.done` 含 `prefill_ms`、`generate_ms`、`wall_clock_ms`、`cost_llm_ms`，视频模式还有视觉切片和 token 指标。Gateway 已将这些帧透明转发。
- 真实 C++ FC Worker 的 `response.unit.committed` 仅包含 `unit_index` 与 `resume`，没有每 Unit metrics。Worker Python runtime 当前只在 `FC_DUPLEX_UNIT_METRICS=1` 时将 FC 累计耗时写入 Worker 日志，不会发送给 Gateway。FC 回放中实际没有收到 Unit metrics 帧。
- 本分支自动化测试用 Fake Worker 验证 Gateway 可将带嵌套 metrics 或未知字段的 `response.unit.committed` / `response.unit.metrics` 文本逐字转发。Gateway 的透明转发不能代替 Worker 产生缺失指标，也没有伪造或推算 `cost_*`。
- 当前迁移没有添加 Prometheus exporter 或 HTTP `/metrics` 端点。若验收必须要求 C++ FC 每 Unit metrics 到客户端，需要后续在 Worker 侧实现并重新构建 Worker 镜像。这超出“Worker 镜像保持不变”的本次范围。

## 对外路由验证范围

LIS 控制面自测通过，真实媒体也经 Gateway 公有 ClusterIP Service 完成转发。执行环境访问 LIS 服务 DNS 的 WebSocket Upgrade 超时，因此没有从外部客户端验证公网 ingress / shared-entry 的握手。为释放 Pro5000 测试资源，完成验收后已停止测试服务，保留模板和镜像。正式端到端访问仍需在可达 LIS 服务域名的网络环境验证。

