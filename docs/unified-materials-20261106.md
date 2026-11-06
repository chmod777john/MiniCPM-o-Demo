# 统一物料候选与验证范围（2026-11-06）

本候选把主线、薄 Gateway / 统一 Worker、链路记录与平台兼容、accel 分包适配按最终职责组合。它是独立集成分支，正式主线和已有服务未改动；EPP、LIS 控制面、Jemio 工具沙箱不在这个推理服务改动中。

## 可复现输入

| 物料 | 候选 | 版本 |
|---|---|---|
| HF | `fc` 已提交主线 | `528cb102868278f276d99a562a67c8912eee8996` |
| accel | `accel/package-isolation-20261103` | `551480d60788838a77d9cc3903737640be4a969d` |
| Demo | `integration/demo-adapter-fc-unified-materials-20261106` | 当前 Git checkout，打包时记录实际 `git rev-parse HEAD` |
| Jemio | 独立前端 / App-server 候选 | 由三通道部署 owner 单独锁定，不混入推理仓库 |

Demo 从最新远端主线 `dd208705551e1ad0d7660ff8a263ea86f5b9a17f` 创建；HF 工作区里的用户未提交 `processing_minicpmo.py` 未纳入。accel 最新远端主线 `8491424de476e328f1096b27e2a7ac0d94eac523` 是候选的祖先；分包与 A100 单卡优化仍未出现在该远端主线，本候选显式携带。历史 `materials.lock.json` 的运行验收记录保留原意；本轮来源另见 `materials.candidate.json`。

## 按职责合成

| 能力 | 主要来源 | 最终行为 |
|---|---|---|
| 当前模型/API/FC facade | Demo 主线 `dd208705`、HF `528cb102` | 保留当前 schema/view/backend 一致性 |
| 诊断 | `129045d5` | Gateway、Worker、backend 记录单调本地时刻和下游边界，媒体 payload 不进入 trace |
| EA/LIS 入口 | `bf25b519`、`4942e971`、`29bc7ffd` | 修复 native discovery 的硬编码身份/池；legacy 专用部署显式绑定与唯一模型缺省 |
| 薄 Gateway / 统一 Worker | `31bde672`、`29ced479`、`de68633c` | Gateway 移除页面；所有模式转发到 Worker `/v1/realtime`；会话目录可配置 |
| accel 公共适配 | `b86bfd86`，本候选 `0b65b9b0` | 公共配置工厂、初始化上下文、同对象 attach；JSON 可显式开启 backend 专属选项 |
| FC 正确性 | `f02585c7`、`40d88024` | 修复输入队列消费者退出交接竞态；WAV / 原始 PCM 输入正确解码 |
| 本轮冲突修复 | 当前候选 | Gateway 不再补写 input_mode/改写 session.created；保留原 query；Worker按URL audio/video推导内部input_mode并校验兼容字段；双向 text/binary 原样；终止时清理子任务、backend transport、trace |

历史分支按语义移植，没有把旧分支里混杂的页面、EA 应用、沙箱、GPU 试验记录整批覆盖回来。完整服务边界和兼容例外见 [transport contract](gateway-thin-transport.md)。

## accel 组合

五后端为 A100 single / TP / EP、PRO5000 TP / EP；H20 legacy 保留，PRO5000 single 不支持。Demo 使用 `make_config`，同一 concrete config 进入 `initialization_context(model.llm, config)` 和 attach。配置优先级：显式 `cfg.acceleration_config`、`O5_ACCELERATION_CONFIG_JSON`、单独环境开关、默认值。

本轮优先 TP2；不把单卡参数套在 TP2。A100 单卡历史 R18 的可选组合为：

```json
{
  "hardware": "a100", "mode": "single", "devices": ["cuda:0"],
  "llm_graph": true, "tts_graph": true, "t2w_graph": true,
  "t2w_max_graphs": 1, "prefill_graph_max_graphs": 1,
  "canvas_window_exact_chain": true, "tts_fa2_whole_decode": true,
  "shared_expert_scratch": true, "expert_scratch_gather": "advanced_index",
  "token2wav_trim_cache": "inplace_native", "token2wav_cache_capacity": "active_steps",
  "grouped_prefill_release": false
}
```

将对象写入 `O5_ACCELERATION_CONFIG_JSON` 可供常规 Worker 启动路径使用，不必依赖 launcher 透传任意部署 cfg。上述组合不是新默认。历史 job `1425648` 的 100 条、8 个 A100 单卡、全 Graph 验收包含无 OOM/协议错误，最大自然 KV6252；它不能证明 128K/256K、PRO5000 single 或本轮浏览器三通道性能。

## 本轮证据

证据根目录：`/user/weihongliang/analysis-runs/20261106-unified-materials-three-channel/`。只使用已有项目 venv，无全局安装，无 GPU 或服务变更。

- accel `tests/test_backend_isolation.py`：26 passed，公开 backend/config/init 契约。
- Demo 16 个选定 CPU 套件：149 passed；涵盖真实 loopback Gateway、统一 Worker、FC queue/WAV、协议/配置、EA/LIS、session root、诊断生命周期。
- 最后补齐 Worker backend `aclose()` 后：Worker lifecycle 17 passed。
- 最新公开 URL 模式核对：Worker 从 URL chat/audio/video 推导内部 turn_based/full_duplex 与 audio/omni；FC 开关和业务配置仍在 init。兼容字段矛盾在创建 backend 前拒绝。URL-only video 已通过真实 FC prepare CPU 门，详见 `url-mode-worker-junit.xml`（不等同于 GPU 验收）。
- standalone `tests/test_external_acceleration_options.py`：通过；覆盖开关、单卡/TP/EP、JSON 校验/优先级、工厂、同 config 初始化/attach。

真实 loopback 证明默认与历史 retained transport 均能保持非规范空格/Unicode JSON text 和任意 binary 原样；trace 只保留 input/session 标识并有零丢弃终止摘要。Worker 证明 chat/audio/video dispatch、非法 init/timeout 后可复用、busy 拒绝、输入处理与退出清理。现有 `ordinary_reconnect=1` 仍是明确的历史业务帧修改例外，不作为默认三通道协议。

这些是 CPU 与合成网络契约检查。新的四物料组合尚未证明 GPU 加载、音质、真实 raw/EA/MAP、工具闭环或 WebAudio 回传。三通道部署 owner 应使用相同 committed Gateway/Worker 镜像，在独立新服务进行普通音频、FC 音频、FC 视频及工具场景验收，记录 image digest、有效配置、session ID、unit/audio 计数和 finalized trace；不得替换旧 9045、旧 EA pool 或旧 MAP mapping。

## 应用与沙箱边界

Jemio 三通道切换和 WebAudio 录制在独立前端候选。既有当前前端未包含 E2B 历史 commits 的事实不能被“已接入 EA”替代。子 agent 工具必须由 App-server 沙箱实现，不向推理镜像放 E2B Key，也不把宿主进程 runner 当沙箱验收。本候选未启动该 runner 或宣称 E2B 已验收。
