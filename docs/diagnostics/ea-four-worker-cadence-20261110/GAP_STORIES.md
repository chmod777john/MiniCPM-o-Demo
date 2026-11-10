# 最长三处预测断裂的时间经过

以下时间均以各自 case 的客户端时轴为准。可播音频为已经到达、尚未播完的音频；正在网络中传输的旧包不算可播存量。

## 1. 45-en-MB / sess_2f19857b5772

- 77.562s：客户端发送 input_000076，已收到且尚可播放的音频 0.0ms。
- 前一份 input_000075 音频于 101.835s 到达，102.035s 开始播放，长度 880.0ms。
- 102.915s：上一份音频耗尽。
- 106.728s：input_000076 的音频到达，恢复播放；中间预测断裂 3813.7ms。

| 对应 input 到音频输出的时间项 | 前一份 ms | 后一份 ms | 变化 ms |
|---|---:|---:|---:|
| 客户端 ↔ Gateway 路径耗时（含 EA/传输/缓冲） | 24653.6 | 28525.5 | 3871.9 |
| Worker 处理到音频输出 | 592.3 | 612.7 | 20.4 |
| Worker 显式排队到音频输出 | 0.3 | 0.3 | 0.0 |
| 其他服务端时间 | 26.0 | 28.1 | 2.1 |

后一份 Worker 阶段（截到音频输出）：`[{"stage": "prefill", "duration_ms": 219.779521, "partial": false}, {"stage": "spoken_generate", "duration_ms": 392.872901, "partial": false}]`。

逐事件图：`/user/weihongliang/analysis-runs/20261110-ea-four-worker-cadence-benchmark/full/45-en-MB/report.html`。

## 2. 13-en / sess_9f7d7b3ab827

- 11.166s：客户端发送 input_000010，已收到且尚可播放的音频 794.0ms。
- 前一份 input_000009 音频于 10.753s 到达，10.960s 开始播放，长度 1000.0ms。
- 11.960s：上一份音频耗尽。
- 14.915s：input_000010 的音频到达，恢复播放；中间预测断裂 2954.6ms。

| 对应 input 到音频输出的时间项 | 前一份 ms | 后一份 ms | 变化 ms |
|---|---:|---:|---:|
| 客户端 ↔ Gateway 路径耗时（含 EA/传输/缓冲） | 116.5 | 3219.8 | 3103.3 |
| Worker 处理到音频输出 | 444.0 | 505.3 | 61.3 |
| Worker 显式排队到音频输出 | 0.1 | 0.1 | 0.0 |
| 其他服务端时间 | 26.8 | 23.4 | -3.4 |

后一份 Worker 阶段（截到音频输出）：`[{"stage": "prefill", "duration_ms": 122.944749, "partial": false}, {"stage": "spoken_generate", "duration_ms": 382.356771, "partial": false}]`。

逐事件图：`/user/weihongliang/analysis-runs/20261110-ea-four-worker-cadence-benchmark/full/13-en/report.html`。

## 3. 44-en-MB / sess_e5c14635afe9

- 88.520s：客户端发送 input_000087，已收到且尚可播放的音频 0.0ms。
- 前一份 input_000086 音频于 114.655s 到达，114.855s 开始播放，长度 880.0ms。
- 115.735s：上一份音频耗尽。
- 118.439s：input_000087 的音频到达，恢复播放；中间预测断裂 2704.0ms。

| 对应 input 到音频输出的时间项 | 前一份 ms | 后一份 ms | 变化 ms |
|---|---:|---:|---:|
| 客户端 ↔ Gateway 路径耗时（含 EA/传输/缓冲） | 26509.8 | 29281.0 | 2771.2 |
| Worker 处理到音频输出 | 595.4 | 600.0 | 4.6 |
| Worker 显式排队到音频输出 | 0.4 | 0.4 | 0.0 |
| 其他服务端时间 | 30.1 | 37.4 | 7.3 |

后一份 Worker 阶段（截到音频输出）：`[{"stage": "prefill", "duration_ms": 218.455641, "partial": false}, {"stage": "spoken_generate", "duration_ms": 381.541555, "partial": false}]`。

逐事件图：`/user/weihongliang/analysis-runs/20261110-ea-four-worker-cadence-benchmark/full/44-en-MB/report.html`。

