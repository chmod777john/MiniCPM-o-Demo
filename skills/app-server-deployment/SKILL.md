---
name: app-server-deployment
description: 在 Cybertron 无 GPU Job 中构建并部署 Jemio App server 和 Gallery，通过 FRP 或 CNAP＋expose 提供入口，并配置 session、browser trace 和运行日志。
---

# Cybertron App server 部署

这是 **Cybertron 无 GPU Job 专用流程**。Job 负责构建前端、运行 App server 和 Gallery；入口按需要选择 FRP 或 CNAP＋Cybertron expose。模型 Gateway/Worker 部署、EA 注册与心跳分别使用 `deploy-cybertron-service` 和 `ea-service`。

## 运行目录与日志

每次部署新建独立目录，例如：

```text
/user/weihongliang/app-server-runs/<deployment>/
├── logs/
│   ├── build.log
│   ├── app.log
│   ├── gallery.log
│   ├── tls.log       # FRP 方式
│   └── frpc.log      # FRP 方式
├── sessions/
├── traces/
└── deployment.json
```

在 `deployment.json` 记录 Jemio/Gallery commit、源码快照、Job ID、Python/Node 路径、运行目录、端口、入口方式、公开 URL 和启动时间；FRP 记录配置与证书位置，CNAP 记录 Demo ID、target 和 target_base_path。Job 命令打印代码 commit，避免运行中直接切换源码分支。

显式设置绝对路径：

| 配置 | 建议值 | 内容 |
|---|---|---|
| `PLAYGROUND_SESSION_STORAGE_DIR` | `$RUN/sessions` | App server 保存的共享会话录制 |
| `PLAYGROUND_CLIENT_TRACE_DIR` | `$RUN/traces` | 浏览器上传的 trace／播放诊断 |
| `VITE_CLIENT_TRACE_UPLOAD` | `1`，构建前设置 | 默认开启浏览器 trace 上传 |
| `PLAYGROUND_APPLY_DEFAULT_PRESET_ONCE` | `1`（按需） | 页面进入时忽略旧 localStorage，以默认 preset 初始化一次 |

进程 stdout/stderr 分别重定向到 `logs/<role>.log`，构建输出写 `logs/build.log`；录制与 trace 由实际操作／上传产生，不要求空闲时已有文件。旧参考部署的目录命名不同，定位时以其启动脚本为准。

## Job 内构建与启动

提交前固定源码快照并准备项目依赖。使用已有 Node 和项目 Python venv，不全局安装。Job 启动时先设置构建变量，执行项目的 TypeScript 检查与 Vite build，成功后启动服务；构建失败就退出，不启动旧产物。保留这种 Job 内构建方式，无需预先构建。

子路径需要同时配置：

| 时机 | 配置 | 根入口 | CNAP Demo 示例 |
|---|---|---|---|
| 构建时 | `VITE_PUBLIC_BASE_PATH` | `/` | `/demo1/` |
| 运行时 | `PLAYGROUND_PUBLIC_BASE_PATH` | `/` | `/demo1` |

启动脚本在 build 前设置这些值，并传给 App server；更换子路径需要重新构建，不能只改运行时变量。根入口构建不保证能直接用于子路径入口。

构建成功后先启动 Gallery，再启动 Node `server/production.ts`。配置 `PLAYGROUND_GALLERY_TARGET`、`PLAYGROUND_UICARD_TARGET` 指向 Gallery，`PLAYGROUND_AUDIO_ROOT` 指向参考音频目录；搜索使用 `AGENT_SEARCH_PROVIDER=serp` 和已有工具配置。入口脚本监督子进程并在退出时清理。

需要人工评测避免浏览器遗留设置时，设置 `PLAYGROUND_DEFAULT_PRESET=<preset-id>` 与 `PLAYGROUND_APPLY_DEFAULT_PRESET_ONCE=1`；服务返回的 preset catalog 会让本次页面进入以该 preset 重置一次，之后用户仍可修改。

## FRP 入口

链路：浏览器 → FRP 公网端口 → Job 内 TLS front → App server。

App/Gallery 监听本机端口；本地健康检查通过后，启动 TLS front 和 FRP client。FRP、TLS 与 App 同属 CPU Job，避开已有端口；不要把 Notebook 当作 App server，也不要仅凭公网端口归属去停止 Notebook。

**参考 Job `1546123`，公网 `9131`，Jemio `a46a18c`：**

- 启动脚本：`/user/weihongliang/analysis-runs/20261111-cybertron-9131-premerge/job_entry_9131_a46a18c.py`
- 路径配置：同目录 `resources.json`。
- 日志：同目录 `logs/`；trace：`session-data/client-traces/`；录制：`session-data/shared-recordings/`。
- 此旧 Job 使用预构建产物；新部署按上面的 Job 内构建流程，参考其 FRP、TLS 和运行配置。

## CNAP＋expose 入口

链路：浏览器 → CNAP 独立 router → Cybertron Job expose → App server。Job 运行 App/Gallery，无需本地 TLS front 或 FRP；App 监听 expose 可达的地址和端口。

1. 按公开子路径构建并启动 Jemio，例如 `/demo1/`。
2. 使用 cctl 启用该 Job 的 HTTP expose，取得实际 URL 与前缀，不猜测 Job ID 或路径。
3. 在独立 `cnap-demo-router` 注册／更新 Demo：`target` 仅填 expose 的 HTTP(S) origin；`target_base_path` 填 expose 前缀；公开入口为 `/demo1/`。
4. Router 剥离 `/demo1` 后拼接 expose 前缀，HTTP 与 WebSocket 使用同一套规则；Jemio 只处理通用子路径，不加载 Demo registry/router。

独立项目：`/user/weihongliang/cnap-demo-router`；管理 API 与配置见其 `README.md`。已有 CNAP router 可直接更新 registry 的 target，无需为每个 Demo 新建应用或域名。当前模型 WebSocket 由浏览器直连 EA，不经过这个页面转发链路。

**参考 Job `1553157`，入口 `https://o5-test.modelbest.co/demo1/`，Jemio `da8470c`：**

- 启动脚本：`/user/weihongliang/appserver-runs/20261111-o5test-expose-da8470c/entry.py`，包含 Job 内构建。
- App `18640`、Gallery `18642`；expose 前缀 `/langfang_train/job/1553157/expose`。
- 日志：同目录 `logs/app.log`、`logs/gallery.log`；trace：`browser-traces/`；录制：`sessions/`。
- 此旧脚本的构建输出在 Job stdout；新部署补充 `logs/build.log`。

## 检查与交付

做必要的本地健康、首页、静态资源、bootstrap 和入口检查；CNAP 同时检查子路径 API 与 `speed-probe` WebSocket。按用户实际操作确认录制／trace 落盘，不自动进行冗长的模型 probe。

交付 URL、Job ID、commit、入口方式、运行目录和日志位置。用户使用的 EA Key／默认池属于前端 Settings／私有启动配置；EA 注册管理凭据和心跳仍属于模型服务 Job，不能混进 App server 生命周期。

定位故障：FRP 先查 `frpc.log`／`tls.log`；CNAP 先查 registry、expose 可达性和 router 日志，再查 App。子路径静态资源错误检查构建 base；浏览器 trace 缺失同时检查构建上传开关和服务端落盘路径。
