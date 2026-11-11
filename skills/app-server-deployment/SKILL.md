---
name: app-server-deployment
description: 在 Cybertron 的无 GPU Job 中部署 Jemio App server、Gallery、TLS front 和 FRP，并记录可追溯的运行目录；不用于 LIS 或模型 Gateway/Worker。
---

# Cybertron App server 部署

这是一套 **Cybertron 无 GPU Job 专用流程**。它只托管前端 App server 及其访问入口，不启动模型 Gateway/Worker，也不负责 EA 注册或 EA heartbeat。LIS 部署、本地开发和模型服务部署使用各自流程。

## 目录与 provenance

每次部署新建独立目录，例如：

```text
/user/weihongliang/app-server-runs/<deployment>/
├── app.log
├── gallery.log
├── tls.log
├── frpc.log
├── sessions/
├── traces/
└── deployment.json
```

在 `deployment.json` 记录 App/Jemio commit、Gallery commit、Job ID、Python/Node 环境、运行目录、端口、FRP 配置、证书位置和启动时间。端口、session、trace 和进程日志必须使用本次部署的绝对路径，避免复用旧 Job 的运行态文件。

参考 Cybertron Job `1537462` 的端口布局：

| 用途 | 本地端口 |
|---|---:|
| App server | 20980 |
| TLS front | 20981 |
| Gallery | 20982 |
| FRP 公网入口 | 9132 |

提交新 Job 前确认端口和目录未被已有服务占用；公网端口按用户指定值改为未占用端口。

## 构建检查

在提交 Job 前固定代码快照，记录 commit，并确认前端构建产物存在。按项目现有 Node 环境安装依赖并构建，检查 `dist/` 或项目声明的静态目录；不要把未构建的源码目录当成生产静态资源。Python Gallery 使用项目已有 venv，不全局安装依赖。

## 启动顺序

Job 内由一个 supervisor 或入口脚本按下列顺序启动，并把 stdout/stderr 分别写入本次运行目录：

1. Gallery Python server，监听 `127.0.0.1:20982`。
2. Node `server/production.ts`，监听 `127.0.0.1:20980`，设置 session/trace 的绝对目录。
3. TLS front，监听 `0.0.0.0:20981`，反代到 App server。
4. 本地健康检查通过后，再启动 FRP client，把 TLS front 映射到 Cybertron 公网端口（参考 Job 为 `9132`）。

不要在 FRP 尚未建立时报告公网可用；也不要把 Notebook 临时转发当成正式 App server Job。

## 检查与交付

按顺序检查：

```text
Gallery 本地 HTTP      127.0.0.1:20982
App 本地 HTTP           127.0.0.1:20980
TLS 本地 HTTPS          127.0.0.1:20981
公网 HTTPS              https://<cybertron-host>:<frp-port>/
```

检查首页、静态资源、API bootstrap 和一次 session 创建；确认 session/trace 文件确实落在本次运行目录。只做启动和健康检查，不自动进行长时间模型 probe。

交付时报告公网 URL、Cybertron Job ID、App/Jemio commit、Gallery commit、运行目录和日志位置。EA Key、模型池和 EA 心跳不写入 App server 配置；若同时部署模型服务，按 `deploy-cybertron-service` 和 `ea-service` 单独执行，并明确其 Job 与心跳归属。

## 故障定位

- 首页打不开：先看 `frpc.log`，再检查 TLS front 和本地 App 健康状态。
- 首页能开但静态资源 404：检查前端构建输出和 Node 静态目录配置。
- 能访问但 session/trace 不见：检查绝对目录权限、Job 工作目录和 `deployment.json` 中的实际路径。
- 公网偶发断开：确认 FRP 是 Job 内长期进程，检查其日志和端口占用，不要用 Notebook 代替。
