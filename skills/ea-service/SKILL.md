---
name: ea-service
description: 将已部署的实时模型服务接入 EA，完成池选择、注册、持续心跳、公开链接交付，以及改名、更新和下线。
---

# EA 服务接入与管理

起点：已有 EA 可访问的模型 Gateway，能提供 HTTP `/v1/info` 和实时 WebSocket。本 skill 不负责申请 GPU 或部署推理服务。接口以 [平台指南](https://api.ea.modelbest.co/ai-guide.md) 为准，本文核对于 2026-11-10。

## 对象和地址

- EA 将整个模型 Gateway 注册为一个 upstream，由 Gateway 报告后面的 Worker 容量；不用逐个注册 GPU Worker。
- 一条 registration 由 `source_kind + source_id + endpoint` 标识。重复 POST 更新同一登记；新部署使用真实新身份。
- `/m/<model_slug>/v1/realtime` 指向这一登记的 upstream；`/e/<pool_slug>/v1/realtime` 在池内健康且兼容的 upstream 中调度。池只有一个 upstream 时，两者可以落到同一服务。
- 池的 `name` 是显示名、`slug` 是 URL 标识；模型的 URL 标识为 `model_slug`，显示版本为 `model_version`，没有单独的 `model_name` 字段。

## 1. 凭据与池

管理地址为 `https://api.ea.modelbest.co`。从用户提供的 secret 文件或环境取得 `o5g_` Key，不写入 skill、Git 或回执。注册需要 operator 及以上权限；完整池管理需要 admin；有效权限取账号角色与 Key `role_cap` 的较低值。

以下命令假定 `EA_KEY` 已注入，`EA_RUN_DIR` 是本次登记资料目录：

```bash
EA_BASE=https://api.ea.modelbest.co
mkdir -p "$EA_RUN_DIR"
ea_api() {
  local ea_method="$1" ea_path="$2" ea_reply
  shift 2
  ea_reply="$(curl -fsS --connect-timeout 10 --max-time 30 \
    -X "$ea_method" -H "Authorization: Bearer ${EA_KEY:?}" \
    -H 'Content-Type: application/json' "$@" "$EA_BASE$ea_path")" || return
  printf '%s\n' "$ea_reply" | jq -e 'if .code == 0 then . else error(tojson) end'
}
ea_api GET /api/v1/me > "$EA_RUN_DIR/me.json"
ea_api GET /api/v1/pools > "$EA_RUN_DIR/pools.json"
```

核对 `.data.role`、`.data.token.role_cap`；有 admin 权限时可查询管理接口取得完整池配置。复用池须确认归属、已启用、方言一致、模型行为兼容。现有 Jemio 接入选择 `semantic-v5`、`recipe_mode=passthrough`；`managed` 会由 EA 合并初始化配方。未指定池时自动创建的版本池默认 managed。

需要新池时，把实际 slug/name 写入 `pool.json` 后提交：

```json
{"slug":"your-pool","name":"your-pool","dialect":"semantic-v5",
 "recipe_mode":"passthrough","enabled":true}
```

```bash
ea_api POST /api/v1/admin/pools --data-binary "@$EA_RUN_DIR/pool.json" \
  > "$EA_RUN_DIR/pool-response.json"
```

## 2. 注册 Gateway

把实际部署信息写入 `$EA_RUN_DIR/register.json`，例如：

```json
{
  "source_kind":"cybertron", "source_id":"cluster/tasks/gateway-job-id",
  "endpoint":"default", "model_slug":"your-model", "pool_slug":"your-pool",
  "dialect":"semantic-v5", "protocol_version":"5", "stability":"lab",
  "model_version":"实际模型版本", "ckpt_version":"实际权重身份",
  "inference_commit":"实际推理代码commit", "quantization":"",
  "realtime_url":"wss://reachable-gateway/v1/realtime?mode=audio&model=actual-model-id",
  "auto_register":true
}
```

`source_kind/source_id` 按真实部署填写。默认标为 lab；长期稳定服务才用 stable。v5 的 `mode=audio|omni` 保留在 URL，其余初始化配置经 `session.init`；`realtime_url` 不携带客户端 token。

```bash
ea_api POST /api/v1/register --data-binary "@$EA_RUN_DIR/register.json" \
  > "$EA_RUN_DIR/register-response.json"
jq -e '.data.accepted == true and .data.id > 0' "$EA_RUN_DIR/register-response.json"
EA_REGISTRATION_ID="$(jq -er '.data.id' "$EA_RUN_DIR/register-response.json")"
jq '.data | {id,model_slug,pool_slug,state,links}' "$EA_RUN_DIR/register-response.json"
```

保存完整回执，以返回的 `links.model/pool/track` 为准，不猜域名。回执没有 `pool_id/upstream_id`，需要时查管理接口。注册被接受不代表模型已就绪；必要时用 HTTP info/容量检查确认，不能把零 Worker 的登记报成可用。

## 3. 长期心跳与交付

在普通长期 Job 中维护一份心跳，与 Gateway 生命周期绑定，记录 Job、进程和 secret 路径；不依赖 notebook。以下循环复用上述函数和环境，失败写日志：

```bash
while true; do
  ea_api POST "/api/v1/register/$EA_REGISTRATION_ID/heartbeat" \
    >> "$EA_RUN_DIR/heartbeat.log" || printf 'EA heartbeat failed\n' >&2
  sleep 25
done
```

超过 90 秒无心跳会被摘流；恢复心跳可以重新激活被摘流的 upstream，但不会启用 disabled 的池。心跳异常需处理，不能只确认循环进程还在。

**注册成功、心跳已托管就立即汇报**：模型/池名、返回的 HTTPS/WSS 入口、就绪容量、登记 ID 和心跳 Job。只做必要健康与容量检查，不做冗长 probe 或模型对话。浏览器原生 WebSocket 用 EA 支持的 query `token` 携带客户端 Key；有后端代理时可用 Authorization。

## 4. 查询、更新和下线

| 操作 | API / 顺序 |
|---|---|
| 查询池 | `GET /api/v1/admin/pools`、`GET /api/v1/admin/pools/<id>` |
| 查询登记及 upstream ID | `GET /api/v1/admin/registrations?page=1&size=100`，有更多页则继续翻页 |
| 更新地址、权重、代码版本 | 同一部署身份重新 `POST /api/v1/register`，填写实际新版本；新部署新建登记，可复用兼容的固定池入口 |
| 修改池名 / URL | `PATCH /api/v1/admin/pools/<id>`，体为 `{"name":"新名","slug":"new-slug"}` |
| 修改模型名 / URL | 原部署身份重新 POST 登记，更新 `model_slug`、`model_version` 和 `pool_slug`；同步客户端 preset |
| 下线自己的登记 | 先停心跳 → `PATCH /api/v1/admin/upstreams/<id>`，体为 `{"state":"draining"}` → 等 `in_use=0` → `DELETE /api/v1/register/<id>` |
| 清理废弃池 | 确认归属并完成下线后，`DELETE /api/v1/admin/upstreams/<id>`；池无 upstream 后可 `DELETE /api/v1/admin/pools/<id>` |

DELETE 将登记标为 gone 并禁用 upstream，部署方另行停自己的 Gateway Job。下线时先停心跳，因为心跳会把 draining 改回 active。改池或 slug 前确认影响范围，避免改变其他部署共用的入口。

固定模型入口交接：先停旧心跳、将旧登记改为归档 slug，再下线，由新登记接管原 `model_slug`；DELETE 不会释放旧 slug。收尾复查旧登记为 gone，池容量和 `versions` 只包含保留的部署，新心跳持续成功。

`pool is disabled`：检查池的 enabled；`no upstream available`：检查心跳、upstream 健康及容量；401/403：检查 Key 和有效权限。连通性仍不清楚时再按平台指南做一次 HTTP upstream probe，检查业务结果 `data.ok`，不能仅看 HTTP 200。
