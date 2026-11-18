# 默认参考音频

Jemio 和 demo-adapter-fc 使用同一份物料，文件名、音频 ID 和默认配置统一为 `zh_fix` / `en_fix`，不保留旧别名。

| ID | 文件 | 原始格式 | 时长 | 来源 |
| --- | --- | --- | --- | --- |
| `zh_fix` | `zh_fix.wav` | 16 kHz 单声道 | 6.016 秒 | `/user/houyueran/Data/ref_HT_audio/ref_minicpm_signature_fix.wav` |
| `en_fix` | `en_fix.wav` | 48 kHz 单声道 | 14.251 秒 | `/user/houyueran/Data/ref_HT_audio/F409-379_clip_310-324_fix.wav` |

两份文件都保留来源原件，SHA-256：

```text
b5b40ca8879bf167f357d495fac44f660d9ee0c67c71c7723745698b23415c4b  zh_fix.wav
3a37d984560e736e7d91ba5bd4d2e29b326ae724de65038dabf2398c24bdf770  en_fix.wav
```

Jemio 浏览器加载参考音频时转成 16 kHz 单声道。Gallery 的 `/api/demos/_audio` 在服务端完成同样的格式转换并缓存结果；16 kHz 单声道原件直接返回，磁盘上的原文件不改变。demo-adapter 的参考音频上传接口也会将上传内容转成 16 kHz 单声道。

2026-11-18 核对来源文件的 SHA-256、采样率、声道数及所有默认配置引用。代码提交不代表已有部署自动更新；部署时还需核对 `PLAYGROUND_AUDIO_ROOT` 等外部物料目录和配置覆盖。

本次检查：Python / JSON 语法、配置引用、音频格式及 SHA-256 核对通过。未运行模型端到端测试，未重启 Gateway / Worker。
