# Dedicated LIS publisher model selection

The LIS realtime router selects and authorizes a deployment using its platform model/service ID, then removes that selector before forwarding. A dedicated one-model publisher can opt in to resolving an omitted upstream `model` from its own registered catalog:

```bash
GATEWAY_ALLOW_SINGLE_MODEL_DEFAULT=1
```

The setting defaults off. Only exactly one catalog entry permits the omitted model. Empty, ambiguous or inconsistent catalogs fail closed. An explicit model is always matched exactly; unknown service IDs are not treated as aliases. Mode and Worker capability validation remain unchanged.

This changes no Worker message, checkpoint, inference or trace format. LIS selects the service; Gateway continues selecting its internal pool. An image intended for LIS may set this environment variable in its own Dockerfile because developer serving-profile overrides are currently disallowed.

Candidate parent: `129045d5a70b79cf34cf7510c1ce5af4e046ad62`. Local checks execute the actual route body and actual catalog with a stub WebSocket/dispatcher: strict default, single-model opt-in, empty catalog, multi-model ambiguity, explicit unknown ID, explicit exact ID, invalid mode and duplicate identity. Results are in `analysis-runs/20261105-lis-instrumented-rtt/gateway-compat-20261106/candidate-check-result.json`. This does not establish a live LIS self-test or model inference pass.

No live service has been changed. A future image should layer just this gateway.py over the current immutable Gateway parent, enable the setting and keep the Worker asset unchanged. Platform-safe application remains pending because there is no supported developer Gateway-only update command.

The historical image's registrar sends endpoint/labels without model_info. A dedicated image must also explicitly set `GATEWAY_SINGLE_MODEL_ID=minicpm-o5` to bind that legacy default pool to the deployment's actual model. The binding accepts only the default pool and rejects contradictory declared Worker IDs. It does not infer identity from arbitrary labels. Session metadata reports the resolved model ID even when the upstream URL omits the selector.

Full isolated replay passed on host 34 in the exact Gateway image's Python environment, Docker network disabled: the unchanged platform WebSocket executor consumed the frozen profile, followed the actual no-model handshake and complete chat/close sequence through the real Gateway. A fake Worker supplied downstream events. Legacy registration, metadata identity and joinable trace were also checked. This is not a real GPU inference or platform pass.
