# Native TP loading and acceleration configuration

The Worker backend accepts two model configuration fields:

```json
{
  "model": {
    "deployment_mode": "tp2",
    "stage_experts_on_cpu": true,
    "acceleration_config": {
      "hardware": "pro5000",
      "mode": "tp",
      "devices": ["cuda:0", "cuda:1"]
    }
  }
}
```

Use one backend process with two visible GPUs. Do not launch with torchrun.
The `acceleration_config` object is passed through the ordinary backend startup
to the package's public `make_config`; hardware-specific option validation belongs
to accel. Explicit model options override `O5_ACCELERATION_CONFIG_JSON`. When
`stage_experts_on_cpu` is null or absent, `O5_STAGE_EXPERTS_ON_CPU=1` enables it.
Explicit true/false takes precedence over that environment flag.

For the qualified PRO5000 configuration, start the process with
`PYTORCH_ALLOC_CONF=garbage_collection_threshold:0.8` and
`O5_GPU_MEMORY_FRACTION=0.95`. The loader sets that fraction on both selected
devices before loading weights and reports it in the deployment engine metadata.
An unset fraction preserves PyTorch's existing allocation policy.

When PRO5000 persistent head split is selected, the loader explicitly calls
`set_window_enabled(False)` on both freshly initialized native duplex decoders
before attaching accel. Native FC otherwise starts with its window switch on
even when its configured mode is off. This configuration supports append/reset
only; advertise `O5_FRONTEND_SLIDING_WINDOW_MODES=off` for that deployment.

Staging loads the unchanged checkpoint on CPU, converts floating parameters to
the existing BF16 dtype, moves dense and modality modules to the owner GPU, then
runs native initialization and accel attachment in their original order. Raw
routed experts remain on CPU until accel creates their two GPU shards. There is
no model forward during this placement interval. This avoids first placing the
entire raw expert tensor on GPU0 before sharding. It does not change inference
arithmetic. The loader rejects unsupported layer layouts; single-card modes
reject staging. A failed placement restores every temporarily removed expert
module before propagating the error.

`BuildResult.engine.expert_staging` and the checkpoint load report expose the
selected placement. Acceleration options and enabled operators are reported by
the package through the existing `acceleration_info` startup log.

Backend shutdown runs accel detach before dropping model, view and deployment
references. Detach owns outstanding operator work, streams and hook restoration.
A failure propagates to the supervisor; shutdown does not report success after
an unsuccessful drain.

## Validation recorded on 2026-11-08

CPU gates passed using the existing 9045 project environment:

- `tests/test_staged_expert_loading.py`: weight values and module identities,
  expert exclusion during placement, restoration on placement/layout failures,
  TP initialization/attachment order and configuration precedence.
- `tests/test_backend_shutdown.py`: drain order, reference cleanup, repeated
  shutdown and drain failure propagation.
- `tests/test_external_acceleration_options.py`: public configuration factory,
  environment JSON, explicit overrides and shared init/attach config.

These checks do not establish new GPU performance or full deployment acceptance.
Those are recorded against the release's actual frozen commits, checkpoint,
images and service IDs in the release evidence directory.
