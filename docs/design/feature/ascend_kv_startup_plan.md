# Ascend Beam KV startup plans

The Ascend V2 Beam worker adds its resolved memory plan to the native vLLM
startup-plan fingerprint. vLLM owns the persisted schema and lookup, including
the device, rank and free-memory checks. vLLM-Ascend converts a physical byte
budget into the value consumed by the engine.

## Resolved plan

After model load, the Beam runtime has allocated its workspace and resolved
its capture shapes. The worker adds the following factors before the native
budget call when startup plans are enabled and KV memory is automatic.

| Factor | Source |
| --- | --- |
| Requested memory in bytes | The Ascend worker's resolved device memory target |
| Beam batch limit | The allocated Beam workspace capacity |
| Reserved bytes | Workspace, constraint tables, stage and suffix buffers, and private Prefill KV pages |
| Graph plan | Ordered TND workspace groups, BSND and Decode shapes, and layout dimensions |

Every TND group captures in order and shares one FIA workspace candidate
list. Each capture pass owns its own lists. The ascending bucket sequence
still serves replay matching. BSND capture has separate scratch. For nonempty
Prefill plans the private page count is the largest TND bucket rounded up in
128-token blocks, plus the graph batch limit. The native scheduler only sees
its logical blocks.

The graph accounting policy is a compatibility marker for changes to
measurement semantics that are absent from the exported factors. Eager Beam
uses a null graph plan. An empty graph plan has a null accounting policy.
The snapshot is held through warmup. vLLM computes the complete fingerprint
at lookup and save, so a later change in effective model length can cause a
safe miss.

## Budget and capture

1. On an automatic miss the native worker accounts for the static GR
   reservation. The GR worker then measures the free-memory delta of a
   temporary capture before persistent KV allocation and deducts it once.
2. On a hit or with explicit KV bytes, the native worker applies its usual
   conversion. The GR worker skips its temporary capture.
3. A startup with graphs binds persistent KV and captures the graphs it will
   replay. Native warmup can save its own physical budget recommendation
   using the measured formal capture and the static reservation.

The worker logs its source and temporary capture count once per successful
budget decision. A probe that measures zero bytes still counts. The model
load phase resets the decision. Weight updates drain work, close graphs, and
refresh and recapture using the existing persistent KV.

Failed probes restore the original KV views after synchronization. If
synchronization fails, the graph manager retains the temporary resources
until cleanup can be retried. After a failed budget decision, retry startup
with a fresh worker and model configuration. The worker rejects both another
budget call and a model reload because the native attention layer
registrations still belong to its compilation configuration. Formal capture
requires persistent KV.
