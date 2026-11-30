# dinkster-nodes-remote

Default-installed client pack for catalog-driven remote nodes. It loads the
current `NodeSchema` catalog, exposes valid `dinkster.remote.*` nodes, uploads
asset inputs, submits authenticated jobs, forwards progress and previews, and
verifies downloaded output digests before adding them to Dinkster's asset vault.

Public catalogs are cached under the pack scratch directory and bound to their
catalog endpoint. Cache files are separated by expected environment and endpoints,
so switching between production and QA preserves each public catalog independently.
Authenticated catalogs are kept only in memory, never persisted,
and discarded when the bearer changes. Startup continues with the matching public
cache, or an empty remote pack, if discovery is unavailable. Each catalog request
selects the client's supported schema wire and reads the current bearer file.
Signed-in discovery uses the gateway's verified project context without decoding
JWT authority in the client. Policy-filtered schema changes trigger an atomic
worker reload even when the public catalog epoch is unchanged. Malformed entries
are skipped without hiding valid entries.

The engine supplies resolved addresses from its service table and the expected
`DINKSTER_REMOTE_ENVIRONMENT`. Before catalog discovery, the pack checks the
unauthenticated gateway environment document. A mismatch or unavailable document
disables remote nodes, including cached nodes; a subsequent valid document permits
recovery. QA invocation errors explicitly name QA services.

`dinkster-serve` accepts:

```text
--remote-catalog-base URL
--remote-gateway-base URL
--remote-auth-token-file PATH
--remote-catalog-poll-interval SECONDS
```

The equivalent environment variables are `DINKSTER_REMOTE_CATALOG_BASE`,
`DINKSTER_REMOTE_GATEWAY_BASE`, `DINKSTER_REMOTE_AUTH_TOKEN_FILE`, and
`DINKSTER_REMOTE_CATALOG_POLL_INTERVAL`. The gateway base defaults to the catalog
base. No network request is made when the catalog base is unset. Job polling
defaults to one second for image nodes and five seconds for
video nodes; `DINKSTER_REMOTE_IMAGE_POLL_INTERVAL` and
`DINKSTER_REMOTE_VIDEO_POLL_INTERVAL` override those intervals. The bearer token
file is read for each invocation so session rotation does not require
restarting the pack. With the host-supplied `DINKSTER_REMOTE_RUN_TOKEN_DIRECTORY`,
catalog discovery is anonymous and execution reads only the token named by the
SHA-256 of the host invocation's job reference. Project-run tokens are reread
before uploads, submissions, retries, polling and cancellation. Missing run
context or credentials never falls back to an install-wide token. Without a
token, schemas remain visible and invocation fails with a sign-in error.

`DINKSTER_REMOTE_PARTNER_MODE` optionally selects `fake` or `real` through the
job submission's `X-Dinkster-Partner-Mode` header. When unset, no override is sent:
QA gateway defaults to fake and production defaults to real. Production refuses
explicit fake jobs. `DINKSTER_REMOTE_FAKE_OUTCOME` optionally selects `success`,
`fail`, `timeout`, or `slow` through `X-Dinkster-Fake-Outcome`; it requires effective
fake mode (explicit fake, or an unset mode under QA). Invalid values fail pack
configuration. Both controls are read at process startup, not from node inputs,
and are sent only on job submissions, including retries. They do not change the
catalog, project or saved workflow and never grant real-partner permission.

## Upstream compatibility

- `ByteDance2DraftToFinalVideoNode`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_bytedance.py).
- `ByteDance2FirstLastFrameNode`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_bytedance.py).
- `ByteDance2ReferenceNode`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_bytedance.py).
- `ByteDance2ReferenceNodeV2`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_bytedance.py).
- `ByteDance2TextToVideoNode`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_bytedance.py).
- `ByteDanceCreateImageAsset`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_bytedance.py).
- `ByteDanceCreateVideoAsset`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_bytedance.py).
- `ByteDanceFirstLastFrameNode`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_bytedance.py).
- `ByteDanceImageToVideoNode`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_bytedance.py).
- `ByteDanceSeedAudio`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_bytedance.py).
- `ByteDanceSeedAudio15`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_bytedance.py).
- `ByteDanceSeedAudio15StemSeparation`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_bytedance.py).
- `ByteDanceSeedAudio15VideoToAudio`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_bytedance.py).
- `ByteDanceSeedAudio15VideoTranslation`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_bytedance.py).
- `ByteDanceSeedreamLayerSeparationNode`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_bytedance.py).
- `ByteDanceSeedreamLayerSeparationNodeV2`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_bytedance.py).
- `ByteDanceSeedreamNode`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_bytedance.py).
- `ByteDanceSeedreamNodeV2`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_bytedance.py).
- `ByteDanceSeedreamNodeV3`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_bytedance.py).
- `ByteDanceTextToVideoNode`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_bytedance.py).
- `ByteDanceVideoEnhanceNode`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_bytedance.py).
- `Tencent3DPartNode`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_hunyuan3d.py).
- `Tencent3DTextureEditNode`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_hunyuan3d.py).
- `TencentHunyuan3D36ImageToModelNode`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_hunyuan3d.py).
- `TencentHunyuan3D36TextToModelNode`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_hunyuan3d.py).
- `TencentImageToModelNode`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_hunyuan3d.py).
- `TencentModelTo3DUVNode`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_hunyuan3d.py).
- `TencentSmartTopologyNode`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_hunyuan3d.py).
- `TencentTextToModelNode`: Partner API node needs the remote gateway catalog and credential contract. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/07ba321a68cefffcdbfd7874bd2b18d41990c515/comfy_api_nodes/nodes_hunyuan3d.py).
