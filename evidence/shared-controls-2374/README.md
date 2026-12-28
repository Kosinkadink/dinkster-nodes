# Shared execution controls

The production canvas preserves independent MODEL, CLIP and VAE preferences on [nodes f0bddb11](https://github.com/Kosinkadink/dinkster-nodes/commit/f0bddb1198ee82170e84b2fe9e783eb7e9e2ce21). This is CPU and browser qualification, not a GPU or full runtime integration verdict.

## Exact qualification sources

- Nodes: f0bddb1198ee82170e84b2fe9e783eb7e9e2ce21, including helper 0.0.49.
- Host: 742a587e638b846391480fa4119d86c2229807f5.
- VAE-focused inference: ed656beb6c94f59c4acad6f6d02703ffab176c36.
- AIMDO Python source: 4872e0706ad7f266a268c5fd9f7e6cd80ff372b5; native allocator not exercised.

The source-path run passed 74 checks across shared controls, weight/Single, VAE nodes and sequence policy. Twelve sequence kernel/retry/conflict cases skipped because this VAE inference pin lacks sequence_split. Six additional current shared branch-reset regression cases passed for Layer split, VAE batch and VAE spatial, each with default and explicit placement. See the adjacent captured logs. Ruff passed for the controls source and tests. No hosted CI PASS is claimed.

## Browser edits survive workflow reopening

These captures use wire2 declarations from the exact nodes and host sources, production AppState/CanvasHost and mouse-driven row editors. JSON serialization, loadDocument and reopening preserved graph IDs and stored values. API list responses were intercepted; no inference server or backend workflow-save persistence ran. All captures were inspected.

Automatic defaults:

![Automatic defaults](automatic.png)

Manual MODEL shares use first GPU 65%, with the second GPU taking the remaining 35%. CLIP uses Layer split Require Exactly 3. VAE Spatial tiles Prefer Target 3 remains a limit, not an exact count:

![Spatial Prefer Target](spatial-prefer.png)

VAE Require Target 3 encodes an exact count:

![Spatial Require Target](spatial-require.png)

The selector keeps Batch items, Spatial tiles and Video chunks distinct. Its help states decode-only scope, independent-tile support or explicit tiled decode, and no automatic decode-method change:

![Spatial selector and help](spatial-selector.png)

Single GPU hides count, policy and manual-share controls without changing the encoder branches:

![Single GPU](single.png)

Tensor parallel and Video chunks remain distinct requests. This capture establishes selection, not adapter support; unsupported consumers must explain Prefer fallback or refuse Require:

![Distinct unsupported requests](unsupported.png)

CLIP Automatic hides stale policy/count controls while preserving the VAE branch:

![CLIP Automatic](clip-reset.png)

VAE Automatic then hides its stale controls. Runtime reset tests independently confirm only the routed clone clears split preferences:

![VAE Automatic](vae-reset.png)

## Runtime and delivery limits

Spatial Prefer Target uses an integer limit from 2 through 8. Require Target uses exact:N:require:spatial. Spatial encode and temporal splitting are unsupported, and chunks is not an alias. Disabled plain Prefer returns the original input; strict requests refuse. Automatic resets clone-local preferences only when hints are enabled.

Single tests use real CPU ModelPatchers with simulated GPU metadata. Existing weight-policy tests simulate placement functions. Actual VAE replica integration belongs to its caller owner and was not rerun here. No physical GPU dispatch, performance, model generation, package publication, merge or live-instance change occurred. This evidence-only branch adds no product changes to the qualified nodes head.
