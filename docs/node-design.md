# First-party node design

Start with the task someone searches for. Find the nearest existing node, run the common case and identify what the user cannot do today. A new search result does not necessarily need a new implementation.

## Choose the smallest change that fits the task

- **Same operation, another name:** add a search term. Use a general title such as Resize when the operation works the same way across media. Keep familiar media-specific names searchable. Keep latent operations separate when their semantics differ.
- **Same operation, different starting values or layout:** declare a searchable preset. For example, a model-specific block layout opens Model Merge Blocks already configured. Users can still edit it. A preset must select the right ports as well as the right values.
- **Several operations users may want to change independently:** offer an editable blueprint. For example, KSampler combines preparation and sampling around Sampler Custom Advanced. Expose the everyday controls on the outside and keep the internal wiring understandable when opened.
- **Different algorithm or contract:** keep a distinct operation when combining would lose behavior. Comparing two images in a viewer and computing a difference image have different results. Matching output types alone do not justify consolidation.

Before changing a node's design, inputs, outputs or wiring, show rendered images of the current and proposed layouts plus a worked wiring example in the review itself. Mark which controls exist and which are proposed. Show what feeds each changed socket and where the result goes. Text diagrams are insufficient. Get approval before changing boundaries or retiring nodes. Prove equivalent results and saved-workflow behavior before replacing an implementation.

## Name what the user sees, preserve what the graph stores

- Start node titles, groups, and member and choice boxes with a capital: `Resize`, `Values`, `Limits`. A selector field is a row; its expanded box has a heading.
- Keep section headings short and use Title Case. Capitalize significant words: `Details`, `Source`, `More Outputs`, `Frame Selection`, `Frame Range at Selected FPS`. Apply this when adding or revising a heading. Leave unrelated headings alone.
- Use lowercase words separated by spaces for input and output sockets, fields and node editor rows, including acronyms and type names: `image a`, `cfg`, `vae`, `float`, `wipe divider (%)`. For Resize dimensions use `input width` and `input height` on the way in, `width` and `height` on the way out.
- Let the editor lowercase raw names and replace each underscore with a space. `noise_seed` needs no label. Authored row labels appear verbatim. Use one when it saves space or clarifies meaning: Int and Float show `min` and `max` for `minimum` and `maximum`. Keep Math Expression's `a`, `b`, `c` and `value` lowercase under `Values`.
- Preserve node types, port IDs, member keys, flattened API names, option values, state, wires, saved files and raw-name search. Match displayed names in help, search summaries and diagnostics. Do not recase user text, third-party labels, wire type chips, panels, dialogs or Settings.

## Keep the ordinary path short

Put the inputs and controls needed for the usual result together. Leave enough width to read values. Put occasional settings in a named collapsible section. Use a choice to show only controls relevant to the selected mode. Check the default width with long values, expanded sections and connected sockets.

Keep pass-through outputs and common measurements visible. Group related secondary outputs in a `Section` with `collapsed=True`. For example, Image Info keeps the image, width, height and count visible and puts ratio, megapixels and average in Details. Video Info keeps original measurements in Source so they cannot be mistaken for the edited clip's values.

Use folded header anchors by default. Where the shared editor supports named connected rows, opt in per section only when users need to distinguish wired outputs while folded. Preserve flattened output order and IDs in either layout. Folding must neither request unused work nor suppress connected outputs. Check several wires at a narrow width, expand the section and reopen a workflow saved before the change.

For variable counts use the shared ordered group controls instead of separate two-, four- and eight-input nodes. Grow on connection where appropriate or offer an add action. Keep related inputs and outputs together when moving a branch. Retain stable member identities, gaps, wires and per-item weights through reorder, removal and reopen. Enforce real constraints such as encoder roles and counts. Apply model defaults once on first connection; reconnecting must not overwrite edits.

Give non-obvious controls a tooltip that answers the decision a user faces. Explain both states of a switch, what is retained or discarded, and relevant tradeoffs. Give units, indexing, special values and rounding direction including ties where they matter. For example, a video size multiple rounds to the nearest multiple, halfway up; a crop can instead shrink to a multiple. Check the actual operation before borrowing wording. Avoid repeating the label, implementation details and developer testing notes.

## Check the change

Run `uv run --no-sync pytest tests/test_first_party_node_ids.py` after [setup](maintaining.md). The catalog check covers literal first-party row labels and headings, including nested alternatives. Existing exceptions are scoped to their declarations. Remove them as labels are fixed. Explain any proposed exception in review and obtain design approval.

Inspect the rendered node too, especially calculated labels, member prefixes, preset and blueprint layouts. Try each mode, connect and disconnect, add and reorder asymmetric values, then save and reopen. Check search, wires, edited values, tooltips and actual output, including a case that distinguishes the new behavior from the old one.
