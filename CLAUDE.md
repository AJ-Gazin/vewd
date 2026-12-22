# CLAUDE.md — vewd

ComfyUI custom node: an image/media viewer (`Vewd`) that shows a thumbnail grid of
workflow outputs, with save/export/heart tooling. A sibling repo `../vewdtab` is the
same idea as a right-side panel (no canvas node, so it can only auto-capture).

## Fork / local-patch model
This repo is upstream-maintained by `spiritform`; we run a fork (`AJ-Gazin/vewd`).
- Remotes: `origin` = the fork (push here), `upstream` = spiritform (source of truth).
- Update flow: `git fetch upstream && git rebase upstream/main`, resolve conflicts at
  the `Local patch` sentinels, `git push origin main --force-with-lease`, restart ComfyUI.
- **Wrap every local change in `--- Local patch: <name> ---` … `--- end local patch ---`
  (or `// Local patch:` in JS) so it's greppable during rebases.** `grep -rn "Local patch"`.

## Architecture — the one thing to internalize
There are **two independent mechanisms**, and confusing them causes most bugs:

1. **Python node (`nodes.py` `Vewd.process`)** runs at graph-execution time. It only
   produces the `IMAGE` passthrough output and an optional `ui` dict. It does **not**
   populate the grid (except by emitting a private `ui` key the frontend reads).
2. **Frontend (`web/vewd.js`)** owns the grid. It listens to the global ComfyUI
   `executed` event and adds *any* node's image outputs to the grid. **Saving/exporting
   is also frontend-driven**: the save button (`s`) POSTs the selection to `/vewd/save`,
   and auto-export POSTs newly hearted items to `/vewd/export`, using the DOM field values
   (`folderInput.value`, `prefixInput.value`) — the Python `folder`/`filename_prefix`
   params are only defaults that seed those fields. There is no manual export button.

With nothing wired into `input`, the passthrough is the grid selection. The frontend's
`/prompt` wrapper writes it into the queued prompt as Vewd's `selected_media` input, but
only when that prompt links Vewd's output to a consumer; `process()` loads it with
`load_selection`. An unconnected Vewd loads nothing. A selected splat outputs the splat
viewer's last screenshot, the one piece of state the server keeps (`/vewd/screenshot`).

So: to change *what shows in the grid* → frontend listener. To change *how files are
named/written* → the HTTP route handlers in `nodes.py`. To change *the passthrough
tensor* → `Vewd.process`.

Each Vewd node has its own grid widget (`node.vewdWidget`). The listener routes by
`detail.node`: a Vewd node's own event goes to that node's grid, and any other node's
output goes to every Vewd node in `auto` capture. Both look nodes up in the workflow on
screen (`vewdNodes()`, subgraph interiors included) when the event arrives.

## Gotchas (learned the hard way)
- **`OUTPUT_NODE = True` is required** for the node to be a terminal. Without it, a branch
  wired *only* into Vewd's input gets pruned by ComfyUI's demand-driven executor and never
  runs. Vewd behaves like Preview/Save Image.
- **`ui` values must be lists.** `{"ui": {"key": "abc"}}` gets coerced to `list("abc")` =
  `['a','b','c']`. Always emit `{"ui": {"key": [value]}}` and unwrap `[0]` on the frontend.
- **Custom `ui` keys avoid native previews.** Returning `ui.images` makes ComfyUI draw its
  own under-node image preview. To feed the grid *without* that, emit under a private key
  (we use `vewd_images`) and handle it in the frontend listener.
- **Append new inputs at the END of `INPUT_TYPES`.** Widget values in saved workflows are
  positional; inserting an input mid-list shifts them and corrupts later widgets
  (e.g. `max_frames` gets `capture`'s value). `forceInput` STRING = a socket, not a widget.
- **`nodeCreated` runs before a loaded workflow is configured.** `node.id` and restored
  widget values aren't set yet — do **not** cache them there. Keep a live `node` reference
  (`node.vewdWidget`, `vewdNodes()`) and read `node.id` / widget values at event time.
- The widgets `folder`, `filename_prefix`, `selected_media` are spliced out of
  `node.widgets` in `nodeCreated`, so they are never saved in the workflow: a saved Vewd
  node's `widgets_values` is `[max_frames, capture, <DOM widget>]`. Tools that map
  `widgets_values` onto the schema by position misread it. The comfy CLI's conversion
  gives `folder=0`, `filename_prefix="input"`, `max_frames=""` and resets `capture` to
  `auto`, so run and edit workflows that contain Vewd from the frontend.
- **Per-node state goes in `node.properties`, never localStorage keyed by `node.id`.**
  `node.id` is unassigned in `nodeCreated`, so upstream's `vewd_${node.id}` key was one
  key shared by every Vewd node in every workflow. Folder, prefix and the auto/lock
  toggles are `node.properties.save_folder` / `save_prefix` / `auto_export` /
  `lock_selection`. They are seeded in `nodeCreated` and re-applied in `onConfigure`
  (which runs after a saved node's properties are merged in). `vewd_last_settings` in
  localStorage only seeds brand-new nodes. Re-ordering widgets can't break these.
- Upstream's `executed` handler skips `Vewd` and `PreviewImage` sources; the fork skips
  only `PreviewImage`, because input-mode capture and the wired prefix arrive as the Vewd
  node's own `executed` event.
- **Any PNG the node writes itself must embed the graph.** `capture="input"` mode writes
  its own temp PNGs from the wired tensor; these MUST be saved with a `PngInfo` carrying
  `prompt` + every `extra_pnginfo` key (i.e. `workflow`), exactly like ComfyUI's SaveImage —
  otherwise the saved file is metadata-less (seed-only) and tools like Image-MetaHub can't
  read the prompt/workflow. `copy_with_metadata` only *preserves* existing chunks; it can't
  add a graph that was never embedded. Auto-capture is exempt (it scrapes ComfyUI's own
  temp files, which already carry the graph). Respect the `--disable-metadata` server flag.

## Features that exercise the above (see git log + `Local patch` blocks for detail)
- `capture` combo: `auto` (scrape whole workflow) vs `input` (only this node's wired
  tensors). Input mode emits `vewd_images`; the listener guard drops other nodes. Its
  temp PNGs are named by a hash of the pixels and the prompt, so an unchanged rerun
  reuses the file and the grid's dedupe drops the repeat.
- Multi-input accumulate sockets `input`/`input_2..4`; passthrough output = first connected.
- Wire-driven `prefix` socket → `vewd_prefix` ui round-trip → fills the prefix field;
  the field is disabled while the socket is wired.
- `video` socket (`VHS_FILENAMES`, e.g. VHS Video Combine's `Filenames`) → `vewd_videos`
  ui key → one tile (mp4/webm/mov/mkv as video, gif/webp as image), in either capture
  mode. Pair it with `capture=input` to show only that video. The item carries the
  file's `mtime`, and the grid's dedupe key (`vewdSeenKey`) includes it when present:
  ComfyUI wipes `temp/` at startup, so VHS reuses temp names, and a name-only key would
  hide the new file.
- On page load `restoreState` asks `/vewd/exists` which persisted image/video entries
  still resolve and drops the rest (and any whose recorded `mtime` no longer matches),
  remapping `tagged` indices. Without it, entries pointing into the wiped `temp/` come
  back as blank tiles.
- Grids are routed per node, but every Vewd node still persists to the one `vewd_state`
  key in localStorage, so two Vewd nodes restore the same tiles after a reload. A Vewd
  inside a subgraph gets tiles but adds no selection to the prompt: its prompt id is the
  execution id (`12:44`), not `node.id`.
- Save naming (`copy_selection`, shared by both routes): `/vewd/save` writes
  `prefix_NNN.ext` (seed kept in PNG metadata, not the name). `/vewd/export`
  (heart → `selects/`) writes `prefix_seed_NNN.ext`, or `prefix_<source stem>.ext`
  without a seed. Numbered names continue from the files already in the folder; an empty
  folder means `output/vewd`. Both keep the source extension (wav/flac/ogg/aac become
  mp3) and return `skipped` for sources they can't find, which the save toast reports.
- Auto-export remembers what it sent (`state.exported`, persisted in `vewd_state`) and
  exports only hearts it hasn't sent yet.
- Saved marker: tiles written by a save or an auto-export dim and get a ✓ (`markSaved`).
  Each item keeps `savedAt`, not a flag, so `restoreState` can drop the mark when the file
  under that name was written after the save. Browser downloads don't mark tiles.
- Every client-supplied filename/subfolder/type is resolved by `resolve_media` in
  `nodes.py`, which keeps the lookup inside ComfyUI's temp/output/input folders.

## Verifying changes
No automated tests for the node UI. After editing, restart ComfyUI and run a workflow;
watch the server console for `[Vewd]` logs and the browser console for `[Vewd]` warnings.
`todo.md` tracks planned work (a button that sends the selection downstream).
