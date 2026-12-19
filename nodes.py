import json
import re
import shutil
import base64
import io
import hashlib
import subprocess
from datetime import datetime
import numpy as np
import torch
from pathlib import Path
from PIL import Image, ImageDraw, PngImagePlugin
import folder_paths
import comfy.utils
from comfy.cli_args import args
from aiohttp import web
from server import PromptServer


# --- Local patch: folder-name token resolution (matches ComfyUI Save Image) ---
# Supports %date:FORMAT% (yyyy/yy, MM/M, dd/d, hh/h, mm/m, ss/s) and the
# simpler %year%/%month%/%day%/%hour%/%minute%/%second% tokens. Not in upstream.
_DATE_RE = re.compile(r"%date:([^%]+)%")
_TOKEN_RE = re.compile(r"(yyyy|yy|MM|M|dd|d|hh|h|mm|m|ss|s)")


def _format_date(fmt: str, now: datetime) -> str:
    def sub(m):
        t = m.group(1)
        if t == "yyyy": return f"{now.year:04d}"
        if t == "yy":   return f"{now.year % 100:02d}"
        if t == "MM":   return f"{now.month:02d}"
        if t == "M":    return f"{now.month}"
        if t == "dd":   return f"{now.day:02d}"
        if t == "d":    return f"{now.day}"
        if t == "hh":   return f"{now.hour:02d}"
        if t == "h":    return f"{now.hour}"
        if t == "mm":   return f"{now.minute:02d}"
        if t == "m":    return f"{now.minute}"
        if t == "ss":   return f"{now.second:02d}"
        if t == "s":    return f"{now.second}"
        return m.group(0)
    return _TOKEN_RE.sub(sub, fmt)


def resolve_folder_tokens(folder: str) -> str:
    if not folder or "%" not in folder:
        return folder
    now = datetime.now()
    folder = _DATE_RE.sub(lambda m: _format_date(m.group(1), now), folder)
    folder = (folder.replace("%year%", f"{now.year:04d}")
                    .replace("%month%", f"{now.month:02d}")
                    .replace("%day%", f"{now.day:02d}")
                    .replace("%hour%", f"{now.hour:02d}")
                    .replace("%minute%", f"{now.minute:02d}")
                    .replace("%second%", f"{now.second:02d}"))
    return folder
# --- end local patch ---

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    print("[Vewd] cv2 not available: selected videos are left out of the output")

# Latest splat viewer screenshot per node; a selected splat outputs it
_screenshot_store = {}


# --- Local patch: contained media lookup ---
# Grid items carry client-supplied filename/subfolder/type. Resolve them only inside
# ComfyUI's temp/output/input folders. A temp item may since have been saved to output
# (and the reverse), so the other of the two is tried as well, like the grid's /view retry.
def resolve_media(filename, subfolder="", source_type="temp"):
    dirs = {"temp": folder_paths.get_temp_directory(), "output": folder_paths.get_output_directory(), "input": folder_paths.get_input_directory()}
    primary = source_type if source_type in dirs else "temp"
    order = [primary] + ([] if primary == "input" else ["output" if primary == "temp" else "temp"])
    for dir_type in order:
        base = Path(dirs[dir_type]).resolve()
        path = (base / (subfolder or "") / Path(filename or "").name).resolve()
        if path.is_relative_to(base) and path.is_file():
            return path
    return None
# --- end local patch ---


def extract_video_frames(video_path, max_frames=0):
    """Read all frames from a video file and return as (N, H, W, 3) float32 tensor."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # BGR -> RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)
        if max_frames > 0 and len(frames) >= max_frames:
            break
    cap.release()

    if not frames:
        raise RuntimeError(f"No frames read from video: {video_path}")

    # Stack to (N, H, W, 3) float32 normalized
    stacked = np.stack(frames, axis=0).astype(np.float32) / 255.0
    return torch.from_numpy(stacked)


def image_to_tensor(img):
    return torch.from_numpy(np.array(img.convert("RGB")).astype(np.float32) / 255.0).unsqueeze(0)


# --- Local patch: the grid selection as the output ---
# The frontend adds the selection to the queued prompt as `selected_media`, and only
# when something consumes Vewd's output. Images and videos load from disk, a splat
# outputs its viewer's latest screenshot, and every item is fitted to the first one's
# size so they form one batch.
def load_selection(items, node_id, max_frames):
    tensors = []
    for item in items:
        media_type = item.get("media_type")
        if media_type == "splat":
            if node_id in _screenshot_store:
                tensors.append(image_to_tensor(Image.open(io.BytesIO(_screenshot_store[node_id]))))
            continue
        if media_type not in ("image", "video") or (media_type == "video" and not HAS_CV2):
            continue
        path = resolve_media(item.get("filename", ""), item.get("subfolder", ""), item.get("type", "temp"))
        if path is None:
            print(f"[Vewd] Selected file not found: {item.get('filename', '')}")
        elif media_type == "video":
            tensors.append(extract_video_frames(path, max_frames))
        else:
            tensors.append(image_to_tensor(Image.open(path)))
    if not tensors:
        return None
    height, width = tensors[0].shape[1:3]
    batch = torch.cat([t if t.shape[1:3] == (height, width) else
                       comfy.utils.common_upscale(t.movedim(-1, 1), width, height, "bilinear", "disabled").movedim(1, -1)
                       for t in tensors], dim=0)
    print(f"[Vewd] Batch: {batch.shape[0]} frames ({width}x{height})")
    return batch
# --- end local patch ---


AUDIO_EXTS = {'.mp3', '.wav', '.ogg', '.flac', '.aac'}
AUDIO_CONVERT_TO_MP3 = AUDIO_EXTS - {'.mp3'}  # Convert these to MP3 on save


def copy_with_metadata(src_path, dst_path, seed=None):
    """Copy file, embedding seed as PNG metadata if applicable.
    For audio files in AUDIO_CONVERT_TO_MP3, converts to MP3 via ffmpeg.
    Other files are copied as they are."""
    ext = Path(src_path).suffix.lower()
    # Convert audio to MP3
    if ext in AUDIO_CONVERT_TO_MP3:
        try:
            result = subprocess.run(
                ["ffmpeg", "-y", "-i", str(src_path), "-codec:a", "libmp3lame", "-q:a", "2", str(dst_path)],
                capture_output=True, timeout=30
            )
            if result.returncode == 0:
                return
            print(f"[Vewd] ffmpeg conversion failed: {result.stderr.decode()[:200]}")
        except Exception as e:
            print(f"[Vewd] ffmpeg not available, copying as-is: {e}")
        # Fallback: copy original if ffmpeg fails
        shutil.copy2(src_path, Path(str(dst_path).rsplit('.', 1)[0] + ext))
        return
    if seed and ext == '.png':
        try:
            img = Image.open(src_path)
            meta = PngImagePlugin.PngInfo()
            # Preserve existing metadata
            if hasattr(img, 'text'):
                for k, v in img.text.items():
                    meta.add_text(k, v)
            meta.add_text("seed", str(seed))
            img.save(dst_path, pnginfo=meta)
            return
        except Exception:
            pass
    shutil.copy2(src_path, dst_path)

class Vewd:
    """
    Image viewer node with capture mode.
    Captures all images from the workflow automatically.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "input": ("IMAGE",),
                # --- Local patch: extra accumulate sockets (not in upstream) ---
                # In capture="input" mode every connected socket becomes its own grid
                # tile (any resolution). e.g. wire original -> input, upscaled -> input_2.
                "input_2": ("IMAGE",),
                "input_3": ("IMAGE",),
                "input_4": ("IMAGE",),
                # --- end local patch ---
                "folder": ("STRING", {"default": "C:/AI/comfy/ComfyUI/output/vewd"}),
                "filename_prefix": ("STRING", {"default": "vewd"}),
                "max_frames": ("INT", {"default": 0, "min": 0, "max": 9999, "step": 1, "tooltip": "Max video frames to extract (0 = all)"}),
                # --- Local patch: capture mode (not in upstream) ---
                # auto  = grab every image-emitting node in the workflow (whole-workflow scrape; matches vewdtab)
                # input = show only the tensor wired into this node's `input` socket
                "capture": (["auto", "input"], {"default": "auto", "tooltip": "auto = capture all workflow images; input = only the wired input"}),
                # --- end local patch ---
                # Local patch: hidden in the UI; the frontend sets it in the queued prompt (see load_selection)
                "selected_media": ("STRING", {"default": ""}),
                # --- Local patch: wire-driven prefix (not in upstream) ---
                # MUST stay last: appending keeps positional widget values of older
                # saved workflows aligned (inserting mid-list shifts them and breaks
                # max_frames/capture). Optional STRING socket — when connected, its
                # value (e.g. a shortened model name) is pushed into the grid's prefix
                # field at run time so saved files use it.
                "prefix": ("STRING", {"forceInput": True}),
                # --- end local patch ---
                # --- Local patch: video pass-in (not in upstream) ---
                # Socket for VHS Video Combine's `Filenames` output. The finished video
                # becomes one grid tile, whatever `capture` is set to. Appended after
                # `prefix` for the same positional-widget reason.
                "video": ("VHS_FILENAMES", {"tooltip": "Takes a file list, not frames: wire VHS Video Combine's Filenames output here. Its final video (mp4/webm/mov/mkv) or animation (gif/webp) is added to the grid as one tile, in either capture mode."}),
                # --- end local patch ---
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("output",)
    FUNCTION = "process"
    CATEGORY = "image"
    # --- Local patch: mark as a terminal node (not in upstream) ---
    # ComfyUI prunes any branch that doesn't reach an OUTPUT_NODE. Without this,
    # wiring a node solely into Vewd's input leaves that branch with no consumer,
    # so its upstream (e.g. Ultimate SD Upscale) never executes. Marking Vewd as an
    # output node forces its wired inputs to run, same as Preview Image / Save Image.
    OUTPUT_NODE = True
    # --- end local patch ---

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("NaN")

    def process(self, input=None, input_2=None, input_3=None, input_4=None, folder="", filename_prefix="vewd", prefix=None, max_frames=0, capture="auto", selected_media="", video=None, prompt=None, extra_pnginfo=None, unique_id=None):
        result = {"ui": {"vewd_images": []}}

        # Local patch: all connected accumulate sockets, in order (used by capture="input")
        wired_inputs = [t for t in (input, input_2, input_3, input_4) if t is not None]

        # Passthrough output uses the first connected socket (keeps downstream stable);
        # with nothing wired in, the output is the grid selection, else black.
        if wired_inputs:
            img_tensor = wired_inputs[0]
        else:
            img_tensor = load_selection(json.loads(selected_media or "[]"), str(unique_id), max_frames)
        if img_tensor is None:
            img_tensor = torch.zeros(1, 512, 512, 3)

        # --- Local patch: capture="input" — surface the wired tensor(s) as grid previews ---
        # Saves every connected accumulate socket (each frame of each), so original +
        # upscaled land as separate tiles at their own resolutions. Only emits when
        # something is wired in (skips the black fallback). The frontend listener drops
        # every other node's output while in "input" mode, so these are the sole sources.
        if capture == "input" and wired_inputs:
            try:
                temp_dir = folder_paths.get_temp_directory()
                Path(temp_dir).mkdir(parents=True, exist_ok=True)
                # Names hash the pixels and the prompt: an unchanged rerun reuses the
                # file (and the grid drops the repeat), while a new prompt with the
                # same pixels still gets a file carrying its own metadata.
                prompt_bytes = json.dumps(prompt, sort_keys=True).encode()

                # Embed prompt + workflow into the PNG, same as ComfyUI's SaveImage.
                # Without this the input-mode temp file has no graph, so a later save
                # produces a seed-only PNG (no prompt/workflow for metadata readers).
                metadata = None
                if not args.disable_metadata:
                    metadata = PngImagePlugin.PngInfo()
                    if prompt is not None:
                        metadata.add_text("prompt", json.dumps(prompt))
                    if extra_pnginfo is not None:
                        for k, v in extra_pnginfo.items():
                            metadata.add_text(k, json.dumps(v))

                ui_images = []
                for tensor in wired_inputs:
                    for i in range(tensor.shape[0]):
                        arr = (tensor[i].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                        fname = f"vewd_input_{hashlib.sha1(arr.tobytes() + prompt_bytes).hexdigest()[:16]}.png"
                        if not (Path(temp_dir) / fname).exists():
                            Image.fromarray(arr).save(Path(temp_dir) / fname, pnginfo=metadata)
                        ui_images.append({"filename": fname, "subfolder": "", "type": "temp"})
                # Emit under a private key (not "images") so ComfyUI doesn't draw its
                # native under-node preview — the Vewd grid is the only consumer.
                result["ui"] = {"vewd_images": ui_images}
            except Exception as e:
                print(f"[Vewd] input-mode preview save failed: {e}")
        # --- end local patch ---

        # --- Local patch: push wired prefix to the grid's prefix field ---
        # Wrap in a list: ComfyUI expects ui values to be lists and otherwise coerces
        # a bare string into list(str) — i.e. one element per character ("o","n",...).
        if prefix is not None and str(prefix).strip():
            result.setdefault("ui", {})["vewd_prefix"] = [str(prefix).strip()]
        # --- end local patch ---

        # --- Local patch: video pass-in ---
        # VHS_FILENAMES is (save_output, [paths]); the last animation path is the final
        # file (the audio-muxed one when audio is present). The grid fetches it via
        # /view, so it is described relative to the output or temp directory. mtime
        # lets the grid tell a new file apart from an older one with the same name
        # (temp/ is wiped at startup, so VHS reuses names).
        if video is not None:
            paths = [Path(p) for p in video[1] if Path(p).suffix.lower() in (".mp4", ".webm", ".mov", ".mkv", ".gif", ".webp")]
            if paths:
                path = paths[-1].resolve()
                item = None
                for dir_type, base in (("output", folder_paths.get_output_directory()), ("temp", folder_paths.get_temp_directory())):
                    try:
                        rel = path.relative_to(Path(base).resolve())
                    except ValueError:
                        continue
                    subfolder = rel.parent.as_posix()
                    item = {"filename": path.name, "subfolder": "" if subfolder == "." else subfolder,
                            "type": dir_type, "mtime": path.stat().st_mtime}
                    break
                if item:
                    result.setdefault("ui", {})["vewd_videos"] = [item]
                else:
                    print(f"[Vewd] video input is outside the output and temp folders, not shown: {path.name}")
        # --- end local patch ---

        result["result"] = (img_tensor,)
        return result


# --- Local patch: numbered names and kept extensions for save/export ---
# Continue numbering from the highest existing {pfx}_NNN{ext} in `directory`, so a
# later save or export never overwrites an earlier one. `counters` spans one request.
def next_number(directory, pfx, ext, counters):
    key = (pfx, ext)
    if key not in counters:
        pat = re.compile(re.escape(pfx) + r"_(\d+)" + re.escape(ext) + r"$", re.IGNORECASE)
        counters[key] = max((int(m.group(1)) for f in directory.iterdir() if (m := pat.match(f.name))), default=0)
    counters[key] += 1
    return counters[key]


def save_ext_for(filename):
    ext = Path(filename).suffix.lower()
    return ".mp3" if ext in AUDIO_CONVERT_TO_MP3 else (ext or ".png")
# --- end local patch ---


# Export API route
@PromptServer.instance.routes.post("/vewd/export")
async def export_selects(request):
    try:
        data = await request.json()
        folder = resolve_folder_tokens(data.get("folder", "").strip('"'))
        prefix = data.get("prefix", "select")
        images = data.get("images", [])

        if not folder or not images:
            return web.json_response({"success": False, "error": "Missing folder or images"})

        # Create selects subfolder
        selects_dir = Path(folder) / "selects"
        selects_dir.mkdir(parents=True, exist_ok=True)

        count = 0
        skipped = []
        counters = {}

        for img_info in images:
            # Support both old format (string) and new format (object with source info)
            if isinstance(img_info, str):
                filename = img_info
                subfolder = ""
                source_type = "temp"
                seed = None
            else:
                filename = img_info.get("filename", "")
                subfolder = img_info.get("subfolder", "")
                source_type = img_info.get("type", "temp")
                seed = img_info.get("seed")

            # Local patch: contained lookup; the fallback is a file already saved to `folder`
            src_path = resolve_media(filename, subfolder, source_type) or Path(folder) / Path(filename).name

            if src_path.is_file():
                # Local patch: keep the extension; seeded names continue {prefix}_{seed}_NNN
                save_ext = save_ext_for(filename)
                if seed:
                    new_name = f"{prefix}_{seed}_{next_number(selects_dir, f'{prefix}_{seed}', save_ext, counters):03d}{save_ext}"
                else:
                    orig_stem = Path(filename).stem
                    new_name = f"{prefix}_{orig_stem}{save_ext}"
                dst_path = selects_dir / new_name
                copy_with_metadata(src_path, dst_path, seed)
                count += 1
            else:
                skipped.append(filename)

        return web.json_response({"success": True, "count": count, "skipped": skipped, "folder": str(selects_dir)})

    except Exception as e:
        return web.json_response({"success": False, "error": str(e)})


# --- Local patch: drop restored grid tiles whose file is gone ---
# The grid is persisted in browser localStorage, but most entries point into temp/,
# which ComfyUI wipes at startup. restoreState asks here which entries still resolve
# and skips the rest.
@PromptServer.instance.routes.post("/vewd/exists")
async def media_exists(request):
    data = await request.json()
    paths = [resolve_media(item.get("filename", ""), item.get("subfolder", ""), item.get("type", "temp")) for item in data.get("items", [])]
    return web.json_response({"mtimes": [p.stat().st_mtime if p else None for p in paths]})
# --- end local patch ---


# Save API route (saves to folder directly, not /selects)
@PromptServer.instance.routes.post("/vewd/save")
async def save_images(request):
    try:
        data = await request.json()
        folder = resolve_folder_tokens(data.get("folder", "").strip('"'))
        prefix = data.get("prefix", "vewd")
        images = data.get("images", [])

        if not folder or not images:
            return web.json_response({"success": False, "error": "Missing folder or images"})

        save_dir = Path(folder)
        save_dir.mkdir(parents=True, exist_ok=True)

        count = 0
        skipped = []
        # Local patch: name saved files prefix_NNN; the seed stays in PNG metadata
        counters = {}

        for img_info in images:
            if isinstance(img_info, str):
                filename = img_info
                subfolder = ""
                source_type = "temp"
                seed = None
            else:
                filename = img_info.get("filename", "")
                subfolder = img_info.get("subfolder", "")
                source_type = img_info.get("type", "temp")
                seed = img_info.get("seed")

            # Local patch: contained lookup; the fallback is a file already saved to `folder`
            src_path = resolve_media(filename, subfolder, source_type) or Path(folder) / Path(filename).name

            if src_path.is_file():
                save_ext = save_ext_for(filename)
                new_name = f"{prefix}_{next_number(save_dir, prefix, save_ext, counters):03d}{save_ext}"
                dst_path = save_dir / new_name
                copy_with_metadata(src_path, dst_path, seed)
                count += 1
            else:
                skipped.append(filename)

        return web.json_response({"success": True, "count": count, "skipped": skipped, "folder": str(save_dir)})

    except Exception as e:
        return web.json_response({"success": False, "error": str(e)})


# Screenshot upload endpoint — stores base64 PNG for IMAGE output
@PromptServer.instance.routes.post("/vewd/screenshot")
async def upload_screenshot(request):
    try:
        data = await request.json()
        image_data = data.get("image", "")
        node_id = data.get("node_id", "default")

        # Strip data URL prefix
        if "," in image_data:
            image_data = image_data.split(",", 1)[1]

        img_bytes = base64.b64decode(image_data)
        _screenshot_store[node_id] = img_bytes

        return web.json_response({"success": True})
    except Exception as e:
        return web.json_response({"success": False, "error": str(e)})


WAVEFORM_COLORS = [
    (70, 130, 200),   # blue
    (200, 75, 100),   # pink
    (70, 190, 120),   # green
    (200, 160, 60),   # gold
    (140, 90, 200),   # purple
    (200, 110, 50),   # orange
    (60, 170, 170),   # cyan
    (200, 65, 65),    # red
]


# --- Local patch: waveform colour matches the client's ---
# The same 32-bit string hash as hashString in vewd.js, so a cached waveform keeps
# the colour the grid drew. Python's hash() of a str changes on every restart.
def waveform_color(name):
    h = 0
    for c in name:
        h = (h * 31 + ord(c)) & 0xFFFFFFFF
    if h >= 1 << 31:
        h -= 1 << 32
    return WAVEFORM_COLORS[abs(h) % len(WAVEFORM_COLORS)]
# --- end local patch ---


def generate_waveform(audio_path, width=256, height=256):
    """Generate a waveform thumbnail image from an audio file.
    Uses ffmpeg to decode to raw PCM, then draws the waveform.
    Color is deterministic per filename for consistency."""
    try:
        # Decode audio to raw 16-bit mono PCM via ffmpeg
        result = subprocess.run(
            ["ffmpeg", "-i", str(audio_path), "-f", "s16le", "-ac", "1", "-ar", "22050", "-"],
            capture_output=True, timeout=15
        )
        if result.returncode != 0:
            return None
        raw = result.stdout
        if len(raw) < 4:
            return None
        # Parse PCM samples
        samples = np.frombuffer(raw[:len(raw) // 2 * 2], dtype="<i2").astype(np.float32)
        # Normalize
        peak = np.max(np.abs(samples)) or 1.0
        samples = samples / peak
        # Downsample to width bins
        bin_size = max(1, len(samples) // width)
        bins = len(samples) // bin_size
        trimmed = samples[:bins * bin_size].reshape(bins, bin_size)
        maxes = np.max(trimmed, axis=1)
        mins = np.min(trimmed, axis=1)
        color = waveform_color(audio_path.name)
        # Draw
        img = Image.new("RGB", (width, height), (17, 17, 17))
        draw = ImageDraw.Draw(img)
        mid = height // 2
        for x in range(min(bins, width)):
            y_top = int(mid - maxes[x] * mid * 0.75)
            y_bot = int(mid - mins[x] * mid * 0.75)
            draw.line([(x, y_top), (x, y_bot)], fill=color)
        # Center line
        draw.line([(0, mid), (width - 1, mid)], fill=(40, 40, 40))
        return img
    except Exception as e:
        print(f"[Vewd] Waveform generation failed: {e}")
        return None


@PromptServer.instance.routes.get("/vewd/waveform")
async def get_waveform(request):
    """Generate and return a waveform thumbnail for an audio file.
    Caches the result in output/vewd-cache/ for persistence across restarts."""
    try:
        filename = request.query.get("filename", "")
        subfolder = request.query.get("subfolder", "")
        source_type = request.query.get("type", "temp")

        if not filename:
            return web.json_response({"error": "Missing filename"}, status=400)

        cache_dir = Path(folder_paths.get_output_directory()) / "vewd-cache"
        cache_name = Path(filename).stem + "_waveform.png"
        cache_path = cache_dir / cache_name

        # --- Local patch: rebuild the cache when the source is newer ---
        # The cache is keyed by name, and temp/ reuses names after a restart, so a
        # name-only hit would serve the waveform and audio of an older file. The cache
        # alone is served once the source is gone.
        audio_path = resolve_media(filename, subfolder, source_type)
        if audio_path is None:
            if cache_path.exists():
                return web.Response(body=cache_path.read_bytes(), content_type="image/png")
            return web.json_response({"error": "File not found"}, status=404)
        if cache_path.exists() and audio_path.stat().st_mtime <= cache_path.stat().st_mtime:
            return web.Response(body=cache_path.read_bytes(), content_type="image/png")
        # --- end local patch ---

        img = generate_waveform(audio_path, width=800, height=200)
        if img is None:
            return web.json_response({"error": "Waveform generation failed"}, status=500)

        # Save to cache
        cache_dir.mkdir(parents=True, exist_ok=True)
        img.save(cache_path, format="PNG")

        # Also cache the source audio file for playback after temp is cleared
        audio_cache_path = cache_dir / Path(filename).name
        if audio_cache_path.resolve() != audio_path:
            try:
                shutil.copy2(audio_path, audio_cache_path)
            except Exception as e:
                print(f"[Vewd] Audio cache failed: {e}")

        return web.Response(body=cache_path.read_bytes(), content_type="image/png")
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


@PromptServer.instance.routes.get("/vewd/find_latest")
async def find_latest(request):
    """Find the latest file matching a prefix in the output directory.
    Used for nodes like ACE-Step that save files but don't expose them via executed event."""
    try:
        prefix = request.query.get("prefix", "")
        if not prefix:
            return web.json_response({"error": "Missing prefix"}, status=400)

        output_dir = Path(folder_paths.get_output_directory()).resolve()
        # prefix could be "ace-step/text2music" → search in output/ace-step/ for text2music*
        if "/" in prefix:
            parts = prefix.rsplit("/", 1)
            search_dir = (output_dir / parts[0]).resolve()
            file_prefix = parts[1]
        else:
            search_dir = output_dir
            file_prefix = prefix

        # Local patch: keep the search inside the output folder
        if not search_dir.is_relative_to(output_dir) or not search_dir.is_dir():
            return web.json_response({"error": "Directory not found"}, status=404)

        # Find newest file matching prefix
        audio_exts = {'.mp3', '.wav', '.ogg', '.flac', '.aac'}
        matches = [f for f in search_dir.iterdir()
                   if f.is_file() and f.name.startswith(file_prefix) and f.suffix.lower() in audio_exts]

        if not matches:
            return web.json_response({"error": "No matching files"}, status=404)

        latest = max(matches, key=lambda f: f.stat().st_mtime)
        # Return path relative to output dir
        rel_path = latest.relative_to(output_dir)
        subfolder = str(rel_path.parent) if rel_path.parent != Path(".") else ""

        return web.json_response({
            "filename": latest.name,
            "subfolder": subfolder.replace("\\", "/"),
            "type": "output"
        })
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


NODE_CLASS_MAPPINGS = {
    "Vewd": Vewd,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Vewd": "Vewd",
}
