"""Animate the three input selections for a few Key4hep ttbar test events."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from matplotlib.font_manager import FontProperties, findfont
from PIL import Image, ImageDraw, ImageFont
import torch

from analysis import DETECTORS, INK, MUTED, event_pca_figure, event_pca_limits, oblique_basis, setup_plotting
from compute_hit_pca import ARCHIVES, STUDY, extract_events

STAGES = {
    "hits": "Raw hits",
    "track_calohit": "Tracks + calo hits",
    "track_cluster": "Tracks + clusters",
}
SIZE = (1920, 1080)
FPS = 24
HOLD_FRAMES = 48
FADE_FRAMES = 8


def load_views(source, tfds_root, indices, device):
    inputs = STUDY / "inputs"
    runs = json.loads((inputs / "runs.json").read_text())
    idea = json.loads((inputs / "idea" / "runs.json").read_text())
    views = {index: {stage: {} for stage in STAGES} for index in indices}
    for stage in STAGES:
        for detector in DETECTORS:
            run = idea[stage] if detector == "idea" else runs[f"{detector}_{stage}"]
            dataset = tfds_root / detector / f"{detector}_edm_ttbar_full"
            events = extract_events(source / run["run_id"], dataset, indices, device, detector, stage)
            for index, event in zip(indices, events, strict=True):
                views[index][stage][detector] = event
            print(f"{detector.upper()} {STAGES[stage]}: {len(indices)} events", flush=True)
    return views


def render_grids(views, output):
    setup_plotting()
    basis = oblique_basis()
    limits = event_pca_limits((events for stages in views.values() for events in stages.values()), basis)
    grids = {}
    for index, stages in views.items():
        event_dir = output / str(index)
        event_dir.mkdir()
        grids[index] = {}
        for stage, events in stages.items():
            path = event_dir / f"{ARCHIVES[stage]}.png"
            event_pca_figure(events, path, basis, limits, show_view_names=False)
            with Image.open(path) as figure:
                width = 1872
                height = round(width * figure.height / figure.width)
                grids[index][stage] = figure.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    return grids


def compose(grid, title, event_label, fonts):
    frame = Image.new("RGB", SIZE, "white")
    frame.paste(grid, ((SIZE[0] - grid.width) // 2, 120))
    draw = ImageDraw.Draw(frame)
    heading, body = fonts
    draw.text((64, 34), title, font=heading, fill=INK, anchor="lt")
    draw.text((1856, 51), event_label, font=body, fill=INK, anchor="rt")
    draw.line([(64, 102), (1856, 102)], fill="#d8e2ea", width=2)
    draw.line([(64, 1008), (1856, 1008)], fill="#d8e2ea", width=2)
    draw.text((64, 1031), "RGB encodes PC1–3, fitted per detector, event and input selection.",
              font=body, fill=MUTED, anchor="lt")
    draw.text((1856, 1031), "Oblique 3D on the left, transverse on the right",
              font=body, fill=MUTED, anchor="rt")
    return frame


def render_video(grids, output):
    fonts = (
        ImageFont.truetype(findfont(FontProperties(family="DejaVu Sans", weight="bold")), 57),
        ImageFont.truetype(findfont(FontProperties(family="DejaVu Sans")), 27),
    )
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{SIZE[0]}x{SIZE[1]}", "-framerate", str(FPS), "-i", "pipe:0",
        "-vf", "scale=out_color_matrix=bt709,format=yuv420p", "-c:v", "libx264", "-threads", "4",
        "-preset", "veryfast", "-crf", "16", "-colorspace", "bt709", "-color_trc", "bt709",
        "-color_primaries", "bt709", "-movflags", "+faststart", str(output),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        with encoder.stdin as stream:
            for ordinal, stages in enumerate(grids.values(), start=1):
                label = f"tt̄ test event {ordinal} of {len(grids)}"
                for position, (stage, grid) in enumerate(stages.items()):
                    frame = compose(grid, STAGES[stage], label, fonts).tobytes()
                    for _ in range(HOLD_FRAMES):
                        stream.write(frame)
                    if position + 1 == len(STAGES):
                        continue
                    next_stage = tuple(STAGES)[position + 1]
                    for number in range(1, FADE_FRAMES + 1):
                        fraction = number / (FADE_FRAMES + 1)
                        blended = Image.blend(grid, stages[next_stage], fraction)
                        title = STAGES[stage if fraction < 0.5 else next_stage]
                        stream.write(compose(blended, title, label, fonts).tobytes())
        if encoder.wait() != 0:
            raise RuntimeError("FFmpeg could not encode the animation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="results/experiments/key4hep_full_inputs_100k")
    parser.add_argument("tfds_root", type=Path, help="Directory holding the full-view test samples")
    parser.add_argument("code", type=Path, help="Particleflow checkout at revision 120d94f6")
    parser.add_argument("--event-indices", nargs="+", type=int, default=[0, 2, 3],
                        help="Zero-based ttbar test indices for all four detectors")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=STUDY / "output" / "key4hep_input_modalities_events.mp4")
    args = parser.parse_args()
    indices = args.event_indices
    if min(indices) < 0 or len(set(indices)) != len(indices):
        parser.error("--event-indices must be unique and nonnegative")
    sys.path.insert(0, str(args.code.resolve()))
    torch.set_num_threads(4)
    views = load_views(args.source, args.tfds_root, indices, torch.device(args.device))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.output.parent) as scratch:
        scratch = Path(scratch)
        grids = render_grids(views, scratch)
        video = scratch / "events.mp4"
        render_video(grids, video)
        video.replace(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
