"""CLI for VLM Tile Patch Token Meter."""
import argparse
import json
from dataclasses import asdict
from typing import List, Optional
from .core import AudioInput, ImageInput, VLM_PROFILES, VLMTilePatchMeter, VideoInput


def _parse_dim(spec: str) -> tuple:
    w_s, h_s = spec.lower().split("x", 1)
    return int(w_s), int(h_s)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Compute VLM vision/video/audio token budgets")
    parser.add_argument("--profile", default="qwen2_vl_native", choices=sorted(VLM_PROFILES), help="VLM encoder profile")
    parser.add_argument("--image", action="append", default=[], help="Image WxH (repeatable)")
    parser.add_argument("--video", action="append", default=[], help="Video WxH@duration_s (repeatable)")
    parser.add_argument("--fps", type=float, default=1.0, help="Video sample FPS")
    parser.add_argument("--audio-sec", type=float, default=0.0, help="Audio duration in seconds")
    parser.add_argument("--text-tokens", type=int, default=512, help="Prompt text token count")
    parser.add_argument("--context-limit", type=int, default=32768, help="Target context window")
    args = parser.parse_args(argv)

    images = [ImageInput(*_parse_dim(s), label=f"image-{i}") for i, s in enumerate(args.image)]
    videos = []
    for i, s in enumerate(args.video):
        dim_part, dur_part = s.split("@", 1)
        w, h = _parse_dim(dim_part)
        videos.append(VideoInput(w, h, duration_s=float(dur_part), sample_fps=args.fps, label=f"video-{i}"))
    audios = [AudioInput(duration_s=args.audio_sec)] if args.audio_sec > 0 else []

    if not images and not videos and not audios:
        images = [ImageInput(1920, 1080, label="demo-1080p")]

    report = VLMTilePatchMeter().budget_request(
        profile=args.profile,
        images=images,
        videos=videos,
        audios=audios,
        text_tokens=args.text_tokens,
        context_limit=args.context_limit,
    )
    print(json.dumps(asdict(report), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
