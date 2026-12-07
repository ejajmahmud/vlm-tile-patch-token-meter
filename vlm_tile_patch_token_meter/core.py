"""Exact multimodal token meter for dynamic tile-grid and native-patch VLM encoders."""
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class VLMProfile:
    """Encoder geometry and tokenization rules for a multimodal VLM family."""

    name: str
    mode: str  # "dynamic_tile", "native_patch", "fixed_tile"
    tile_size: int
    patch_size: int
    spatial_merge: int
    min_tiles: int = 1
    max_tiles: int = 12
    include_thumbnail: bool = True
    tokens_per_tile: Optional[int] = None
    min_pixels: int = 256 * 28 * 28
    max_pixels: int = 1280 * 28 * 28
    temporal_patch_size: int = 2
    audio_frame_hz: float = 25.0  # tokens/sec after encoder pooling


VLM_PROFILES: Dict[str, VLMProfile] = {
    "internvl_dynamic": VLMProfile(
        name="internvl_dynamic",
        mode="dynamic_tile",
        tile_size=448,
        patch_size=14,
        spatial_merge=2,
        min_tiles=1,
        max_tiles=12,
        include_thumbnail=True,
        tokens_per_tile=256,  # (448/14)^2 / 2^2 = 256
        temporal_patch_size=1,
        audio_frame_hz=25.0,
    ),
    "qwen2_vl_native": VLMProfile(
        name="qwen2_vl_native",
        mode="native_patch",
        tile_size=28,
        patch_size=14,
        spatial_merge=2,
        min_pixels=4 * 28 * 28,
        max_pixels=16384 * 28 * 28,
        temporal_patch_size=2,
        audio_frame_hz=25.0,
    ),
    "llava_anyres": VLMProfile(
        name="llava_anyres",
        mode="dynamic_tile",
        tile_size=336,
        patch_size=14,
        spatial_merge=1,
        min_tiles=1,
        max_tiles=6,
        include_thumbnail=True,
        tokens_per_tile=576,  # (336/14)^2 = 576
        temporal_patch_size=1,
        audio_frame_hz=25.0,
    ),
    "gemini_multimodal": VLMProfile(
        name="gemini_multimodal",
        mode="fixed_tile",
        tile_size=768,
        patch_size=16,
        spatial_merge=2,
        min_tiles=1,
        max_tiles=1,
        include_thumbnail=False,
        tokens_per_tile=258,
        temporal_patch_size=1,
        audio_frame_hz=32.0,
    ),
}


@dataclass(frozen=True)
class ImageInput:
    width: int
    height: int
    label: str = "image"


@dataclass(frozen=True)
class VideoInput:
    width: int
    height: int
    duration_s: float
    source_fps: float = 30.0
    sample_fps: float = 1.0
    max_frames: int = 256
    has_audio: bool = False
    label: str = "video"


@dataclass(frozen=True)
class AudioInput:
    duration_s: float
    sample_rate: int = 16000
    label: str = "audio"


@dataclass
class MediaTokenBreakdown:
    """Detailed geometric and token breakdown for a single media asset."""

    media_type: str
    label: str
    profile: str
    original_size: Tuple[int, int]
    resized_size: Tuple[int, int]
    grid_dims: Tuple[int, int]
    tile_count: int
    patch_count: int
    tokens: int
    padding_waste_ratio: float
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MultimodalBudgetReport:
    """Combined multimodal + text token budget report and optimization hints."""

    profile: str
    total_image_tokens: int
    total_video_tokens: int
    total_audio_tokens: int
    total_media_tokens: int
    text_tokens: int
    grand_total_tokens: int
    context_limit: int
    fits_context: bool
    utilization_pct: float
    items: List[MediaTokenBreakdown]
    recommendations: List[str]


def _round_by_factor(val: int, factor: int) -> int:
    return max(factor, int(round(val / float(factor))) * factor)


def _select_best_tile_grid(width: int, height: int, tile_size: int, min_tiles: int, max_tiles: int) -> Tuple[int, int]:
    """Select (cols, rows) minimizing aspect ratio distortion with area tie-breaker."""
    aspect = width / float(max(1, height))
    candidates: List[Tuple[int, int]] = []
    for n in range(min_tiles, max_tiles + 1):
        for cols in range(1, n + 1):
            if n % cols == 0:
                rows = n // cols
                candidates.append((cols, rows))
    candidates = sorted(set(candidates), key=lambda gr: gr[0] * gr[1])

    best_grid = (1, 1)
    best_diff = float("inf")
    area = width * height
    for cols, rows in candidates:
        target_aspect = cols / float(rows)
        diff = abs(aspect - target_aspect)
        target_area = 0.5 * tile_size * tile_size * (cols * rows)
        if diff < best_diff:
            best_diff = diff
            best_grid = (cols, rows)
        elif abs(diff - best_diff) < 1e-9 and area > target_area:
            best_grid = (cols, rows)
    return best_grid


class VLMTilePatchMeter:
    """Computes exact VLM vision, video, and audio token consumption."""

    def resolve_profile(self, profile: str) -> VLMProfile:
        key = profile.strip().lower()
        if key not in VLM_PROFILES:
            raise KeyError(f"Unknown VLM profile: {profile}. Known: {sorted(VLM_PROFILES)}")
        return VLM_PROFILES[key]

    def _tokens_per_tile(self, prof: VLMProfile) -> int:
        if prof.tokens_per_tile is not None:
            return prof.tokens_per_tile
        side = prof.tile_size // prof.patch_size
        return max(1, (side // prof.spatial_merge) ** 2)

    def meter_image(self, image: ImageInput, profile: str = "internvl_dynamic") -> MediaTokenBreakdown:
        if image.width <= 0 or image.height <= 0:
            raise ValueError("Image width and height must be positive")
        prof = self.resolve_profile(profile)

        if prof.mode == "fixed_tile":
            toks = self._tokens_per_tile(prof)
            if image.width <= 384 and image.height <= 384 and prof.name == "gemini_multimodal":
                # Small images fit in a single base representation
                tiles = 1
            else:
                tiles = 1
            patches = (prof.tile_size // prof.patch_size) ** 2
            return MediaTokenBreakdown(
                media_type="image",
                label=image.label,
                profile=prof.name,
                original_size=(image.width, image.height),
                resized_size=(prof.tile_size, prof.tile_size),
                grid_dims=(1, 1),
                tile_count=tiles,
                patch_count=patches,
                tokens=toks * tiles,
                padding_waste_ratio=0.0,
            )

        if prof.mode == "dynamic_tile":
            cols, rows = _select_best_tile_grid(
                image.width, image.height, prof.tile_size, prof.min_tiles, prof.max_tiles
            )
            canvas_w = cols * prof.tile_size
            canvas_h = rows * prof.tile_size
            # Fit inside canvas preserving aspect ratio
            scale = min(canvas_w / float(image.width), canvas_h / float(image.height))
            fit_w = int(round(image.width * scale))
            fit_h = int(round(image.height * scale))
            waste = max(0.0, 1.0 - ((fit_w * fit_h) / float(canvas_w * canvas_h)))

            grid_tiles = cols * rows
            total_tiles = grid_tiles + (1 if (prof.include_thumbnail and grid_tiles > 1) else 0)
            toks_per_tile = self._tokens_per_tile(prof)
            patches_per_tile = (prof.tile_size // prof.patch_size) ** 2
            return MediaTokenBreakdown(
                media_type="image",
                label=image.label,
                profile=prof.name,
                original_size=(image.width, image.height),
                resized_size=(canvas_w, canvas_h),
                grid_dims=(cols, rows),
                tile_count=total_tiles,
                patch_count=total_tiles * patches_per_tile,
                tokens=total_tiles * toks_per_tile,
                padding_waste_ratio=round(waste, 4),
                details={"thumbnail_included": total_tiles > grid_tiles, "tokens_per_tile": toks_per_tile},
            )

        # Native patch encoder (e.g. Qwen2-VL smart-resize to multiple of patch*merge=28)
        factor = prof.patch_size * prof.spatial_merge
        h_bar = _round_by_factor(image.height, factor)
        w_bar = _round_by_factor(image.width, factor)
        pixels = h_bar * w_bar
        if pixels > prof.max_pixels:
            beta = math.sqrt((image.height * image.width) / float(prof.max_pixels))
            h_bar = max(factor, int(math.floor(image.height / beta / factor)) * factor)
            w_bar = max(factor, int(math.floor(image.width / beta / factor)) * factor)
        elif pixels < prof.min_pixels:
            beta = math.sqrt(prof.min_pixels / float(image.height * image.width))
            h_bar = int(math.ceil(image.height * beta / factor)) * factor
            w_bar = int(math.ceil(image.width * beta / factor)) * factor

        patch_cols = w_bar // prof.patch_size
        patch_rows = h_bar // prof.patch_size
        merged_cols = patch_cols // prof.spatial_merge
        merged_rows = patch_rows // prof.spatial_merge
        tokens = max(1, merged_cols * merged_rows)
        return MediaTokenBreakdown(
            media_type="image",
            label=image.label,
            profile=prof.name,
            original_size=(image.width, image.height),
            resized_size=(w_bar, h_bar),
            grid_dims=(merged_cols, merged_rows),
            tile_count=1,
            patch_count=patch_cols * patch_rows,
            tokens=tokens,
            padding_waste_ratio=0.0,
            details={"factor": factor, "merged_grid": [merged_cols, merged_rows]},
        )

    def meter_audio(self, audio: AudioInput, profile: str = "qwen2_vl_native") -> MediaTokenBreakdown:
        if audio.duration_s < 0:
            raise ValueError("duration_s cannot be negative")
        prof = self.resolve_profile(profile)
        tokens = int(math.ceil(audio.duration_s * prof.audio_frame_hz))
        return MediaTokenBreakdown(
            media_type="audio",
            label=audio.label,
            profile=prof.name,
            original_size=(int(audio.duration_s * 1000), audio.sample_rate),
            resized_size=(tokens, 1),
            grid_dims=(tokens, 1),
            tile_count=0,
            patch_count=tokens,
            tokens=tokens,
            padding_waste_ratio=0.0,
            details={"duration_s": audio.duration_s, "frame_hz": prof.audio_frame_hz},
        )

    def meter_video(self, video: VideoInput, profile: str = "qwen2_vl_native") -> MediaTokenBreakdown:
        if video.duration_s < 0 or video.sample_fps <= 0:
            raise ValueError("duration_s must be >= 0 and sample_fps > 0")
        prof = self.resolve_profile(profile)
        eff_fps = min(video.source_fps, video.sample_fps)
        sampled_frames = min(video.max_frames, max(1, int(math.ceil(video.duration_s * eff_fps))))

        frame_breakdown = self.meter_image(ImageInput(video.width, video.height, label=video.label), profile=profile)
        temporal_groups = int(math.ceil(sampled_frames / float(max(1, prof.temporal_patch_size))))
        vision_tokens = temporal_groups * frame_breakdown.tokens
        audio_tokens = int(math.ceil(video.duration_s * prof.audio_frame_hz)) if video.has_audio else 0

        return MediaTokenBreakdown(
            media_type="video",
            label=video.label,
            profile=prof.name,
            original_size=(video.width, video.height),
            resized_size=frame_breakdown.resized_size,
            grid_dims=frame_breakdown.grid_dims,
            tile_count=frame_breakdown.tile_count * sampled_frames,
            patch_count=frame_breakdown.patch_count * sampled_frames,
            tokens=vision_tokens + audio_tokens,
            padding_waste_ratio=frame_breakdown.padding_waste_ratio,
            details={
                "sampled_frames": sampled_frames,
                "temporal_groups": temporal_groups,
                "per_frame_tokens": frame_breakdown.tokens,
                "vision_tokens": vision_tokens,
                "audio_tokens": audio_tokens,
            },
        )

    def budget_request(
        self,
        profile: str = "qwen2_vl_native",
        images: Sequence[ImageInput] = (),
        videos: Sequence[VideoInput] = (),
        audios: Sequence[AudioInput] = (),
        text_tokens: int = 0,
        context_limit: int = 32768,
    ) -> MultimodalBudgetReport:
        items: List[MediaTokenBreakdown] = []
        img_toks = 0
        vid_toks = 0
        aud_toks = 0

        for im in images:
            b = self.meter_image(im, profile=profile)
            items.append(b)
            img_toks += b.tokens
        for vd in videos:
            b = self.meter_video(vd, profile=profile)
            items.append(b)
            vid_toks += b.tokens
        for au in audios:
            b = self.meter_audio(au, profile=profile)
            items.append(b)
            aud_toks += b.tokens

        media_toks = img_toks + vid_toks + aud_toks
        grand = media_toks + text_tokens
        fits = grand <= context_limit
        util = (grand / float(max(1, context_limit))) * 100.0

        recs: List[str] = []
        if not fits:
            recs.append(f"Over context limit by {grand - context_limit} tokens; lower video sample_fps or downscale images.")
        high_waste = [it for it in items if it.padding_waste_ratio > 0.30]
        if high_waste:
            recs.append(f"{len(high_waste)} item(s) exceed 30% aspect-padding waste; pre-crop or switch to native_patch profile.")

        return MultimodalBudgetReport(
            profile=profile,
            total_image_tokens=img_toks,
            total_video_tokens=vid_toks,
            total_audio_tokens=aud_toks,
            total_media_tokens=media_toks,
            text_tokens=text_tokens,
            grand_total_tokens=grand,
            context_limit=context_limit,
            fits_context=fits,
            utilization_pct=round(util, 2),
            items=items,
            recommendations=recs,
        )
