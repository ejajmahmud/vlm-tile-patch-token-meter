import contextlib
import io
import json
import unittest
from vlm_tile_patch_token_meter import (
    AudioInput,
    ImageInput,
    VLMTilePatchMeter,
    VideoInput,
)
from vlm_tile_patch_token_meter.cli import main


class TestVLMTilePatchTokenMeter(unittest.TestCase):
    def test_internvl_dynamic_tile_selects_aspect_grid_and_thumbnail(self):
        meter = VLMTilePatchMeter()
        b = meter.meter_image(ImageInput(1792, 896), profile="internvl_dynamic")
        # 2:1 aspect ratio at 448px tiles -> (4, 2) or (2, 1) + thumbnail
        self.assertEqual(b.grid_dims[0], b.grid_dims[1] * 2)
        self.assertGreater(b.tile_count, 2)
        self.assertEqual(b.tokens, b.tile_count * 256)

    def test_qwen2_vl_native_smart_resize_respects_max_pixels(self):
        meter = VLMTilePatchMeter()
        b = meter.meter_image(ImageInput(6000, 4000), profile="qwen2_vl_native")
        w, h = b.resized_size
        self.assertEqual(w % 28, 0)
        self.assertEqual(h % 28, 0)
        self.assertLessEqual(w * h, 16384 * 28 * 28)
        self.assertEqual(b.tokens, (w // 28) * (h // 28))

    def test_video_temporal_pooling_and_audio_track(self):
        meter = VLMTilePatchMeter()
        vid_no_aud = meter.meter_video(VideoInput(560, 560, duration_s=10.0, sample_fps=1.0, has_audio=False), "qwen2_vl_native")
        vid_with_aud = meter.meter_video(VideoInput(560, 560, duration_s=10.0, sample_fps=1.0, has_audio=True), "qwen2_vl_native")
        # 10 frames / temporal_patch_size=2 -> 5 temporal groups * 400 tokens = 2000
        self.assertEqual(vid_no_aud.tokens, 2000)
        self.assertEqual(vid_with_aud.tokens, 2000 + 250)

    def test_audio_metering_math(self):
        meter = VLMTilePatchMeter()
        aud = meter.meter_audio(AudioInput(duration_s=12.0), profile="gemini_multimodal")
        self.assertEqual(aud.tokens, 12 * 32)

    def test_budget_report_detects_context_overflow(self):
        meter = VLMTilePatchMeter()
        rep = meter.budget_request(
            profile="llava_anyres",
            images=[ImageInput(1024, 1024), ImageInput(1024, 1024)],
            text_tokens=2000,
            context_limit=4096,
        )
        self.assertFalse(rep.fits_context)
        self.assertGreater(len(rep.recommendations), 0)

    def test_cli_parses_images_videos_and_audio(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(["--profile", "internvl_dynamic", "--image", "1280x720", "--video", "640x480@4", "--audio-sec", "5"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertGreater(data["total_image_tokens"], 0)
        self.assertGreater(data["total_video_tokens"], 0)
        self.assertEqual(data["total_audio_tokens"], 125)
