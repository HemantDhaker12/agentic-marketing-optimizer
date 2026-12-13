"""Multimodal creative inspection engine for JPG, carousel, MP4 video segments, and text-only ads."""

from __future__ import annotations

import hashlib
import json
import re
import threading
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

import cv2
from PIL import Image, ImageDraw
from pydantic import BaseModel, ConfigDict, Field

from .data_engine import AdRow, DataEngine
from .llm_client import LLMClient, encode_image_data_url
from .metric_engine import compute_video_segment_cta_rate, round_output

PROMPT_VERSION = "creative_v1"


class TimelineObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    timestamp_ms: int
    timestamp_label: str
    observation: str


class CreativeObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ad_id: str
    media_type: Literal["image", "carousel", "video", "text_only"]
    media_paths: list[str]
    ad_copy: str | None
    cta: str | None
    inspected_window_ms: list[int] | None = None
    product_visibility: str
    on_screen_text: list[str] = Field(default_factory=list)
    product_count: int | None = None
    offers_and_incentives: list[str] = Field(default_factory=list)
    branding: str
    composition: str
    cta_visibility: str
    visual_summary: str
    timeline_observations: list[TimelineObservation] = Field(default_factory=list)
    audio_analyzed: bool = False
    cache_hit: bool = False
    source_ids: list[str] = Field(default_factory=list)


class VideoSegmentInspectionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ad_id: str
    delivery_id: str | None = None
    segment_start_ms: int
    segment_end_ms: int
    window_label: str
    visual_observation: CreativeObservation
    segment_metrics: list[dict[str, Any]] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)


class CreativeComparisonResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ad_a: CreativeObservation
    ad_b: CreativeObservation
    copy_differs: bool
    cta_differs: bool
    media_differs: bool
    playback_window_differs: bool
    structural_differences: list[str] = Field(default_factory=list)
    visual_differences_summary: str
    source_ids: list[str] = Field(default_factory=list)


def format_ms_label(ms: int) -> str:
    total_sec = ms / 1000.0
    mins = int(total_sec // 60)
    secs = total_sec - (mins * 60)
    if abs(secs - round(secs)) < 0.05:
        return f"{mins:02d}:{int(round(secs)):02d}"
    return f"{mins:02d}:{secs:04.1f}"


def _resize_image_bytes(img_bytes: bytes, max_dim: int = 512, quality: int = 80) -> bytes:
    with Image.open(BytesIO(img_bytes)) as im:
        rgb = im.convert("RGB")
        if max(rgb.size) > max_dim:
            rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        buf = BytesIO()
        rgb.save(buf, format="JPEG", quality=quality)
        return buf.getvalue()


def _build_contact_sheet(
    labeled_images: list[tuple[str, bytes]],
    cols: int = 3,
    cell_size: int = 320,
    quality: int = 82,
) -> bytes:
    """Combine >3 frames/slides into a single labeled contact-sheet JPEG (for 3-image-capped providers)."""
    n = len(labeled_images)
    rows = max(1, (n + cols - 1) // cols)
    pad = 8
    header_h = 22
    sheet_w = cols * (cell_size + pad) + pad
    sheet_h = rows * (cell_size + header_h + pad) + pad
    canvas = Image.new("RGB", (sheet_w, sheet_h), color=(24, 24, 24))
    draw = ImageDraw.Draw(canvas)

    for idx, (label, img_bytes) in enumerate(labeled_images):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_size + pad)
        y0 = pad + r * (cell_size + header_h + pad)
        draw.text((x0 + 4, y0 + 4), label[:36], fill=(255, 230, 120))
        with Image.open(BytesIO(img_bytes)) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((cell_size, cell_size), Image.Resampling.LANCZOS)
            canvas.paste(rgb, (x0, y0 + header_h))

    buf = BytesIO()
    canvas.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def extract_video_frames(
    video_path: Path,
    start_ms: int | None = None,
    end_ms: int | None = None,
    max_frames: int = 6,
    max_dim: int = 640,
) -> tuple[list[tuple[int, bytes]], int]:
    """Extract timestamped JPEG keyframes from an MP4 file, optionally restricted to [start_ms, end_ms]."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {video_path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_ms = int(round((frame_count / fps) * 1000.0)) if frame_count > 0 and fps > 0 else 0

        win_start = max(0, int(start_ms)) if start_ms is not None else 0
        win_end = min(duration_ms, int(end_ms)) if (end_ms is not None and duration_ms > 0) else duration_ms
        if end_ms is not None and win_end < win_start:
            win_end = win_start

        if win_end <= win_start:
            sample_ts = [win_start]
        elif max_frames <= 1:
            sample_ts = [(win_start + win_end) // 2]
        else:
            # Sample evenly across the requested range; keep end slightly inside duration
            safe_end = max(win_start, win_end - 40)
            step = (safe_end - win_start) / float(max_frames - 1)
            sample_ts = sorted({int(round(win_start + i * step)) for i in range(max_frames)})

        frames: list[tuple[int, bytes]] = []
        for ts in sample_ts:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(ts))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            if max(h, w) > max_dim:
                scale = max_dim / float(max(h, w))
                frame = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))))
            ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if ok_enc and len(buf) > 0:
                frames.append((ts, buf.tobytes()))
        return frames, duration_ms
    finally:
        cap.release()


class CreativeCache:
    """Thread-safe JSON disk cache with shared visual-asset indexing across the 88 media files."""

    def __init__(self, cache_path: str | Path = "code/.cache/creative_cache.json") -> None:
        self.cache_path = Path(cache_path)
        self._lock = threading.Lock()
        self._data: dict[str, dict[str, Any]] = {}
        # Secondary index: "{asset_sha16}|{window_key}" -> cached observation dict
        self._asset_index: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if self.cache_path.exists():
            try:
                self._data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                self._data = {}
        for k, v in self._data.items():
            if not isinstance(v, dict):
                continue
            asset_hash = v.get("asset_hash")
            win = v.get("inspected_window_ms")
            win_key = f"{win[0]}-{win[1]}" if (isinstance(win, list) and len(win) == 2) else "full"
            if asset_hash:
                self._asset_index.setdefault(f"{asset_hash}|{win_key}", v)

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            return self._data.get(key)

    def get_by_asset(self, asset_hash: str, window_key: str) -> dict[str, Any] | None:
        with self._lock:
            return self._asset_index.get(f"{asset_hash}|{window_key}")

    def index_asset(self, asset_hash: str, window_key: str, value: dict[str, Any]) -> None:
        with self._lock:
            self._asset_index.setdefault(f"{asset_hash}|{window_key}", value)

    def all_entries(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return dict(self._data)

    def put(self, key: str, value: dict[str, Any], asset_hash: str | None = None, window_key: str | None = None) -> None:
        with self._lock:
            self._data[key] = value
            if asset_hash and window_key:
                idx_key = f"{asset_hash}|{window_key}"
                self._asset_index[idx_key] = value
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._data, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.cache_path)

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._data)

    @property
    def indexed_asset_count(self) -> int:
        with self._lock:
            return len(self._asset_index)


_STOPWORDS = frozenset(
    {
        "what", "when", "where", "which", "with", "from", "that", "this", "these", "those",
        "does", "show", "shown", "shows", "showing", "visible", "appear", "appears",
        "compare", "comparison", "creative", "video", "image", "frame", "frames", "segment",
        "window", "opening", "shot", "scene", "content", "details", "detail", "identify",
        "describe", "check", "verify", "visual", "elements", "element", "between", "about",
        "only", "text", "copy", "brand", "into", "over", "under", "within", "before", "after",
    }
)


def _can_cached_answer_focus(obs_dict: dict[str, Any], focus_question: str | None) -> bool:
    """Return True if an existing shared visual observation already covers focus_question."""
    if not focus_question or not focus_question.strip():
        return True
    summary = str(obs_dict.get("visual_summary", "")).strip()
    if not summary:
        return False

    # Build searchable grounded corpus from already-verified visual fields
    parts = [
        summary,
        str(obs_dict.get("product_visibility", "")),
        str(obs_dict.get("branding", "")),
        str(obs_dict.get("composition", "")),
        str(obs_dict.get("cta_visibility", "")),
        " ".join(str(x) for x in (obs_dict.get("on_screen_text") or [])),
        " ".join(str(x) for x in (obs_dict.get("offers_and_incentives") or [])),
        " ".join(str(t.get("observation", "")) for t in (obs_dict.get("timeline_observations") or []) if isinstance(t, dict)),
    ]
    if obs_dict.get("product_count") is not None:
        parts.append(f"product_count {obs_dict['product_count']}")
    corpus = " ".join(parts).lower()

    # General creative/opening inspection queries are answered by any rich visual entry
    tokens = [w for w in re.findall(r"[a-z0-9]{4,}", focus_question.lower()) if w not in _STOPWORDS]
    if not tokens:
        return True
    # Check if at least one concrete focus token appears (stem prefix match) or count matches
    return any(tok[:5] in corpus for tok in tokens)


class CreativeEngine:
    """Grounded multimodal inspector for images, carousels, MP4 segments, and text-only ads."""

    def __init__(
        self,
        data_engine: DataEngine,
        llm_client: LLMClient | None = None,
        cache: CreativeCache | None = None,
    ) -> None:
        self.data_engine = data_engine
        self.llm = llm_client
        self.cache = cache or CreativeCache()
        self.stats_hits = 0
        self.stats_misses = 0
        self._media_hash_cache: dict[tuple[str, ...], str] = {}
        self._warm_shared_index()

    def _media_asset_hash(self, ad: AdRow) -> str:
        key = tuple(ad.media_paths)
        if key in self._media_hash_cache:
            return self._media_hash_cache[key]
        h = hashlib.sha256()
        for rel in ad.media_paths:
            fpath = self.data_engine.dataset_dir / rel
            if fpath.exists():
                h.update(rel.encode("utf-8"))
                h.update(fpath.read_bytes())
        digest = h.hexdigest()[:16]
        self._media_hash_cache[key] = digest
        return digest

    def _warm_shared_index(self) -> None:
        """Index any pre-existing verified entries in creative_cache.json by pure media hash + window."""
        for _k, entry in self.cache.all_entries().items():
            if not isinstance(entry, dict):
                continue
            aid = entry.get("ad_id")
            if not aid or aid not in self.data_engine.ads:
                continue
            ad = self.data_engine.ads[aid]
            if not ad.media_paths:
                continue
            ahash = self._media_asset_hash(ad)
            win = entry.get("inspected_window_ms")
            win_key = f"{win[0]}-{win[1]}" if (isinstance(win, list) and len(win) == 2) else "full"
            self.cache.index_asset(ahash, win_key, entry)

    def _media_type(self, ad: AdRow) -> Literal["image", "carousel", "video", "text_only"]:
        if not ad.media_paths:
            return "text_only"
        if len(ad.media_paths) > 1:
            return "carousel"
        p = ad.media_paths[0].lower()
        if p.endswith(".mp4"):
            return "video"
        return "image"

    def _compute_cache_key(
        self,
        ad: AdRow,
        window_ms: tuple[int, int] | None,
        focus_question: str | None,
    ) -> str:
        h = hashlib.sha256()
        h.update((ad.ad_id + "\n" + (ad.ad_copy or "") + "\n" + (ad.cta or "")).encode("utf-8"))
        for rel in ad.media_paths:
            fpath = self.data_engine.dataset_dir / rel
            if fpath.exists():
                h.update(rel.encode("utf-8"))
                h.update(fpath.read_bytes())
        provider = self.llm.config.vision_provider if self.llm else "offline"
        model = self.llm.config.vision_model if self.llm else "offline"
        win_str = f"{window_ms[0]}-{window_ms[1]}" if window_ms else "full"
        focus_hash = hashlib.sha256((focus_question or "").encode("utf-8")).hexdigest()[:12]
        return f"{ad.ad_id}|{provider}|{model}|{PROMPT_VERSION}|{win_str}|{focus_hash}|{h.hexdigest()[:16]}"

    def inspect_creative(
        self,
        ad_id: str,
        window_ms: tuple[int, int] | None = None,
        focus_question: str | None = None,
        max_video_frames: int = 6,
    ) -> CreativeObservation:
        if ad_id not in self.data_engine.ads:
            raise KeyError(f"Unknown ad_id: {ad_id}")
        ad = self.data_engine.ads[ad_id]
        mtype = self._media_type(ad)
        win_key = f"{window_ms[0]}-{window_ms[1]}" if window_ms else "full"
        cache_key = self._compute_cache_key(ad, window_ms, focus_question)

        cached = self.cache.get(cache_key)
        if cached is not None:
            self.stats_hits += 1
            obs = CreativeObservation.model_validate(cached)
            obs.cache_hit = True
            return obs

        # Check Shared Visual Asset Index (reuses verified media scans across focus questions & shared assets)
        asset_hash = self._media_asset_hash(ad) if ad.media_paths else None
        if asset_hash is not None:
            shared = self.cache.get_by_asset(asset_hash, win_key)
            if shared is not None and _can_cached_answer_focus(shared, focus_question):
                self.stats_hits += 1
                adapted = dict(shared)
                adapted["ad_id"] = ad.ad_id
                adapted["ad_copy"] = ad.ad_copy
                adapted["cta"] = ad.cta
                adapted["media_paths"] = list(ad.media_paths)
                adapted["source_ids"] = [ad.ad_id] + list(ad.media_paths)
                obs = CreativeObservation.model_validate(adapted)
                obs.cache_hit = True
                return obs

        self.stats_misses += 1

        # Text-only ads require no vision call
        if mtype == "text_only":
            obs = CreativeObservation(
                ad_id=ad.ad_id,
                media_type="text_only",
                media_paths=[],
                ad_copy=ad.ad_copy,
                cta=ad.cta,
                inspected_window_ms=list(window_ms) if window_ms else None,
                product_visibility="Text-only ad; no image or video media attached.",
                on_screen_text=[],
                product_count=0,
                offers_and_incentives=[],
                branding=ad.brand,
                composition="Text-only unit (copy + CTA).",
                cta_visibility=f"CTA button: {ad.cta}" if ad.cta else "No CTA label.",
                visual_summary=f"Text-only ad for {ad.brand}. Copy: {ad.ad_copy or 'none'}. CTA: {ad.cta or 'none'}.",
                timeline_observations=[],
                audio_analyzed=False,
                cache_hit=False,
                source_ids=[ad.ad_id],
            )
            self.cache.put(cache_key, obs.model_dump())
            return obs

        # Prepare visual frames from local disk
        raw_labeled_frames: list[tuple[str, bytes]] = []
        frame_labels: list[str] = []
        sampled_timestamps: list[int] = []

        if mtype in ("image", "carousel"):
            for idx, rel in enumerate(ad.media_paths):
                fpath = self.data_engine.dataset_dir / rel
                if not fpath.exists():
                    continue
                resized = _resize_image_bytes(fpath.read_bytes(), max_dim=512, quality=80)
                lbl = f"Slide {idx + 1} ({Path(rel).name})"
                raw_labeled_frames.append((lbl, resized))
                frame_labels.append(lbl)
        elif mtype == "video":
            fpath = self.data_engine.dataset_dir / ad.media_paths[0]
            s_ms = window_ms[0] if window_ms else None
            e_ms = window_ms[1] if window_ms else None
            frames, duration_ms = extract_video_frames(
                fpath, start_ms=s_ms, end_ms=e_ms, max_frames=max_video_frames, max_dim=512
            )
            for idx, (ts_ms, jpg_bytes) in enumerate(frames):
                sampled_timestamps.append(ts_ms)
                lbl = f"F{idx + 1} {format_ms_label(ts_ms)} ({ts_ms}ms/{duration_ms}ms)"
                raw_labeled_frames.append((lbl, jpg_bytes))
                frame_labels.append(lbl)

        if self.llm is None:
            raise RuntimeError(
                f"CreativeEngine requires an LLMClient for visual inspection of {ad_id} (cache miss)."
            )

        detail_mode = "high" if (window_ms or focus_question) else "auto"
        image_parts: list[dict[str, Any]] = []
        # Groq multimodal models enforce <= 3 images per request; pack >3 into a labeled contact sheet
        max_imgs = 3 if self.llm.config.vision_provider == "groq" else 10
        if len(raw_labeled_frames) > max_imgs:
            sheet_bytes = _build_contact_sheet(raw_labeled_frames, cols=3, cell_size=320)
            image_parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": encode_image_data_url(sheet_bytes), "detail": "high"},
                }
            )
            frame_labels = [f"Composite grid containing: {', '.join(frame_labels)}"]
        else:
            for _, jpg_bytes in raw_labeled_frames:
                image_parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": encode_image_data_url(jpg_bytes), "detail": detail_mode},
                    }
                )

        scope_note = (
            f"Inspected playback window ONLY: {window_ms[0]}ms to {window_ms[1]}ms "
            f"({format_ms_label(window_ms[0])}–{format_ms_label(window_ms[1])}). "
            "Do NOT extrapolate outside these frames."
            if window_ms
            else "Inspecting full creative asset."
        )
        focus_note = f"\nTargeted question/requirement to verify: {focus_question}" if focus_question else ""

        prompt = (
            f"Analyze this {mtype} ad creative for brand '{ad.brand}' ({ad.ad_id}).\n"
            f"Ad copy: {ad.ad_copy!r}\n"
            f"CTA label: {ad.cta!r}\n"
            f"{scope_note}{focus_note}\n"
            f"Attached visual frames: {', '.join(frame_labels)}\n\n"
            "Rules:\n"
            "- Describe ONLY what is directly visible in the attached images/frames and copy.\n"
            "- Audio was NOT extracted or analyzed; set audio_analyzed=false and never invent spoken audio.\n"
            "- Return valid JSON matching these keys:\n"
            "  product_visibility (string), on_screen_text (list[string]), product_count (int or null),\n"
            "  offers_and_incentives (list[string]), branding (string), composition (string),\n"
            "  cta_visibility (string), visual_summary (string),\n"
            "  timeline_observations (list of {timestamp_ms, timestamp_label, observation}).\n"
            "- Limits: every string <= 30 words; on_screen_text <= 8 items; timeline_observations <= 6 items."
        )

        resp = self.llm.chat(
            messages=[
                {
                    "role": "system",
                    "content": "You are a concise multimodal ad creative analyst. Never invent visual or audio details. Keep strings brief.",
                },
                {"role": "user", "content": [{"type": "text", "text": prompt}, *image_parts]},
            ],
            response_format={"type": "json_object"},
            vision=True,
            # 420 truncated multi-frame JSON in live Gemini runs; output stays short because of the prompt limits
            max_tokens=1200,
            trace_tag=f"creative_{ad_id}",
        )

        raw = json.loads(resp.content or "{}")
        timeline_obs = []
        for item in raw.get("timeline_observations", []) or []:
            if isinstance(item, dict) and "observation" in item:
                ts_val = int(item.get("timestamp_ms", sampled_timestamps[0] if sampled_timestamps else 0))
                timeline_obs.append(
                    TimelineObservation(
                        timestamp_ms=ts_val,
                        timestamp_label=str(item.get("timestamp_label") or format_ms_label(ts_val)),
                        observation=str(item["observation"]),
                    )
                )

        obs = CreativeObservation(
            ad_id=ad.ad_id,
            media_type=mtype,
            media_paths=list(ad.media_paths),
            ad_copy=ad.ad_copy,
            cta=ad.cta,
            inspected_window_ms=list(window_ms) if window_ms else None,
            product_visibility=str(raw.get("product_visibility", "")),
            on_screen_text=[str(x) for x in (raw.get("on_screen_text") or [])],
            product_count=raw.get("product_count"),
            offers_and_incentives=[str(x) for x in (raw.get("offers_and_incentives") or [])],
            branding=str(raw.get("branding", ad.brand)),
            composition=str(raw.get("composition", "")),
            cta_visibility=str(raw.get("cta_visibility", ad.cta or "")),
            visual_summary=str(raw.get("visual_summary", "")),
            timeline_observations=timeline_obs,
            audio_analyzed=False,
            cache_hit=False,
            source_ids=[ad.ad_id] + list(ad.media_paths),
        )
        self.cache.put(cache_key, obs.model_dump(), asset_hash=asset_hash, window_key=win_key)
        return obs

    def inspect_video_segment(
        self,
        ad_id: str,
        segment_start_ms: int,
        segment_end_ms: int,
        delivery_id: str | None = None,
        as_of: str | None = None,
        focus_question: str | None = None,
    ) -> VideoSegmentInspectionResult:
        """Targeted inspection of an exact video playback window plus optional video_segment_metrics."""
        obs = self.inspect_creative(
            ad_id=ad_id,
            window_ms=(segment_start_ms, segment_end_ms),
            focus_question=focus_question,
            max_video_frames=6,
        )
        seg_metrics: list[dict[str, Any]] = []
        src_ids = list(obs.source_ids)

        if delivery_id:
            src_ids.append(delivery_id)
            for vs in sorted(
                self.data_engine.video_segments_by_delivery.get(delivery_id, []),
                key=lambda x: (x.segment_start_ms, x.segment_end_ms),
            ):
                if as_of and vs.reported_on > as_of:
                    continue
                # Include overlapping or contained segment metrics
                if vs.segment_end_ms > segment_start_ms and vs.segment_start_ms < segment_end_ms:
                    cta_rate = round_output(
                        compute_video_segment_cta_rate(vs.cta_clicks, vs.playbacks_at_start), 2
                    )
                    seg_metrics.append(
                        {
                            "segment_report_id": vs.segment_report_id,
                            "segment_start_ms": vs.segment_start_ms,
                            "segment_end_ms": vs.segment_end_ms,
                            "window_label": f"{format_ms_label(vs.segment_start_ms)}–{format_ms_label(vs.segment_end_ms)}",
                            "playbacks_at_start": vs.playbacks_at_start,
                            "playbacks_at_end": vs.playbacks_at_end,
                            "cta_clicks": vs.cta_clicks,
                            "cta_clicks_per_100_playbacks": cta_rate,
                            "reported_on": vs.reported_on,
                        }
                    )
                    src_ids.append(vs.segment_report_id)

        win_label = f"{format_ms_label(segment_start_ms)}–{format_ms_label(segment_end_ms)}"
        return VideoSegmentInspectionResult(
            ad_id=ad_id,
            delivery_id=delivery_id,
            segment_start_ms=segment_start_ms,
            segment_end_ms=segment_end_ms,
            window_label=win_label,
            visual_observation=obs,
            segment_metrics=seg_metrics,
            source_ids=list(dict.fromkeys(src_ids)),
        )

    def compare_creatives(
        self,
        ad_id_a: str,
        ad_id_b: str,
        delivery_id_a: str | None = None,
        delivery_id_b: str | None = None,
        as_of: str | None = None,
        focus_question: str | None = None,
    ) -> CreativeComparisonResult:
        """Compare two ads side-by-side, respecting exact played video windows when deliveries are provided."""

        def _window_for_delivery(did: str | None) -> tuple[int, int] | None:
            if not did:
                return None
            segs = [
                vs
                for vs in self.data_engine.video_segments_by_delivery.get(did, [])
                if (as_of is None or vs.reported_on <= as_of)
            ]
            if not segs:
                return None
            return (min(s.segment_start_ms for s in segs), max(s.segment_end_ms for s in segs))

        win_a = _window_for_delivery(delivery_id_a)
        win_b = _window_for_delivery(delivery_id_b)

        obs_a = self.inspect_creative(ad_id_a, window_ms=win_a, focus_question=focus_question)
        obs_b = self.inspect_creative(ad_id_b, window_ms=win_b, focus_question=focus_question)

        copy_diff = (obs_a.ad_copy or "") != (obs_b.ad_copy or "")
        cta_diff = (obs_a.cta or "") != (obs_b.cta or "")
        media_diff = obs_a.media_paths != obs_b.media_paths
        win_diff = win_a != win_b

        diffs: list[str] = []
        if copy_diff:
            diffs.append("ad_copy")
        if cta_diff:
            diffs.append("cta")
        if media_diff:
            diffs.append("media_asset")
        if win_diff:
            diffs.append("video_playback_window")

        summary_parts = []
        if copy_diff:
            summary_parts.append(f"Copy differs ({ad_id_a} vs {ad_id_b}).")
        if cta_diff:
            summary_parts.append(f"CTA differs ({obs_a.cta!r} vs {obs_b.cta!r}).")
        if media_diff or win_diff:
            summary_parts.append(
                f"{ad_id_a} visual: {obs_a.visual_summary} | {ad_id_b} visual: {obs_b.visual_summary}"
            )
        if not summary_parts:
            summary_parts.append("No structural or visual differences detected between the two creatives.")

        return CreativeComparisonResult(
            ad_a=obs_a,
            ad_b=obs_b,
            copy_differs=copy_diff,
            cta_differs=cta_diff,
            media_differs=media_diff,
            playback_window_differs=win_diff,
            structural_differences=diffs,
            visual_differences_summary=" ".join(summary_parts),
            source_ids=list(dict.fromkeys(obs_a.source_ids + obs_b.source_ids)),
        )

