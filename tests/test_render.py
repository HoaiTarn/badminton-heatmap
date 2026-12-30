"""Tests for surveillance renderer minimap consistency and exact output duration."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from src.calibration import CourtCalibrator
from src.heatmap import CourtHeatAccumulator
from src.renderer import SurveillanceVideoRenderer
from src.types import ColorScale, Landmark, TrackPoint
from src.video import probe_video


def _make_dummy_video(path: Path, seconds: int = 6, fps: int = 10) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tb = Fraction(1, fps)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = 640
        stream.height = 360
        stream.pix_fmt = "yuv420p"
        stream.time_base = tb
        img = np.full((360, 640, 3), 60, dtype=np.uint8)
        for i in range(seconds * fps):
            fr = av.VideoFrame.from_ndarray(img, format="bgr24").reformat(format="yuv420p")
            fr.pts = i
            fr.time_base = tb
            for pkt in stream.encode(fr):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def test_render_duration_and_color_scale(tmp_path: Path) -> None:
    vid = tmp_path / "dummy.mp4"
    _make_dummy_video(vid, seconds=6, fps=10)

    pts = [
        Landmark("a", 0.0, 0.0, 160.0, 80.0),
        Landmark("b", 5.18, 0.0, 480.0, 80.0),
        Landmark("c", 5.18, 6.70, 560.0, 320.0),
        Landmark("d", 0.0, 6.70, 80.0, 320.0),
    ]
    h = CourtCalibrator(640, 360).fit(pts)

    tracks = [
        TrackPoint(
            k=k,
            t_s=k * 0.5,
            dt_s=0.5,
            pts_s=k * 0.5,
            frame_idx=k,
            shot_id="main",
            player_xyxy=(280.0, 150.0, 340.0, 260.0),
            feet_xyxy=((295.0, 245.0, 310.0, 260.0),),
            contacts_uv=((302.0, 260.0),),
            source="one_foot",
            x_raw_m=2.59,
            y_raw_m=3.35,
            x_m=2.59,
            y_m=3.35,
            status="valid",
            reason="ok",
            valid=True,
        )
        for k in range(12)
    ]

    acc = CourtHeatAccumulator()
    for tp in tracks:
        acc.add(tp, tp.dt_s)
    scale = ColorScale(cmap="YlOrRd", vmin=0.0, vmax=float(acc.density().max()))

    out_mp4 = tmp_path / "demo.mp4"
    rnd = SurveillanceVideoRenderer(
        homography=h,
        start_s=0.0,
        duration_s=6.0,
        size_px=(640, 360),
        fps=10,
        speed=3.0,
        minimap_width_px=120,
    )
    rnd.render(vid, tracks, scale, out_mp4)
    meta = probe_video(out_mp4)
    assert meta.width == 640 and meta.height == 360
    assert abs(meta.duration_s - 2.0) <= 0.2


def test_draw_minimap_trail_lengths() -> None:
    import numpy as np
    from src.heatmap import CourtHeatAccumulator
    from src.renderer import SurveillanceVideoRenderer
    from src.types import ColorScale, Homography, TrackPoint

    hom = Homography(
        h_m2px=np.eye(3, dtype=np.float64),
        h_px2m=np.eye(3, dtype=np.float64),
        inlier_mask=(True,),
        image_width_px=640,
        image_height_px=360,
    )
    r = SurveillanceVideoRenderer(homography=hom, size_px=(640, 360), duration_s=10.0, minimap_width_px=200)
    acc = CourtHeatAccumulator(cells_per_m=20, sigma_m=0.25)
    scale = ColorScale(cmap="YlOrRd", vmin=0.0, vmax=1.0)
    cur = TrackPoint(0, 0.0, 0.5, 0.0, 0, "main", None, (), (), "two_feet", 2.5, 3.5, 2.5, 3.5, "valid", "ok", True)
    for n in (0, 1, 2, 3, 10):
        trail = [(1.5 + 0.1 * i, 3.0 + 0.1 * i) for i in range(n)]
        img = r._draw_minimap(acc, scale, cur, trail)
        assert img.shape[1] == 200 and img.shape[0] > 0


def test_p04_exact_pts_frame_sync_25_30_and_uneven(tmp_path: Path) -> None:
    import av
    import numpy as np
    from fractions import Fraction
    from src.heatmap import CourtHeatAccumulator
    from src.renderer import SurveillanceVideoRenderer
    from src.types import ColorScale, Homography, TrackPoint
    from src.video import PyAVFrameSource

    h = Homography(
        h_m2px=np.diag([100.0, 100.0, 1.0]),
        h_px2m=np.diag([0.01, 0.01, 1.0]),
        inlier_mask=(True,),
        image_width_px=640,
        image_height_px=360,
    )

    # Encode unique marker stripe at bottom-left encoding exact frame ordinal idx
    for label, fps_val, pts_ticks, tb in [
        ("25fps", 25, list(range(50)), Fraction(1, 25)),
        ("30fps", 30, list(range(60)), Fraction(1, 30)),
        ("uneven", 25, [0, 3, 5, 11, 14, 19, 25, 29, 34, 40, 44, 50], Fraction(1, 25)),
    ]:
        vid = tmp_path / f"src_{label}.mp4"
        with av.open(str(vid), mode="w") as container:
            st = container.add_stream("libx264", rate=fps_val)
            st.width = 640
            st.height = 360
            st.pix_fmt = "yuv420p"
            st.time_base = tb
            st.options = {"crf": "0", "preset": "ultrafast"}
            for i, tk in enumerate(pts_ticks):
                bgr = np.zeros((360, 640, 3), dtype=np.uint8)
                # Paint distinctive bright white bar whose x-center encodes frame ordinal i
                cx = 40 + (i % 20) * 25
                bgr[180:220, cx - 8 : cx + 8] = (255, 255, 255)
                av_fr = av.VideoFrame.from_ndarray(bgr, format="bgr24").reformat(format="yuv420p")
                av_fr.pts = tk
                for pkt in st.encode(av_fr):
                    container.mux(pkt)
            for pkt in st.encode():
                container.mux(pkt)

        # Sample via PyAVFrameSource (Pass 1) at 15 Hz so 25fps/30fps hit non-aligned fractional ticks!
        dur = 1.6
        src = PyAVFrameSource(max_frame_age_s=0.35)
        tracks: list[TrackPoint] = []
        hz = 15
        for k, fr in enumerate(src.samples(vid, start_s=0.0, duration_s=dur, hz=hz)):
            t_k = k / float(hz)
            dt_s = min(1.0 / hz, max(0.0, dur - t_k))
            if fr is None:
                tracks.append(TrackPoint(k, t_k, dt_s, None, None, "main", None, (), (), "none", None, None, None, None, "no_frame", "gap", False))
            else:
                # Locate actual source stripe x-center directly from fr.image_bgr!
                row = fr.image_bgr[200, :, 0]
                xs = np.where(row > 200)[0]
                cx = float(np.mean(xs)) if len(xs) else 320.0
                tracks.append(
                    TrackPoint(
                        k, t_k, dt_s, fr.pts_s, fr.idx, "main",
                        (cx - 12.0, 170.0, cx + 12.0, 230.0),
                        (), ((cx, 200.0),), "one_foot", 2.5, 3.5, 2.5, 3.5, "valid", "ok", True,
                    )
                )

        acc = CourtHeatAccumulator()
        for tp in tracks:
            acc.add(tp, tp.dt_s)
        scale = ColorScale(cmap="YlOrRd", vmin=0.0, vmax=max(float(acc.density().max()), 1e-6))

        out_mp4 = tmp_path / f"out_{label}.mp4"
        rnd = SurveillanceVideoRenderer(
            homography=h, start_s=0.0, duration_s=dur, size_px=(640, 360), fps=fps_val, speed=1.0, minimap_width_px=120
        )
        rnd.render(vid, tracks, scale, out_mp4)
        assert rnd.last_pts_mismatches == 0

        # Verify in rendered output frames that drawn green marker sits inside the white stripe (same exact frame!)
        with av.open(str(out_mp4)) as out_c:
            for j, ofr in enumerate(out_c.decode(video=0)):
                tau = min(dur, (j + 1) * 1.0 / float(fps_val))
                valid_pts = [tp for tp in tracks if tp.t_s < tau]
                cur = valid_pts[-1]
                if cur.valid and cur.contacts_uv:
                    obgr = ofr.to_ndarray(format="bgr24")
                    cx_expected = int(round(cur.contacts_uv[0][0]))
                    # Background stripe right below/above marker center should still be bright white (>180), not black (wrong frame)!
                    patch = obgr[212:218, max(0, cx_expected - 3) : min(640, cx_expected + 4)]
                    assert float(patch.mean()) > 160.0, f"Frame mismatch on {label} out frame {j}: expected stripe at x={cx_expected}"
