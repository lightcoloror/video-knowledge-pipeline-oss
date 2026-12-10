from __future__ import annotations

import math
import time
from pathlib import Path
from statistics import median
from typing import Any


def detect_bitrate_spikes_from_buckets(
    bucket_bytes: list[int],
    *,
    bucket_seconds: float = 1.0,
    spike_zscore: float = 2.0,
    max_spikes: int = 12,
) -> list[dict[str, Any]]:
    """Detect high-information visual/motion bursts from per-second packet-size residuals."""
    n = len(bucket_bytes)
    if n < 4:
        return []
    vals = [float(v) for v in bucket_bytes]
    med = float(median(vals))
    deviations = [abs(v - med) for v in vals]
    mad = max(1.0, float(median(deviations)) * 1.4826)

    spikes: list[dict[str, Any]] = []
    for idx, val in enumerate(vals):
        z = (val - med) / mad
        if z >= float(spike_zscore) and val > med * 1.35:
            t0 = round(idx * bucket_seconds, 2)
            t1 = round((idx + 1) * bucket_seconds, 2)
            spikes.append(
                {
                    "bucket_index": idx,
                    "start_sec": t0,
                    "end_sec": t1,
                    "peak_sec": round(t0 + bucket_seconds * 0.5, 2),
                    "packet_bytes": int(val),
                    "robust_zscore": round(z, 2),
                }
            )
    spikes.sort(key=lambda s: (-float(s["robust_zscore"]), float(s["start_sec"])))
    selected = sorted(spikes[: max(1, int(max_spikes))], key=lambda s: float(s["start_sec"]))
    return selected


def scan_compressed_domain_spikes(
    video_path: str | Path,
    *,
    bucket_seconds: float = 1.0,
    spike_zscore: float = 2.0,
    max_spikes: int = 12,
    include_mv_energy: bool = False,
) -> dict[str, Any]:
    """Zero-decode (or reference-frame-only MV) PyAV pre-scan for fast transient & motion indexing."""
    path = Path(video_path).expanduser().resolve()
    if not path.is_file():
        return {"available": False, "status": "video_not_found", "spikes": [], "keyframe_times": []}
    try:
        import av  # type: ignore[import-not-found]
    except Exception as exc:
        return {"available": False, "status": "pyav_unavailable", "error": str(exc), "spikes": [], "keyframe_times": []}

    t0 = time.perf_counter()
    bucket_sec = max(0.25, float(bucket_seconds))
    bucket_totals: dict[int, int] = {}
    keyframe_times: list[float] = []
    packet_count = 0
    dur = 0.0

    with av.open(str(path)) as container:
        if not container.streams.video:
            return {"available": False, "status": "no_video_stream", "spikes": [], "keyframe_times": []}
        vs = container.streams.video[0]
        tb = float(vs.time_base) if vs.time_base else (1.0 / 30.0)
        if container.duration:
            dur = round(float(container.duration / av.time_base), 3)
        for pkt in container.demux(vs):
            if pkt.dts is None:
                continue
            packet_count += 1
            pts_val = pkt.pts if pkt.pts is not None else pkt.dts
            sec = max(0.0, float(pts_val) * tb)
            b_idx = int(math.floor(sec / bucket_sec))
            if pkt.is_keyframe:
                keyframe_times.append(round(sec, 3))
            else:
                bucket_totals[b_idx] = bucket_totals.get(b_idx, 0) + int(pkt.size)

        mv_spikes: list[dict[str, Any]] = []
        if include_mv_energy:
            container.seek(0)
            vs.codec_context.options = {"flags2": "+export_mvs"}
            vs.codec_context.skip_frame = "NONREF"
            mv_buckets: dict[int, float] = {}
            for frame in container.decode(vs):
                sd_list = [s for s in frame.side_data if getattr(s.type, "name", "") == "MOTION_VECTORS"]
                if not sd_list:
                    continue
                f_sec = max(0.0, float(frame.pts or 0) * tb)
                b_idx = int(math.floor(f_sec / bucket_sec))
                arr = sd_list[0].to_ndarray()
                energy = float(abs(arr["dst_x"] - arr["src_x"]).mean() + abs(arr["dst_y"] - arr["src_y"]).mean()) if len(arr) else 0.0
                mv_buckets[b_idx] = max(mv_buckets.get(b_idx, 0.0), energy)
            if mv_buckets:
                max_mb = max(mv_buckets.keys()) + 1
                mv_series = [int(round(mv_buckets.get(i, 0.0) * 100.0)) for i in range(max_mb)]
                mv_spikes = detect_bitrate_spikes_from_buckets(
                    mv_series,
                    bucket_seconds=bucket_sec,
                    spike_zscore=max(1.5, float(spike_zscore) - 0.3),
                    max_spikes=max_spikes,
                )

    max_b = max(bucket_totals.keys(), default=-1) + 1
    series = [bucket_totals.get(i, 0) for i in range(max_b)]
    spikes = detect_bitrate_spikes_from_buckets(
        series,
        bucket_seconds=bucket_sec,
        spike_zscore=spike_zscore,
        max_spikes=max_spikes,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "available": True,
        "status": "completed",
        "duration_sec": dur,
        "packet_count": packet_count,
        "keyframe_count": len(keyframe_times),
        "keyframe_times": keyframe_times[:120],
        "elapsed_ms": elapsed_ms,
        "spikes": spikes,
        "mv_spikes": mv_spikes,
    }
