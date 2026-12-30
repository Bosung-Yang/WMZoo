"""Single-frame video codec simulations, using only in-memory packets."""

import numpy as np


def transcode(x, codec, value):
    import av

    h, w = x.shape[:2]
    if min(h, w) < 32:
        raise ValueError("Video codecs require at least 32x32 pixels")
    frame = np.pad(x, ((0, h % 2), (0, w % 2), (0, 0)), mode="edge")
    try:
        encoder = av.CodecContext.create(codec, "w")
    except av.codec.codec.UnknownCodecError as exc:
        raise RuntimeError(f"PyAV needs FFmpeg with {codec} enabled") from exc
    encoder.height, encoder.width = frame.shape[:2]
    encoder.thread_count = 1
    if codec == "mjpeg":
        encoder.pix_fmt = "yuvj420p"
        encoder.qmin = encoder.qmax = value
    else:
        encoder.pix_fmt = "rgb24" if codec == "libx264rgb" else "yuv420p"
        encoder.options = {"crf": str(value), "preset": "medium"}
        if codec == "libx265":
            encoder.options["x265-params"] = "pools=none:frame-threads=1:log-level=error"
    packets = encoder.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")) + encoder.encode(None)
    fmt = {"libx264": "h264", "libx264rgb": "h264", "libx265": "hevc", "mjpeg": "mjpeg"}[codec]
    decoder = av.CodecContext.create(fmt, "r")
    decoder.thread_count = 1
    frames = [f for packet in packets for f in decoder.decode(packet)] + decoder.decode(None)
    if len(frames) != 1:
        raise RuntimeError(f"{codec} returned {len(frames)} frames")
    return frames[0].to_ndarray(format="rgb24")[:h, :w].copy()
