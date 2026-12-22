'''Generation and analysis of the e2e test video.

Every frame carries its index as a barcode (big black / white blocks in a top strip), which survives H.264, JPEG and
downscaling. That way each frame the video source outputs can be matched to the exact reference frame it came from.
'''
from pathlib import Path
from typing import Optional

import av
import numpy as np

WIDTH = 640
HEIGHT = 360
FPS = 25
FRAME_COUNT = 100

# Barcode: 7 index bits + 1 even parity bit, each bit a block of BAR_BLOCK_WIDTH x BAR_HEIGHT
INDEX_BITS = 7
BAR_BITS = INDEX_BITS + 1
BAR_BLOCK_WIDTH = WIDTH // BAR_BITS
BAR_HEIGHT = 60

# Solid color patches (bgr) used to verify channel order: (y0, y1, x0, x1) in full resolution coordinates
RED_PATCH = (80, 140, 20, 100)
GREEN_PATCH = (80, 140, 120, 200)
BLUE_PATCH = (80, 140, 220, 300)


def _parity(index: int) -> int:
    return bin(index).count('1') % 2


def make_frame(index: int) -> np.ndarray:
    '''Returns the synthetic bgr24 frame with the given index'''
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

    # Moving diagonal gradient as background (different content in every frame)
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH]
    frame[..., 0] = (x + 3 * index) % 256
    frame[..., 1] = (y + 2 * index) % 256
    frame[..., 2] = ((x + y) // 2) % 256

    # Barcode strip
    bits = [(index >> b) & 1 for b in range(INDEX_BITS)] + [_parity(index)]
    for i, bit in enumerate(bits):
        frame[:BAR_HEIGHT, i * BAR_BLOCK_WIDTH:(i + 1) * BAR_BLOCK_WIDTH] = 255 if bit else 0

    # Solid color patches
    for (y0, y1, x0, x1), color in ((RED_PATCH, (0, 0, 255)), (GREEN_PATCH, (0, 255, 0)), (BLUE_PATCH, (255, 0, 0))):
        frame[y0:y1, x0:x1] = color

    # Moving white square
    sx = 20 + (index * 5) % (WIDTH - 80)
    frame[200:260, sx:sx + 60] = 255
    return frame


def write_test_video(path: Path) -> None:
    '''Writes the test video as H.264 mp4 (no B-frames, 1s GOP), suitable for streaming via RTSP with -c copy'''
    with av.open(str(path), 'w') as container:
        stream = container.add_stream('libx264', rate=FPS, options={'crf': '16', 'bf': '0', 'g': str(FPS), 'preset': 'fast'})
        stream.codec_context.width = WIDTH
        stream.codec_context.height = HEIGHT
        stream.codec_context.pix_fmt = 'yuv420p'
        for index in range(FRAME_COUNT):
            frame = av.VideoFrame.from_ndarray(make_frame(index), format='bgr24').reformat(format='yuv420p')
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def decode_reference_frames(path: Path) -> list[np.ndarray]:
    '''Decodes the test video back into bgr24 frames, i.e. the reference includes the H.264 encoding loss'''
    with av.open(str(path)) as container:
        frames = [frame.to_ndarray(format='bgr24') for frame in container.decode(video=0)]
    assert len(frames) == FRAME_COUNT
    return frames


def write_png(path: Path, array: np.ndarray) -> None:
    '''Writes a grayscale (h, w) uint8 array as png'''
    with av.open(str(path), 'w', format='image2') as container:
        stream = container.add_stream('png')
        stream.codec_context.height, stream.codec_context.width = array.shape
        stream.codec_context.pix_fmt = 'gray'
        for packet in stream.encode(av.VideoFrame.from_ndarray(array, format='gray')):
            container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def read_barcode(frame: np.ndarray) -> Optional[int]:
    '''Returns the frame index encoded in the frame (any resolution with the test video's aspect ratio), or None if the barcode is not valid'''
    height, width = frame.shape[:2]
    gray = frame.mean(axis=2)
    bar_h = BAR_HEIGHT * height / HEIGHT
    block_w = width / BAR_BITS
    bits = []
    for i in range(BAR_BITS):
        # Sample the inner part of each block only (edges get blurred by compression / scaling)
        region = gray[int(bar_h * 0.25):int(bar_h * 0.75), int(block_w * (i + 0.25)):int(block_w * (i + 0.75))]
        mean = region.mean()
        if 60 < mean < 195:
            return None
        bits.append(1 if mean >= 195 else 0)
    index = sum(bit << b for b, bit in enumerate(bits[:INDEX_BITS]))
    if bits[INDEX_BITS] != _parity(index) or index >= FRAME_COUNT:
        return None
    return index


def scale(frame: np.ndarray, width: int) -> np.ndarray:
    '''Scales a bgr24 frame to the given width (keeping the aspect ratio), area interpolation'''
    height = max(1, round(frame.shape[0] * width / frame.shape[1]))
    return av.VideoFrame.from_ndarray(frame, format='bgr24').to_ndarray(width=width, height=height, interpolation='AREA')


def scale_box(box: tuple[int, int, int, int], factor: float) -> tuple[int, int, int, int]:
    return tuple(int(v * factor) for v in box)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    assert a.shape == b.shape, f'shape mismatch {a.shape} != {b.shape}'
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    if mse == 0:
        return float('inf')
    return 10 * np.log10(255 ** 2 / mse)
