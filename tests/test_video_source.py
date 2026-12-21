import pytest

def test_video_source_import():
    try:
        from video_source_py.videosource import VideoSource
    except ImportError:
        pytest.fail("VideoSource module could not be imported")
    

import av
import numpy as np

from video_source_py.config import VideoSourceConfig
from video_source_py.framegrabber import FrameGrabber, scaled_size
from video_source_py.videosource import VideoSource


def write_png(path, array):
    with av.open(str(path), 'w', format='image2') as container:
        stream = container.add_stream('png')
        stream.codec_context.height, stream.codec_context.width = array.shape
        stream.codec_context.pix_fmt = 'gray'
        for packet in stream.encode(av.VideoFrame.from_ndarray(array, format='gray')):
            container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def make_video_source(**kwargs):
    return VideoSource(VideoSourceConfig(id='test', uri='rtsp://camera/stream', jpeg_encode=False, log_level='WARNING', **kwargs))


def test_scaled_size():
    assert scaled_size(1920, 1080, 960) == (960, 540)
    assert scaled_size(64, 48, 32) == (32, 24)
    assert scaled_size(1000, 1, 10) == (10, 1)


def test_frame_scaling():
    grabber = FrameGrabber.__new__(FrameGrabber)
    grabber._scale_width = 32
    frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), 100, dtype=np.uint8), format='bgr24')
    array = grabber._to_ndarray(frame)
    assert array.shape == (24, 32, 3)
    assert np.all(array == 100)


def test_mask_is_applied(tmp_path):
    mask = np.zeros((48, 64), dtype=np.uint8)
    mask[:, 32:] = 255
    write_png(tmp_path / 'mask.png', mask)

    source = make_video_source(mask_path=tmp_path / 'mask.png')
    frame = np.full((48, 64, 3), 100, dtype=np.uint8)
    source._apply_mask(frame)

    assert np.all(frame[:, :32] == 0)
    assert np.all(frame[:, 32:] == 100)


def test_mask_is_scaled(tmp_path):
    mask = np.zeros((48, 64), dtype=np.uint8)
    mask[:, 32:] = 255
    write_png(tmp_path / 'mask.png', mask)

    source = make_video_source(mask_path=tmp_path / 'mask.png', scale_width=32)
    assert source._mask.shape == (24, 32, 1)
    assert np.all(source._mask[:, :16] == 0)
    assert np.all(source._mask[:, 16:] == 1)
