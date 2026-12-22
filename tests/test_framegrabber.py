import time

import av
import av.error
import numpy as np
import pytest

from video_source_py import framegrabber
from video_source_py.framegrabber import FrameGrabber


def wait_for(condition, timeout=2.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return False


class FakeOpen:
    def __init__(self, behaviour):
        self.calls = 0
        self._behaviour = behaviour

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self._behaviour()


def raiser(exc_factory):
    def _raise():
        raise exc_factory()
    return _raise


@pytest.mark.parametrize('error_cls', [av.error.HTTPUnauthorizedError, av.error.HTTPForbiddenError])
def test_auth_error_is_not_retried(monkeypatch, error_cls):
    fake_open = FakeOpen(raiser(lambda: error_cls(0, 'auth failed')))
    monkeypatch.setattr(framegrabber.av, 'open', fake_open)

    grabber = FrameGrabber('rtsp://camera/stream', reconnect_backoff_time=0.01)
    try:
        assert wait_for(lambda: not grabber.is_alive())
        assert grabber.failed
        assert fake_open.calls == 1
        assert framegrabber.FATAL_ERROR._value.get() == 1
        assert grabber.get_frame() is None
    finally:
        grabber.stop()


@pytest.mark.parametrize('exc_factory', [
    lambda: ConnectionRefusedError('refused'),
    lambda: av.error.ExitError(0, 'timeout'),
    lambda: av.error.HTTPNotFoundError(0, 'not found'),
    lambda: av.error.HTTPServerError(0, 'server error'),
])
def test_other_errors_are_retried(monkeypatch, exc_factory):
    fake_open = FakeOpen(raiser(exc_factory))
    monkeypatch.setattr(framegrabber.av, 'open', fake_open)

    grabber = FrameGrabber('rtsp://camera/stream', reconnect_backoff_time=0.01)
    try:
        assert wait_for(lambda: fake_open.calls >= 3)
        assert grabber.is_alive()
        assert not grabber.failed
    finally:
        grabber.stop()
    assert not grabber.is_alive()


def make_test_video(path, n_frames=10):
    with av.open(str(path), 'w') as container:
        stream = container.add_stream('mpeg4', rate=25)
        stream.codec_context.width, stream.codec_context.height, stream.codec_context.pix_fmt = 64, 48, 'yuv420p'
        for _ in range(n_frames):
            frame = av.VideoFrame.from_ndarray(np.zeros((48, 64, 3), dtype=np.uint8), format='bgr24')
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def test_frames_are_decoded(tmp_path):
    video = tmp_path / 'test.mp4'
    make_test_video(video)

    grabber = FrameGrabber(str(video), reconnect_backoff_time=0.01)
    try:
        frames = []
        assert wait_for(lambda: frames.append(grabber.get_frame()) or any(f is not None for f in frames))
        frame = next(f for f in frames if f is not None)
        assert isinstance(frame, np.ndarray)
        assert frame.shape == (48, 64, 3)
        assert grabber.source_fps == pytest.approx(25)
        assert not grabber.failed
    finally:
        grabber.stop()


@pytest.mark.parametrize('uri,username,password', [
    ('rtsp://camera/stream', 'admin', 'Sup3r-Secret!'),
    ('rtsp://admin:Sup3r-Secret!@camera/stream', None, None),
])
def test_password_is_not_logged(monkeypatch, caplog, uri, username, password):
    from pydantic import SecretStr

    def failing_open(url, *args, **kwargs):
        # FFmpeg error messages contain the full url, including the password
        raise av.error.HTTPUnauthorizedError(0, 'Server returned 401 Unauthorized', url)
    monkeypatch.setattr(framegrabber.av, 'open', failing_open)

    caplog.set_level('DEBUG')
    grabber = FrameGrabber(uri, reconnect_backoff_time=0.01, username=username,
                           password=SecretStr(password) if password else None)
    try:
        assert wait_for(lambda: not grabber.is_alive())
    finally:
        grabber.stop()

    assert 'rtsp://admin:***@camera/stream' in caplog.text
    assert 'Sup3r-Secret' not in caplog.text


def test_config_masks_password():
    from video_source_py.config import VideoSourceConfig
    config = VideoSourceConfig(id='x', uri='rtsp://admin:embedded@camera/stream', password='fromfield', log_level='INFO')
    dumped = config.model_dump_json()
    assert 'embedded' not in dumped
    assert 'fromfield' not in dumped
    assert config.uri == 'rtsp://admin:embedded@camera/stream'
