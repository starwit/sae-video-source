'''End-to-end tests: a generated test video is streamed via RTSP (mediamtx) into the video source container,
whose output is read from valkey and compared against the reference frames.

Run with: make e2e-test (or poetry run pytest -m e2e tests/e2e -s)
'''
import numpy as np
import pytest

from .conftest import SECURE_PASSWORD, SECURE_USER
from .video_utils import (BLUE_PATCH, FPS, FRAME_COUNT, GREEN_PATCH, HEIGHT, RED_PATCH, WIDTH, psnr, read_barcode,
                          scale, scale_box, write_png)

pytestmark = pytest.mark.e2e

# Right after connecting, frames arrive in a burst (the decoder catches up with the live stream) and some get dropped.
# Startup timing is racy, so the steady state checks only look at frames output after SETTLE_S (see test_startup for the startup phase).
SETTLE_S = 4
FRAMES_PER_RUN = 60

# Mask: bottom left quadrant black (the barcode strip at the top stays visible)
MASK_BOX = (HEIGHT // 2, HEIGHT, 0, WIDTH // 2)

SCENARIOS = {
    'raw': dict(env={'JPEG_ENCODE': 'false'}, width=WIDTH, min_psnr=45),
    'jpeg': dict(env={'JPEG_ENCODE': 'true', 'JPEG_QUALITY': 80}, width=WIDTH, min_psnr=33),
    'scaled': dict(env={'JPEG_ENCODE': 'false', 'SCALE_WIDTH': 320}, width=320, min_psnr=45),
    'masked': dict(env={'JPEG_ENCODE': 'false', 'MASK_PATH': '/tmp/mask.png'}, width=WIDTH, min_psnr=45, mask=True),
}


def _mask_png(tmp_path_factory):
    mask = np.full((HEIGHT, WIDTH), 255, dtype=np.uint8)
    y0, y1, x0, x1 = MASK_BOX
    mask[y0:y1, x0:x1] = 0
    path = tmp_path_factory.mktemp('mask') / 'mask.png'
    write_png(path, mask)
    return path


@pytest.fixture(scope='session')
def outputs(run_video_source, tmp_path_factory):
    '''Runs (and caches) the video source per scenario and returns the collected output'''
    cache = {}

    def get(scenario: str):
        if scenario not in cache:
            spec = SCENARIOS[scenario]
            files = {'/tmp/mask.png': _mask_png(tmp_path_factory)} if spec.get('mask') else None
            with run_video_source(spec['env'], files) as source:
                result = source.collect(FRAMES_PER_RUN, settle_s=SETTLE_S)
            assert len(result.frames) == FRAMES_PER_RUN, f'Only got {len(result.frames)} frames. Container logs:\n{result.logs}'
            cache[scenario] = result
        return cache[scenario]

    return get


def _expected(reference: np.ndarray, spec: dict) -> np.ndarray:
    expected = reference.copy()
    if spec.get('mask'):
        y0, y1, x0, x1 = MASK_BOX
        expected[y0:y1, x0:x1] = 0
    if spec['width'] != WIDTH:
        expected = scale(expected, spec['width'])
    return expected


def _measured_fps(frames) -> float:
    return (len(frames) - 1) / ((frames[-1].timestamp_utc_ms - frames[0].timestamp_utc_ms) / 1000)


@pytest.mark.parametrize('scenario', SCENARIOS)
def test_output(outputs, reference_frames, scenario):
    spec = SCENARIOS[scenario]
    result = outputs(scenario)
    frames = result.frames
    width = spec['width']
    height = round(HEIGHT * width / WIDTH)

    # Metadata and shape
    assert {f.source_id for f in frames} == {frames[0].source_id}
    for f in frames:
        assert f.image.shape == (height, width, 3)

    # Every frame carries a valid index, frames arrive in order without duplicates and (almost) without gaps
    indices = [read_barcode(f.image) for f in frames]
    assert None not in indices, f'unreadable barcodes: {indices}; {result.describe()}'
    steps = [(b - a) % FRAME_COUNT for a, b in zip(indices, indices[1:])]
    assert 0 not in steps, f'duplicate frames: {indices}; {result.describe()}'
    assert sum(s == 1 for s in steps) >= 0.95 * len(steps), f'too many skipped frames: {indices}; {result.describe()}'

    # Content matches the reference
    psnrs = [psnr(f.image, _expected(reference_frames[i], spec)) for f, i in zip(frames, indices)]
    print(f'\n[{scenario}] PSNR vs reference: min {min(psnrs):.2f} dB, mean {np.mean(psnrs):.2f} dB')
    assert min(psnrs) >= spec['min_psnr'], result.describe()

    # Channel order (bgr)
    factor = width / WIDTH
    for f in frames:
        for box, channel in ((RED_PATCH, 2), (GREEN_PATCH, 1), (BLUE_PATCH, 0)):
            y0, y1, x0, x1 = scale_box(box, factor)
            patch = f.image[y0 + 3:y1 - 3, x0 + 3:x1 - 3].reshape(-1, 3).mean(axis=0)
            assert patch[channel] > 200 and np.delete(patch, channel).max() < 60, f'wrong colors {patch} in patch {box}'

    # Masked region is exactly black
    if spec.get('mask'):
        y0, y1, x0, x1 = MASK_BOX
        for f in frames:
            assert np.all(f.image[y0:y1, x0:x1] == 0)

    # Frame rate matches the source
    fps = _measured_fps(frames)
    print(f'[{scenario}] measured {fps:.2f} fps')
    assert fps == pytest.approx(FPS, rel=0.2)


def test_startup(outputs):
    '''Frames output while connecting / catching up with the stream: frames may be dropped, but must be valid and in order.
    Regression test: up to 2.3.3 (OpenCV based), the read timeout sometimes fired during startup and aborted reading a keyframe,
    so ~1s of corrupted frames was output (until the next keyframe).'''
    result = outputs('raw')
    frames = result.startup_frames + result.frames[:10]
    indices = [read_barcode(f.image) for f in frames]
    print(f'\n[startup] {len(result.startup_frames)} frames within {SETTLE_S}s after the first frame: {indices}')
    assert None not in indices, f'unreadable (corrupted) frames during startup: {indices}; {result.describe()}'
    steps = [(b - a) % FRAME_COUNT for a, b in zip(indices, indices[1:])]
    # Small forward steps are dropped frames (fine), anything else is a duplicate or a jump backwards
    assert all(1 <= step <= 15 for step in steps), f'frames out of order during startup: {indices}; {result.describe()}'


def test_credentials(run_video_source):
    '''Special characters in the credentials are escaped, the password is never logged'''
    env = {'JPEG_ENCODE': 'false', 'URI': 'rtsp://mediamtx:8554/secure', 'USERNAME': SECURE_USER, 'PASSWORD': SECURE_PASSWORD}
    with run_video_source(env) as source:
        result = source.collect(10)
    assert len(result.frames) == 10, result.logs
    assert all(read_barcode(f.image) is not None for f in result.frames)
    assert SECURE_PASSWORD not in result.logs


def test_wrong_credentials_are_not_retried(run_video_source):
    env = {'URI': 'rtsp://mediamtx:8554/secure', 'USERNAME': SECURE_USER, 'PASSWORD': 'wrong@p#ss', 'RECONNECT_BACKOFF_TIME': 0.5}
    with run_video_source(env) as source:
        result = source.collect(1, timeout=10)
    assert result.frames == []
    assert 'Non-retryable error' in result.logs, result.logs
    assert result.logs.count('Non-retryable error') == 1
    assert 'wrong@p#ss' not in result.logs
