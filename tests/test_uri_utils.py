import pytest

from video_source_py.uri_utils import mask_password, with_credentials


@pytest.mark.parametrize('uri,expected', [
    ('rtsp://user:secret@cam:554/stream', 'rtsp://user:***@cam:554/stream'),
    ('rtsp://user:p%40ss@cam/stream', 'rtsp://user:***@cam/stream'),
    ('rtsp://user@cam/stream', 'rtsp://user@cam/stream'),
    ('rtsp://cam/stream', 'rtsp://cam/stream'),
    ('/path/to/file.mp4', '/path/to/file.mp4'),
])
def test_mask_password(uri, expected):
    assert mask_password(uri) == expected


def test_with_credentials_inserts_and_escapes():
    assert with_credentials('rtsp://cam:554/stream', 'admin', 'p@ss:w/rd') == 'rtsp://admin:p%40ss%3Aw%2Frd@cam:554/stream'


def test_with_credentials_overrides_embedded_password():
    assert with_credentials('rtsp://admin:old@cam/stream', None, 'new') == 'rtsp://admin:new@cam/stream'


def test_with_credentials_noop_without_credentials():
    assert with_credentials('/path/to/file.mp4') == '/path/to/file.mp4'


def test_with_credentials_rejects_non_network_uri():
    with pytest.raises(ValueError):
        with_credentials('/path/to/file.mp4', 'admin', 'secret')


def test_with_credentials_ignores_empty_values():
    assert with_credentials('rtsp://admin:secret@cam/stream', '', '') == 'rtsp://admin:secret@cam/stream'
