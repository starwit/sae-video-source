# Build & Development of video source package

## Docker

You can use [docker_build.sh](docker_build.sh) to build an image for local testing.

Once build you can run Docker image locally like so:
```bash
docker run -it --rm -v ./settings.yaml:/code/ starwitorg/sae-video-source-py:1.1.0
```
Please note, that you should provide a settings.yaml that configures application to your needs. See [template](settings.template.yaml) for how to do that.

## Tests

`make test` runs the unit tests (no Docker needed).

`make e2e-test` runs the end-to-end tests in [tests/e2e](tests/e2e) (needs Docker). They use testcontainers to start
mediamtx (streams a generated test video via RTSP), valkey and the video source image, then read the output frames from
valkey and check them against the reference frames (shape, frame order, content, colors, masking, frame rate).
Every frame carries its index as a barcode, so output frames can be matched exactly to the source frames.

The image is built from this repository; set `E2E_IMAGE` to test an existing image instead. Run with `-s` (as `make e2e-test` does) to see PSNR
and frame rate numbers per scenario.

Startup (connecting, catching up with the live stream) is inherently racy, so the steady state checks only use frames
output more than 4 s after the first one. `test_startup` checks the startup frames separately (valid and in order, drops allowed);
up to 2.3.3, the OpenCV read timeout sometimes fired during startup and corrupted ~1 s of frames.

All RTSP traffic is TCP only: ffmpeg publishes via UDP by default, which drops packets under load and corrupts the test
stream until the next keyframe (i.e. flaky tests, not caused by the video source).
