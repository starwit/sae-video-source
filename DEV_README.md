# Build & Development of video source package

## Docker

You can use [docker_build.sh](docker_build.sh) to build an image for local testing.

Once build you can run Docker image locally like so:
```bash
docker run -it --rm -v ./settings.yaml:/code/ starwitorg/sae-video-source-py:1.1.0
```
Please note, that you should provide a settings.yaml that configures application to your needs. See [template](settings.template.yaml) for how to do that.
