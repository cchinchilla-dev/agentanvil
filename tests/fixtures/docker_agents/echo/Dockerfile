# The image of the DockerRunner tests against a real daemon. Its own entrypoint
# must never run: DockerRunner replaces it with its command.
FROM python:3.12-slim
ENTRYPOINT ["python", "-c", "print('the image entrypoint ran')"]
