# tam-labs: static Go binary, no runtime and no shell inside the image.
FROM scratch

LABEL org.opencontainers.image.title="tam-labs" \
      org.opencontainers.image.description="TAM model lab: MNIST classifiers and time-series window models" \
      org.opencontainers.image.licenses="MIT"

COPY tam-labs-arm64 /tam-labs

USER 65532:65532
EXPOSE 8003

ENTRYPOINT ["/tam-labs"]
CMD ["-addr", "0.0.0.0:8003"]
