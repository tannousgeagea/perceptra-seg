"""REST server for perceptra-seg (needs the ``server`` extra).

    uvicorn perceptra_seg.server.main:app          # config from SEGMENTOR_* / SEGMENTOR_CONFIG
    perceptra-seg serve --config config.yaml

Layout: ``main`` builds the app; ``routes`` + ``schemas`` are the /v1/segment endpoints,
``health`` is /v1/healthz; ``dependencies`` holds auth, model selection and image decoding;
``pool`` + ``gate`` are admission control and exclusive model access; ``safe_fetch`` is the
only place a caller-supplied URL is fetched.
"""
