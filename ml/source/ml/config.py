"""Configuration for the browser-intent / FaaS prewarming research project."""

FUNCTIONS = [
    "fn-home", "fn-catalog", "fn-search", "fn-book",
    "fn-reviews", "fn-cart", "fn-checkout", "fn-invoice",
]
CLASSES = ["none"] + FUNCTIONS

# Configured simulator cold-start durations (milliseconds), not measurements
# from a deployed FaaS platform.
COLD_START_MS = {
    "fn-home": 1800.0, "fn-catalog": 2000.0, "fn-search": 2400.0,
    "fn-book": 1900.0, "fn-reviews": 1900.0, "fn-cart": 1800.0,
    "fn-checkout": 2100.0, "fn-invoice": 2500.0,
}

# Uniform 256 MB tier for homogeneous serverless web handlers.
FUNCTION_MEMORY_MB = {fn: 256.0 for fn in FUNCTIONS}
DEFAULT_KEEP_ALIVE_MS = 90000.0
DEFAULT_MAX_WARM = 2

PLATFORM_PROFILES = {
    "study_default": {
        "label": "Study Default (90s KA)",
        "keep_alive_ms": 90000.0,
        "cold_scale": 1.0,
    },
    "knative_like": {
        "label": "Knative-like (60s KA, 1.15x Cold)",
        "keep_alive_ms": 60000.0,
        "cold_scale": 1.15,
    },
    "openwhisk_like": {
        "label": "OpenWhisk-like (300s KA, 0.9x Cold)",
        "keep_alive_ms": 300000.0,
        "cold_scale": 0.90,
    },
}

KNOWN_ROUTE_TPLS = [
    "/", "/books", "/search", "/book/:id", "/book/:id/reviews",
    "/cart", "/checkout", "/order/:id", "/start", "other",
]
