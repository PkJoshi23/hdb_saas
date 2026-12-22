"""JSON log formatting for this app.

Every log line becomes one JSON object, so logs are machine-parseable
(grep/jq-able, or ingestible by a log platform later) instead of free-form
prose - stdlib logging's own Formatter just does string interpolation, so
this is a small subclass rather than a new dependency for something this
simple.
"""

import json
import logging
import sys


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        # extra={"extra_fields": {...}} passed to logger.info/.warning/etc.
        # lands here as an attribute on the record - this is how callers add
        # structured fields (request_id, latency_ms, ...) without hand-
        # building a dict at every call site.
        payload.update(getattr(record, "extra_fields", {}))
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
