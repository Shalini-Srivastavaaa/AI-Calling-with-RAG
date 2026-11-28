"""Shared Gemini helpers: one configured client, and text generation that survives retired or busy models."""
import logging
import os
import time

logger = logging.getLogger("gemini")

# Tried in order. Google retires model names (gemini-2.5-flash is closed to new keys) and busy models answer
# 503, so a lookup falls through to the next name. Override with GEMINI_TEXT_MODELS="name1,name2".
TEXT_MODELS = [m.strip() for m in (os.getenv("GEMINI_TEXT_MODELS")
               or "gemini-3-flash-preview,gemini-flash-latest,gemini-3.5-flash").split(",") if m.strip()]

_configured_key = None


def configure(api_key=None):
    """Point the SDK at the API key once. Calling genai.configure on every request builds a new connection,
    which measured about 2.5 s per call against about 0.45 s when it is reused."""
    global _configured_key
    key = api_key or os.environ["GOOGLE_API_KEY"]
    if key != _configured_key:
        import google.generativeai as genai
        genai.configure(api_key=key)
        _configured_key = key


def generate_text(prompt, system=None, json_mode=False, models=None, api_key=None, return_model=False):
    """Generate text with the first model that works. Retries the whole list a few times with growing pauses."""
    import google.generativeai as genai
    from google.api_core import exceptions as gexc

    configure(api_key)
    models = models or TEXT_MODELS
    config = {"temperature": 0}
    if json_mode:
        config["response_mime_type"] = "application/json"
    fallbackable = (gexc.NotFound, gexc.ServiceUnavailable, gexc.ResourceExhausted,
                    gexc.DeadlineExceeded, gexc.InternalServerError)
    last = None
    for attempt in range(3):
        for name in models:
            try:
                model = genai.GenerativeModel(name, system_instruction=system, generation_config=config)
                text = model.generate_content(prompt, request_options={"timeout": 45}).text
                return (text, name) if return_model else text
            except fallbackable as exc:
                last = exc
                logger.warning("Gemini model %s unavailable (%s); trying the next one", name, type(exc).__name__)
        if attempt < 2:
            time.sleep(5 * 2 ** attempt)
    raise last
