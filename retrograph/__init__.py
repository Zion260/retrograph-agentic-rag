"""RetroGraph – LangGraph powered agentic RAG customer-service system."""

import warnings

# LangGraph 0.3 emits a PendingDeprecationWarning about a future serializer
# default.  It does not affect this implementation; keep CLI output clean.
warnings.filterwarnings(
    "ignore",
    message="The default value of `allowed_objects`.*",
)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=PendingDeprecationWarning)

__version__ = "1.0.0"
