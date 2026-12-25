"""What the pack is. `pack/package.py` writes the manifest from this and the
backend describes itself with it, so the two cannot drift apart.

Imports the standard library only: a release packages the adapter with a
Python that has nothing installed.
"""

from kapsl_managed_adapter import Capabilities

from . import __version__

BACKEND = "transformers"
ALIASES = ("pytorch",)
PACK_VERSION = __version__
# The devices of each profile. A `-container` profile is the same adapter
# without a Python environment of its own: it runs in the container image
# its release builds from the profile it names, which brings one.
PROFILES = {"cpu": "cpu", "cu130": "cuda", "cpu-container": "cpu", "cu130-container": "cuda"}
FORMATS = ("safetensors",)
MODEL_TYPES = ("embedding", "seq-classifier")
TASKS = ("embed", "classify", "rerank")
# Requests are grouped here and not by the engine (`batching`): the protocol
# has no error for one request of a batch, so a text that is too long would
# fail the requests around it.
CAPABILITIES = Capabilities(cancellation=True, concurrent_inference=True, elastic_memory=True)
