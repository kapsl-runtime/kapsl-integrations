"""Kapsl's Transformers backend: text embedding, reranking and classification
models in SafeTensors, run with PyTorch.

`backend` speaks the contract, `models` runs the three kinds of model,
`batcher` groups texts into batches, `memory` plans what a model needs with
`workspace`, and `files` decides which model folders are accepted.
"""

__version__ = "0.1.0"
