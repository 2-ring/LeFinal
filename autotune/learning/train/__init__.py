"""Fine-tuning on Oscar (to be built).

Intended interface: `train(shards, base_checkpoint) -> checkpoint`; `evaluate(checkpoint, gate) -> report`;
`promote(checkpoint)` hands it to learning.serve.
"""
