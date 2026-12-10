"""
xLSTM backbone candidate (Beck et al., 2024): explored alongside
`mmm.models.gpt.backbone.GptBackbone` as a second alternative to
`mmm.models.mamba.backbone.MambaBackbone` -- a recurrent architecture, like
Mamba, so it keeps Mamba's constant per-frame cost (plan section 4.5's reason
to prefer a recurrent backbone over attention at all), while testing whether
xLSTM's exponential gating and matrix memory cell (sLSTM/mLSTM) model this
problem's dynamics better than Mamba's selective state space does. Decided
empirically, the same way the GPT candidate is -- vs-teacher loss, jitter,
sliding (`scripts/eval_checkpoints.py`) -- not assumed from either
architecture's reputation.

Interface contract, identical to every other backbone so `MmmPolicy` and
`mmm.models.runtime.build_policy` need no knowledge of which one they hold:

    forward(x, state=None) -> (y, state)   # a whole sequence, training
    step(x, state=None)    -> (y, state)   # one frame, inference
    initial_state(batch)   -> state

Here `state` is the recurrent cell state(s) -- for an mLSTM block, a matrix
memory and a normalizer, not a single vector the way Mamba's is -- the one
real difference `step()`'s caller (`mmm.models.runtime.ModelController`) does
not need to know about, but whoever implements this does.

To implement
------------
- Pick sLSTM, mLSTM, or a stack of both (the paper's own xLSTM blocks mix
  them) -- sized to a comparable parameter count to the Mamba runs it will be
  compared against, for the same reason the GRU baseline is capacity-matched
  (plan section 4.5).
- Verify the recurrent (`step`, frame by frame) and parallel (`forward`, a
  whole sequence at once, needed for efficient training) paths agree
  numerically before any training run -- the same check
  `tests/test_mamba_recurrent_equals_parallel.py` makes for Mamba, and the
  single most valuable test to write first for any new recurrent backbone,
  since a parallel/recurrent mismatch trains one model and deploys another.
- No part of the C++ runtime engine needs this: the engine reads an exported
  weight blob and runs inference, with no attention, KV cache, tokenizer or
  sampling in it. This backbone is a training-time and PyTorch-time-only
  candidate, same as every other backbone, until one is chosen to export.
"""
