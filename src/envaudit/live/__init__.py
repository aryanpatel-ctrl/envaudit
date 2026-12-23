"""Live reward assurance: grade rollouts against a versioned reward spec while a model trains,
audit a random sample at every checkpoint, and raise an anytime-valid alarm when credited
rollouts turn out to be hacks.

  spec       the versioned reward definition, its lint and its pre-training gate
  grading    hot path: one rollout in, a calibrated reward with its uncertainty out
  inference  e-processes, confidence sequences, judge calibration
  runs       run state, checkpoint cycle, audits, patches and signed run certificates
  server     the HTTP service; client: trainer-side adapters
  simulate   a toy policy trained through the engine, to test the alarm end to end
"""
