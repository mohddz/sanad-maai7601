"""The learning loop: record -> timeline -> gaps -> causes -> actions -> plan updates.

Each stage reads only `ExerciseRecord.public_view()`; the ground truth is for the evaluator alone.
"""
