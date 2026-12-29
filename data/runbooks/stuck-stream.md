# Stuck stream consumer
Signs: events arrive but none are delivered, restarts do not help, the saved checkpoint is invalid.
Fix: reset the checkpoint so the worker starts from a valid position. Check for duplicate events afterwards.
