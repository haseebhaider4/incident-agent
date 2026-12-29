# Memory leak after a deploy
Signs: OOMKilled, and memory grows steadily since a new version while traffic is normal.
Fix: roll back. A higher memory limit only delays the next crash.
