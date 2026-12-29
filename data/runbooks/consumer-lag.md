# Consumer lag
Signs: messages wait in the topic, lag grows, no processing errors, consumer CPU is high.
Fix: add consumer replicas (scale up), up to the number of partitions.
