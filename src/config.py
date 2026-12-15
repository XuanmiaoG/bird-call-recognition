"""Settings shared by both training runs."""
SEED = 596
EPOCHS = 24
BATCH_SIZE = 32
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
NOISE_FRACTION = 0.65
THRESHOLDS = [i / 100 for i in range(5, 96, 5)]
