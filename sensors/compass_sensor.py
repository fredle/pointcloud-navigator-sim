import numpy as np


class CompassSensor:
    """Simulated compass sensor returning heading with noise."""

    def __init__(self, noise_std: float = 0.02):  # radians ~1 degree
        self.noise_std = noise_std

    def read(self, true_heading: float) -> float:
        return true_heading + np.random.normal(0, self.noise_std)
