import numpy as np


class GPSSensor:
    """Simulated GPS sensor with configurable noise."""

    def __init__(self, horizontal_noise: float = 0.5, vertical_noise: float = 0.8):
        self.h_noise = horizontal_noise
        self.v_noise = vertical_noise

    def read(self, true_position: np.ndarray) -> np.ndarray:
        noise = np.array([
            np.random.normal(0, self.h_noise),
            np.random.normal(0, self.h_noise),
            np.random.normal(0, self.v_noise),
        ])
        return true_position + noise
