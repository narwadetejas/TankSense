"""TankSense: Window-aware leak intelligence for intermittent water supply networks."""

__version__ = "1.0.0"

N1_DEFAULT: float = 1.18
REF_PRESSURE_M: float = 30.0
CALIB_DAYS_DEFAULT: int = 15
LEAK_START_DAY_DEFAULT: int = 18  # 1-indexed day number (0-indexed: 17)
STEP_MINUTES: int = 5
STEP_SECONDS: int = STEP_MINUTES * 60
STEPS_PER_DAY: int = 24 * 60 // STEP_MINUTES  # 288
