"""Pure statistical helpers with no model/tokenizer dependency."""
import math
from typing import Tuple


def wilson_score_interval(successes: float, total: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Computes the Wilson score confidence interval for binomial proportions."""
    if total == 0:
        return 0.0, 0.0
    z = 1.95996  # 95% confidence level
    p_hat = successes / total
    denom = 1.0 + (z**2 / total)
    centre_adj = p_hat + (z**2 / (2 * total))
    spread = z * math.sqrt((p_hat * (1 - p_hat) / total) + (z**2 / (4 * total**2)))
    lower = max(0.0, (centre_adj - spread) / denom)
    upper = min(1.0, (centre_adj + spread) / denom)
    return round(lower, 2), round(upper, 2)
