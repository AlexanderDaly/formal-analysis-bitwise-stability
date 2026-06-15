"""Draw Decay Mispricing Engine (DDME).

Research-only, paper-trading-first system for testing whether live Kalshi-style
3-way soccer markets lag the mechanical decay of draw probability in tied,
low-event states. See DESIGN.md for the full specification.

Nothing here assumes the edge exists; the package is built to falsify the
hypothesis cheaply.
"""

from ddme.model.fair_value import Probs, fair_value

__all__ = ["Probs", "fair_value"]
__version__ = "0.1.0"
