from .generator import generate_signal

__all__ = ["generate_signal"]


# BUILD 011 - Signal Hysteresis Engine
from .hysteresis import hysteresis_signals

if "__all__" in globals():
    __all__ = list(__all__)
    if "hysteresis_signals" not in __all__:
        __all__.append("hysteresis_signals")


# BUILD 011 - Signal Persistence Engine
from .persistence import persistence_signals

if "__all__" in globals():
    __all__ = list(__all__)
    if "persistence_signals" not in __all__:
        __all__.append("persistence_signals")


# BUILD 011 - Minimum Holding Period Engine
from .holding import minimum_holding_signals

if "__all__" in globals():
    __all__ = list(__all__)
    if "minimum_holding_signals" not in __all__:
        __all__.append("minimum_holding_signals")


# BUILD 011 - Unified Signal Policy Engine
from .policy import SignalPolicy, apply_signal_policy

if "__all__" in globals():
    __all__ = list(__all__)
    for name in ("SignalPolicy", "apply_signal_policy"):
        if name not in __all__:
            __all__.append(name)


# BUILD 011 - Continuous Policy Engine
from .continuous import PortfolioState, apply_policy_segment

if "__all__" in globals():
    __all__ = list(__all__)
    for name in ("PortfolioState", "apply_policy_segment"):
        if name not in __all__:
            __all__.append(name)
