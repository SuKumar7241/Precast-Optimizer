# config.py - System Defaults and Configuration

# ─────────────────────────────────────────────────────────────────
# CONSTANTS — PRECAST YARD DEFAULT ASSUMPTIONS
# ─────────────────────────────────────────────────────────────────
DEFAULT_CASTING_TIME   = 2     # hours
DEFAULT_DEMOULD_TIME   = 1     # hours
DEFAULT_RESET_TIME     = 1     # hours
STEAM_SPEEDUP          = 1.30  # steam curing increases strength gain by 30%

DEFAULT_CURING_COST_NORMAL = 200   # ₹/hour
DEFAULT_CURING_COST_STEAM  = 500   # ₹/hour
DEFAULT_YARD_COST          = 300   # ₹/hour (holding)
DEFAULT_MATERIAL_COST      = 3500  # ₹/m³ (base)

MAX_CURING_HRS = 336   # 14 days upper bound

# Feature defaults for non-user-controlled ingredients
DEFAULT_SLAG         = 0.0
DEFAULT_FLY_ASH      = 0.0
DEFAULT_COARSE_AGG   = 950.0
DEFAULT_FINE_AGG     = 800.0
DEFAULT_SUPERPLAST   = 6.0

# Climatic variable defaults
DEFAULT_HUMIDITY     = 60      # % relative humidity
