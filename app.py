
"""
Real Rupee
==========
Mathematical Analysis for Finance - Project 5:
Inflation-adjusted savings planner, Pakistan

Run the dashboard :  streamlit run wealth_planner.py
Run the self-tests:  python wealth_planner.py --test
Requires          :  python>=3.10, numpy, pandas, scipy, streamlit>=1.46, plotly
Theme             :  .streamlit/config.toml (Midnight)

STRUCTURE (single file, layered)
  1. DATA      - Pakistan inflation figures (stored offline, with sources)
  2. ENGINE    - pure maths: compound growth, annuities, discounting, solvers,
                 numerical sensitivity.  No Streamlit / Plotly in this layer.
  3. TESTS     - `--test` verifies the closed forms against a month-by-month
                 simulation, the solvers against their own definitions, and the
                 derivatives against analytic results.
  4. UI        - Streamlit + Plotly: Planner (Your Plan, Analysis, Dashboard) and
                 Reference (Inflation Data, Mathematical Model) pages.

MODEL (all rates are EFFECTIVE ANNUAL unless stated)
  monthly rate            i  = (1+r)^(1/12) - 1
  growth of savings       S0 (1+r)^T
  contributions           C paid monthly, raised by g each year
                          FV = C * (r/i) * [ (1+r)^T - (1+g)^T ] / (r - g)
                          (r = g:  C * (r/i) * T * (1+r)^(T-1);  r = 0:  r/i -> 12)
                          paid at START of month: multiply by (1+i)
  discount function       real value = nominal / (1+pi)^T
  Fisher (exact)          real return = (1+r)/(1+pi) - 1
  goal in future rupees   G (1+pi)^T
  savings gap (real)      G - W/(1+pi)^T
  return pass-through     r(pi) = (1+r0) * ((1+pi)/(1+pi0))^beta - 1
                          beta=0: fixed nominal return; beta=1: return tracks inflation
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.optimize import brentq

# =============================================================================
# 1. DATA  (stored offline - no internet needed on presentation day)
# =============================================================================
# Fiscal-year (July-June) average CPI inflation, percent (Pakistan reports on a
# fiscal-year basis). Source: Pakistan Bureau of Statistics. FY20, FY21, FY22, FY24,
# FY25 and FY26 were checked against PBS Monthly Review / press-release tables;
# FY23 (29.18) agrees with the Pakistan Economic Survey / SBP (29.2) at one decimal.
FY_INFLATION = {
    "FY20": 10.74, "FY21": 8.90, "FY22": 12.15, "FY23": 29.18,
    "FY24": 23.41, "FY25": 4.49, "FY26": 7.05,
}
FY27_YTD = (10.05, "FY27 year-to-date average (Jul-Oct 2026)")

# Headline CPI inflation, year-on-year %, last 12 published months, two decimals as in
# the PBS press releases. Dec 2025 (5.61), Feb 2026 (6.98) and Aug 2026 (11.15) were
# checked directly against the PBS releases; Nov 2025, Sep 2026 and Oct 2026 agree with
# PBS-citing reports.
MONTHLY_YOY = [
    ("Nov 2025", 6.15), ("Dec 2025", 5.61), ("Jan 2026", 5.80), ("Feb 2026", 6.98),
    ("Mar 2026", 7.30), ("Apr 2026", 10.89), ("May 2026", 11.66), ("Jun 2026", 11.07),
    ("Jul 2026", 9.20), ("Aug 2026", 11.15), ("Sep 2026", 10.26), ("Oct 2026", 9.61),
]
DATA_NOTE = ("Source: Pakistan Bureau of Statistics, CPI press releases (monthly year-on-year). "
             "Fiscal-year averages as published in the Pakistan Economic Survey. "
             "Latest month: October 2026.")

MAX_YEARS = 50
STEPUP_CAP = 0.30     # largest yearly contribution increase considered feasible
RETURN_CAP = 0.50     # largest effective annual return considered feasible


def geometric_mean_pct(values_pct) -> float:
    """Compound (geometric) average of percentage rates, in percent."""
    prod = 1.0
    for v in values_pct:
        prod *= 1.0 + v / 100.0
    return (prod ** (1.0 / len(values_pct)) - 1.0) * 100.0


def fy_average(n_years: int) -> float:
    """Geometric average of the last n completed fiscal years (percent)."""
    vals = list(FY_INFLATION.values())[-n_years:]
    return geometric_mean_pct(vals)


# =============================================================================
# 2. ENGINE
# =============================================================================
@dataclass(frozen=True)
class Params:
    savings: float            # S0  current savings (Rs)
    contribution: float       # C   monthly contribution (Rs)
    step_up: float            # g   yearly increase of contribution (fraction)
    years: int                # T   horizon (years)
    goal: float               # G   goal in today's rupees
    ret: float                # r   expected nominal return, effective annual (fraction)
    inflation: float          # pi  annual inflation (fraction)
    timing_start: bool = False        # contributions at start of month (default: end)
    passthrough: float = 0.0          # beta in [0, 1]
    ref_inflation: float | None = None  # pi0: inflation at which `ret` was quoted


def anchor(p: Params) -> Params:
    """Fix pi0 (the inflation level `ret` refers to) so later inflation shocks
    move the return only through the pass-through beta."""
    return p if p.ref_inflation is not None else replace(p, ref_inflation=p.inflation)


def validate(p: Params) -> list[str]:
    e = []
    if not p.savings >= 0: e.append("Current savings cannot be negative.")
    if not p.contribution >= 0: e.append("Monthly contribution cannot be negative.")
    if not (0 <= p.step_up <= STEPUP_CAP):
        e.append(f"Yearly contribution increase must be between 0% and {STEPUP_CAP:.0%}.")
    if not (isinstance(p.years, (int, np.integer)) and 1 <= p.years <= MAX_YEARS):
        e.append(f"Horizon must be a whole number of years from 1 to {MAX_YEARS}.")
    if not p.goal > 0: e.append("Goal must be greater than zero.")
    if not (-0.5 < p.ret <= 1.0): e.append("Expected return must be between -50% and 100%.")
    if not (-0.05 <= p.inflation <= 1.0): e.append("Inflation must be between -5% and 100%.")
    if not (0.0 <= p.passthrough <= 1.0): e.append("Pass-through must be between 0 and 1.")
    if p.savings <= 0 and p.contribution <= 0:
        e.append("Enter either current savings or a monthly contribution (or both).")
    return e


def effective_from_nominal(nominal_annual: float, periods: int = 12) -> float:
    """Nominal annual rate compounded `periods` times a year -> effective annual."""
    return (1.0 + nominal_annual / periods) ** periods - 1.0


def nominal_from_effective(eff: float, periods: int = 12) -> float:
    return periods * ((1.0 + eff) ** (1.0 / periods) - 1.0)


def monthly_rate(r: float) -> float:
    return (1.0 + r) ** (1.0 / 12.0) - 1.0


def contrib_factor(r: float, g: float, T: float) -> float:
    """sum_{k=1..T} (1+g)^(k-1) (1+r)^(T-k)  in closed form."""
    if abs(r - g) < 1e-9:       # removable singularity (and avoids cancellation)
        k = np.arange(int(round(T)))
        return float(np.sum((1 + g) ** k * (1 + r) ** (T - 1 - k)))
    return ((1.0 + r) ** T - (1.0 + g) ** T) / (r - g)


def contributions_fv(C, g, T, r, due=False) -> float:
    """Future value of monthly contributions C, raised by g each year, over T years."""
    i = monthly_rate(r)
    s12 = 12.0 if abs(r) < 1e-12 else r / i     # FV factor of 12 monthly payments of 1
    return C * s12 * contrib_factor(r, g, T) * ((1.0 + i) if due else 1.0)


def r_eff(p: Params, pi: float | None = None) -> float:
    """Return actually earned when inflation is pi (pass-through beta)."""
    p = anchor(p)
    pi = p.inflation if pi is None else pi
    return (1.0 + p.ret) * ((1.0 + pi) / (1.0 + p.ref_inflation)) ** p.passthrough - 1.0


@dataclass
class Outcome:
    r_used: float
    growth: float          # S0 (1+r)^T
    contributions: float   # FV of contributions
    wealth: float          # nominal wealth at T
    wealth_real: float     # in today's rupees (discount function)
    goal_nominal: float    # G (1+pi)^T
    gap_nominal: float     # goal_nominal - wealth   (>0 means short)
    gap_real: float        # goal - wealth_real      (>0 means short)
    real_return: float     # Fisher
    total_paid_in: float   # nominal rupees actually contributed (excl. S0)
    on_track: bool


def total_contributed(C, g, T) -> float:
    return float(12.0 * C * np.sum((1.0 + g) ** np.arange(int(T))))


def outcome(p: Params) -> Outcome:
    p = anchor(p)
    r = r_eff(p)
    growth = p.savings * (1.0 + r) ** p.years
    contrib = contributions_fv(p.contribution, p.step_up, p.years, r, p.timing_start)
    W = growth + contrib
    infl = (1.0 + p.inflation) ** p.years
    goal_n = p.goal * infl
    Wr = W / infl
    return Outcome(
        r_used=r, growth=growth, contributions=contrib, wealth=W, wealth_real=Wr,
        goal_nominal=goal_n, gap_nominal=goal_n - W, gap_real=p.goal - Wr,
        real_return=(1.0 + r) / (1.0 + p.inflation) - 1.0,
        total_paid_in=total_contributed(p.contribution, p.step_up, p.years),
        on_track=(W >= goal_n),
    )


def yearly_series(p: Params) -> pd.DataFrame:
    """Year-by-year path for charts (year 0 .. T)."""
    p = anchor(p)
    r = r_eff(p)
    rows = []
    for t in range(p.years + 1):
        W = p.savings * (1 + r) ** t + (contributions_fv(p.contribution, p.step_up, t, r, p.timing_start) if t else 0.0)
        rows.append(dict(year=t, nominal=W, real=W / (1 + p.inflation) ** t,
                         goal_nominal=p.goal * (1 + p.inflation) ** t, goal_real=p.goal,
                         paid_in=p.savings + total_contributed(p.contribution, p.step_up, t)))
    return pd.DataFrame(rows)


# ----- solvers ---------------------------------------------------------------
@dataclass
class Solve:
    value: float | None
    status: str    # "ok" | "on_track" | "infeasible"


def required_contribution(p: Params) -> float:
    """Closed form: wealth is LINEAR in C, so C* = (G(1+pi)^T - S0(1+r)^T) / FV-factor.
    Returns 0 if the goal is met with no contributions at all."""
    p = anchor(p)
    r = r_eff(p)
    unit = contributions_fv(1.0, p.step_up, p.years, r, p.timing_start)
    need = p.goal * (1 + p.inflation) ** p.years - p.savings * (1 + r) ** p.years
    return max(0.0, need / unit)


@dataclass
class BreakEven:
    value: float | None
    status: str    # "ok" | "fails_at_zero" | "robust"


def break_even_inflation(p: Params, method: str = "auto") -> BreakEven:
    """Inflation rate at which the plan exactly reaches the goal.
    beta = 0 : wealth does not depend on pi -> closed form pi* = (W/G)^(1/T) - 1.
    beta > 0 : return moves with pi -> numerical root (brentq)."""
    p = anchor(p)
    if method == "auto":
        method = "closed" if p.passthrough == 0 else "numeric"
    if method == "closed":
        W = outcome(p).wealth
        pi = (W / p.goal) ** (1.0 / p.years) - 1.0
        if pi < 0: return BreakEven(pi, "fails_at_zero")
        if pi > 1.0: return BreakEven(pi, "robust")
        return BreakEven(pi, "ok")
    h = lambda x: outcome(replace(p, inflation=x)).gap_real     # >0 : short
    grid = np.linspace(-0.05, 1.0, 211)
    vals = np.array([h(x) for x in grid])
    if vals[0] > 0: return BreakEven(None, "fails_at_zero")
    idx = np.where(vals > 0)[0]
    if len(idx) == 0: return BreakEven(None, "robust")
    k = int(idx[0])
    root = brentq(h, grid[k - 1], grid[k], xtol=1e-13)
    if root < 0: return BreakEven(root, "fails_at_zero")
    return BreakEven(root, "ok")


def required_stepup(p: Params) -> Solve:
    p = anchor(p)
    f = lambda g: outcome(replace(p, step_up=g)).gap_real
    if f(p.step_up) <= 0: return Solve(p.step_up, "on_track")
    if f(STEPUP_CAP) > 0: return Solve(None, "infeasible")
    return Solve(brentq(f, p.step_up, STEPUP_CAP, xtol=1e-13), "ok")


def required_return(p: Params) -> Solve:
    p = anchor(p)
    f = lambda r: outcome(replace(p, ret=r)).gap_real
    if f(p.ret) <= 0: return Solve(p.ret, "on_track")
    if f(RETURN_CAP) > 0: return Solve(None, "infeasible")
    return Solve(brentq(f, p.ret, RETURN_CAP, xtol=1e-13), "ok")


def required_years(p: Params) -> Solve:
    """Smallest whole number of years (bounded search) that reaches the goal."""
    p = anchor(p)
    if outcome(p).gap_real <= 0: return Solve(p.years, "on_track")
    for T in range(p.years + 1, MAX_YEARS + 1):
        if outcome(replace(p, years=T)).gap_real <= 0: return Solve(T, "ok")
    return Solve(None, "infeasible")


def goal_year(p: Params):
    """First whole year in which wealth, in today's money, reaches the goal (None if not within MAX_YEARS).
    Same model as everything else: the plan is simply evaluated at each horizon T = 1, 2, ..."""
    p = anchor(p)
    for T in range(1, MAX_YEARS + 1):
        if outcome(replace(p, years=T)).gap_real <= 0:
            return T
    return None


# ----- present-value cost of fixes (discount function at inflation) ----------
def contribution_stream(C, g, T) -> np.ndarray:
    m = np.arange(12 * int(T))
    return C * (1.0 + g) ** (m // 12)


def pv_stream(stream: np.ndarray, pi: float, due: bool) -> float:
    """Present value, in TODAY's rupees, of a monthly payment stream (discount at inflation)."""
    m = np.arange(len(stream))
    t = (m if due else m + 1) / 12.0
    return float(np.sum(stream / (1.0 + pi) ** t))


def ranked_fixes(p: Params) -> dict:
    """Fixes that close the gap, ranked by the present value (today's rupees) of the
    EXTRA contributions the household must make. Higher return and a lower goal are
    alternatives, not ranked (they are not comparable costs)."""
    p = anchor(p)
    o = outcome(p)
    if o.on_track:
        return dict(on_track=True, fixes=[], alternatives={})
    base = contribution_stream(p.contribution, p.step_up, p.years)
    fixes = []
    c_star = required_contribution(p)
    extra = contribution_stream(c_star - p.contribution, p.step_up, p.years)
    fixes.append(dict(key="contribution", label="Save more every month", value=c_star,
                      pv_cost=pv_stream(extra, p.inflation, p.timing_start), feasible=True,
                      detail=f"raise monthly saving to {fmt_rs(c_star)}"))
    s = required_stepup(p)
    if s.status == "ok":
        extra = contribution_stream(p.contribution, s.value, p.years) - base
        fixes.append(dict(key="step_up", label="Raise contributions yearly", value=s.value,
                          pv_cost=pv_stream(extra, p.inflation, p.timing_start), feasible=True,
                          detail=f"increase contribution by {s.value:.1%} every year"))
    else:
        fixes.append(dict(key="step_up", label="Raise contributions yearly", value=None,
                          pv_cost=None, feasible=False,
                          detail=f"not feasible even at {STEPUP_CAP:.0%} a year"))
    y = required_years(p)
    if y.status == "ok":
        long = contribution_stream(p.contribution, p.step_up, y.value)
        short = np.concatenate([base, np.zeros(len(long) - len(base))])
        fixes.append(dict(key="years", label="Save for longer", value=y.value,
                          pv_cost=pv_stream(long - short, p.inflation, p.timing_start), feasible=True,
                          detail=f"extend the horizon to {y.value} years"))
    else:
        fixes.append(dict(key="years", label="Save for longer", value=None, pv_cost=None,
                          feasible=False, detail=f"not reachable within {MAX_YEARS} years"))
    fixes.sort(key=lambda d: (not d["feasible"], d["pv_cost"] if d["pv_cost"] is not None else 0))
    rr = required_return(p)
    alt = dict(
        return_needed=rr,
        goal_achievable=o.wealth_real,
        goal_cut=p.goal - o.wealth_real,
    )
    return dict(on_track=False, fixes=fixes, alternatives=alt)


# ----- numerical sensitivity analysis ---------------------------------------
def _W(p: Params, **kw) -> float:
    return outcome(replace(p, **kw)).wealth_real


def sensitivities(p: Params) -> pd.DataFrame:
    """Marginal effect on real final wealth of a small standard change in each input,
    by central finite differences (a numerical derivative)."""
    p = anchor(p)
    rows = []

    def cd(name, key, h, unit_scale, unit_label):
        x = getattr(p, key)
        d = (_W(p, **{key: x + h}) - _W(p, **{key: x - h})) / (2 * h)
        rows.append(dict(input=name, change=unit_label, effect=d * unit_scale))

    cd("Expected return", "ret", 1e-4, 0.01, "+1 percentage point")
    cd("Inflation", "inflation", 1e-4, 0.01, "+1 percentage point")
    cd("Monthly contribution", "contribution", max(1.0, p.contribution * 1e-4), 1000.0, "+Rs 1,000 a month")
    cd("Contribution step-up", "step_up", 1e-4, 0.01, "+1 percentage point a year")
    cd("Current savings", "savings", max(1.0, p.savings * 1e-4 + 1.0), 100000.0, "+Rs 100,000")
    if p.years >= 2:
        d = (_W(p, years=p.years + 1) - _W(p, years=p.years - 1)) / 2.0
    else:
        d = _W(p, years=p.years + 1) - _W(p)
    rows.append(dict(input="Horizon", change="+1 year", effect=d))
    return pd.DataFrame(rows)


def tornado(p: Params) -> pd.DataFrame:
    """Change in real final wealth from a standard shock to each assumption."""
    p = anchor(p)
    base = outcome(p).wealth_real
    shocks = [
        ("Expected return", "ret", p.ret - 0.02, p.ret + 0.02, "-2 / +2 pts"),
        ("Inflation", "inflation", max(-0.05, p.inflation - 0.02), p.inflation + 0.02, "-2 / +2 pts"),
        ("Monthly contribution", "contribution", p.contribution * 0.8, p.contribution * 1.2, "-20% / +20%"),
        ("Contribution step-up", "step_up", max(0.0, p.step_up - 0.02), min(STEPUP_CAP, p.step_up + 0.02), "-2 / +2 pts"),
        ("Current savings", "savings", p.savings * 0.8, p.savings * 1.2, "-20% / +20%"),
        ("Horizon", "years", max(1, p.years - 2), min(MAX_YEARS, p.years + 2), "-2 / +2 years"),
    ]
    rows = []
    for name, key, lo, hi, label in shocks:
        dlo = _W(p, **{key: lo}) - base
        dhi = _W(p, **{key: hi}) - base
        rows.append(dict(input=name, shock=label, low_input_delta=dlo, high_input_delta=dhi,
                         span=abs(dhi - dlo)))
    return pd.DataFrame(rows).sort_values("span", ascending=False).reset_index(drop=True)


def gap_grid(p: Params, infl_pct=None, ret_pct=None):
    """Savings gap (real, today's Rs) over a grid of inflation x base return."""
    p = anchor(p)
    infl_pct = np.arange(2, 31, 2) if infl_pct is None else infl_pct
    ret_pct = np.arange(4, 31, 2) if ret_pct is None else ret_pct
    z = np.array([[outcome(replace(p, inflation=i / 100, ret=r / 100)).gap_real
                   for i in infl_pct] for r in ret_pct])
    return np.asarray(infl_pct), np.asarray(ret_pct), z


# ----- what-if dashboard logic -------------------------------------------------
MAX_SCENARIOS = 5
LIVE_NAME = "Your plan"

# Illustrative shocks (NOT forecasts): each maps a plan to a stressed plan.
STRESS_PRESETS = {
    "Inflation +5 points": lambda p: replace(p, inflation=p.inflation + 0.05),
    "Return -4 points": lambda p: replace(p, ret=p.ret - 0.04),
    "No salary growth (step-up 0)": lambda p: replace(p, step_up=0.0),
    "Contribution -20%": lambda p: replace(p, contribution=p.contribution * 0.8),
}


def apply_stress(p: Params, key: str) -> Params:
    return STRESS_PRESETS[key](anchor(p))


def compare_plans(base: Params, alt: Params) -> dict:
    """Side-by-side change between a base plan and a what-if plan."""
    ob, oa = outcome(base), outcome(alt)
    return dict(
        outcome_base=ob, outcome_alt=oa,
        wealth_real_delta=oa.wealth_real - ob.wealth_real,
        gap_delta=oa.gap_real - ob.gap_real,
        flipped=ob.on_track != oa.on_track,
        break_even_base=break_even_inflation(base),
        break_even_alt=break_even_inflation(alt),
    )


def normalize_signed(z) -> np.ndarray:
    """Scale positive values by the largest positive and negative values by the largest
    negative magnitude, so BOTH signs use the full colour range (a symmetric scale
    would wash out the smaller side)."""
    z = np.asarray(z, dtype=float)
    out = np.zeros_like(z)
    pos = z.max() if z.size and z.max() > 0 else 0.0
    neg = -z.min() if z.size and z.min() < 0 else 0.0
    if pos > 0:
        out = np.where(z > 0, z / pos, out)
    if neg > 0:
        out = np.where(z < 0, z / neg, out)
    return out


# ----- formatting -------------------------------------------------------------
def fmt_rs(x: float) -> str:
    s = "-" if x < 0 else ""
    a = abs(x)
    if a >= 1e7: return f"{s}Rs {a / 1e7:,.2f} crore"
    if a >= 1e5: return f"{s}Rs {a / 1e5:,.2f} lakh"
    return f"{s}Rs {a:,.0f}"


def axis_scale(max_value: float):
    if max_value >= 1e7: return 1e7, "Rs crore"
    if max_value >= 1e5: return 1e5, "Rs lakh"
    return 1.0, "Rs"


# =============================================================================
# 3. SELF-TESTS    python wealth_planner.py --test
# =============================================================================
def _simulate(S0, C, g, T, r, due):
    """Independent month-by-month simulation (no closed forms)."""
    i = (1 + r) ** (1 / 12) - 1
    bal = S0
    for m in range(12 * T):
        c = C * (1 + g) ** (m // 12)
        bal = (bal + c) * (1 + i) if due else bal * (1 + i) + c
    return bal


def run_tests() -> int:
    results = []

    def check(name, cond, detail=""):
        results.append((name, bool(cond), detail))

    rng = np.random.default_rng(7)

    # 1. closed form vs simulation
    worst = 0.0
    for _ in range(300):
        S0 = float(rng.uniform(0, 5e6)); C = float(rng.uniform(0, 1e5))
        g = float(rng.uniform(0, 0.2)); T = int(rng.integers(1, 31)); r = float(rng.uniform(-0.05, 0.4))
        for due in (False, True):
            cf = S0 * (1 + r) ** T + contributions_fv(C, g, T, r, due)
            sim = _simulate(S0, C, g, T, r, due)
            worst = max(worst, abs(cf - sim) / max(1.0, abs(sim)))
    check("closed form == month-by-month simulation (300 random cases x 2 timings)", worst < 1e-9, f"worst rel. error {worst:.2e}")

    # 2. limit cases
    T = 12; C = 10000.0
    check("r = 0: contributions simply add up",
          abs(contributions_fv(C, 0.0, T, 0.0) - 12 * C * T) < 1e-6)
    r = 0.12; i = monthly_rate(r)
    check("g = 0: reduces to the textbook ordinary annuity",
          abs(contributions_fv(C, 0.0, T, r) - C * ((1 + i) ** (12 * T) - 1) / i) < 1e-4)
    check("r = g (singular case) matches simulation",
          abs(contributions_fv(C, 0.1, 10, 0.1) - (_simulate(0, C, 0.1, 10, 0.1, False))) < 1e-4)
    check("pi = 0: real wealth equals nominal wealth",
          abs(outcome(Params(1e5, 1e4, 0.05, 10, 5e6, 0.1, 0.0)).wealth_real - outcome(Params(1e5, 1e4, 0.05, 10, 5e6, 0.1, 0.0)).wealth) < 1e-6)

    base = Params(500000, 25000, 0.08, 15, 20_000_000, 0.14, 0.0961)
    o = outcome(base)

    # 3. Fisher
    check("real return is exactly (1+r)/(1+pi)-1", abs(o.real_return - ((1.14) / (1.0961) - 1)) < 1e-12)
    check("real wealth = nominal / (1+pi)^T", abs(o.wealth_real - o.wealth / 1.0961 ** 15) < 1e-6)
    check("gap_real and gap_nominal are consistent", abs(o.gap_real * 1.0961 ** 15 - o.gap_nominal) < 1e-4)

    # 4. required contribution: closed form vs brentq vs plug-back
    cs = required_contribution(base)
    f = lambda c: outcome(replace(base, contribution=c)).gap_real
    cb = brentq(f, 0, 1e7, xtol=1e-9)
    check("required contribution: closed form == brentq", abs(cs - cb) < 1e-4, f"{cs:,.2f} vs {cb:,.2f}")
    check("required contribution closes the gap to ~0", abs(f(cs)) < 1e-4)

    # 5. break-even inflation
    be = break_even_inflation(base)
    ben = break_even_inflation(base, method="numeric")
    check("break-even inflation: closed form == numerical root", be.status == "ok" and abs(be.value - ben.value) < 1e-9, f"{be.value:.6%}")
    check("at break-even inflation the gap is ~0", abs(outcome(replace(base, inflation=be.value)).gap_real) < 1e-3)

    # 6. other solvers
    s = required_stepup(base)
    check("required step-up closes the gap", s.status in ("ok", "infeasible") and (s.status == "infeasible" or abs(outcome(replace(base, step_up=s.value)).gap_real) < 1e-3), f"{s.status} {s.value}")
    rr = required_return(base)
    check("required return closes the gap", rr.status == "ok" and abs(outcome(replace(base, ret=rr.value)).gap_real) < 1e-3, f"{rr.value:.4%}")
    ry = required_years(base)
    check("required years: reaches goal and one year less does not",
          ry.status == "ok" and outcome(replace(base, years=ry.value)).gap_real <= 0 and outcome(replace(base, years=ry.value - 1)).gap_real > 0, f"{ry.value}")

    # 7. derivatives vs analytic
    sens = sensitivities(base).set_index("input")["effect"]
    r0 = o.r_used
    analytic_C = (o.contributions / base.contribution) / (1.0961 ** 15) * 1000.0
    analytic_S = ((1 + r0) ** 15) / (1.0961 ** 15) * 100000.0
    check("dW/dC (central difference) == analytic", abs(sens["Monthly contribution"] - analytic_C) / analytic_C < 1e-6)
    check("dW/dS0 (central difference) == analytic", abs(sens["Current savings"] - analytic_S) / analytic_S < 1e-6)
    d = lambda h: (outcome(replace(base, ret=base.ret + h)).wealth_real - outcome(replace(base, ret=base.ret - h)).wealth_real) / (2 * h)
    ref = (4 * d(0.0025) - d(0.005)) / 3            # Richardson-extrapolated reference (O(h^4))
    e1, e2 = abs(d(0.02) - ref), abs(d(0.01) - ref)
    check("dW/dr: central-difference error shrinks ~4x when step halves (O(h^2))",
          3.0 < e1 / e2 < 5.0, f"error ratio {e1 / e2:.2f}")
    check("dW/dr used by the app (h=1e-4) agrees with the reference to 6 digits",
          abs(sens["Expected return"] / 0.01 - ref) / abs(ref) < 1e-6)

    # 8. rate convention
    check("nominal <-> effective rate round trip", abs(nominal_from_effective(effective_from_nominal(0.12)) - 0.12) < 1e-12)
    check("12% nominal monthly = 12.6825% effective", abs(effective_from_nominal(0.12) - 0.126825030131969) < 1e-12)

    # 9. pass-through
    pt0 = outcome(replace(base, passthrough=0.0, ref_inflation=base.inflation))
    check("beta = 0 equals fixed-return model", abs(pt0.wealth - o.wealth) < 1e-6)
    p1 = Params(1e6, 0.0, 0.0, 10, 2e6, 0.14, 0.10, passthrough=1.0)
    a = outcome(p1).wealth_real; b = outcome(replace(anchor(p1), inflation=0.25)).wealth_real
    check("beta = 1 and no contributions: real wealth independent of inflation", abs(a - b) < 1e-6)
    pb = replace(base, passthrough=0.5)
    ben2 = break_even_inflation(pb)
    check("break-even with pass-through (numeric) closes the gap", ben2.status in ("ok", "robust", "fails_at_zero") and (ben2.status != "ok" or abs(outcome(replace(anchor(pb), inflation=ben2.value)).gap_real) < 1e-3), f"{ben2.status} {ben2.value}")

    # 10. fixes + PV cost
    fx = ranked_fixes(base)
    costs = [f_["pv_cost"] for f_ in fx["fixes"] if f_["feasible"]]
    check("fixes ranked by present-value cost (ascending)", costs == sorted(costs) and len(costs) >= 1)
    extra = contribution_stream(100.0, 0.0, 2)
    loop_pv = sum(100.0 / (1 + 0.1) ** ((m + 1) / 12) for m in range(24))
    check("PV of a payment stream matches a direct loop", abs(pv_stream(extra, 0.1, False) - loop_pv) < 1e-9)
    on = ranked_fixes(replace(base, goal=1_000_000))
    check("already-on-track plan returns no fixes", on["on_track"] and on["fixes"] == [])

    # 11. data
    check("FY table has 7 completed fiscal years", len(FY_INFLATION) == 7)
    check("5-year geometric average = 14.87%", abs(fy_average(5) - 14.87) < 0.005, f"{fy_average(5):.4f}")
    check("7-year geometric average = 13.40%", abs(fy_average(7) - 13.40) < 0.005, f"{fy_average(7):.4f}")
    check("monthly table has 12 months, latest = Oct 2026 9.61%", len(MONTHLY_YOY) == 12 and MONTHLY_YOY[-1] == ("Oct 2026", 9.61))

    # 12. validation
    check("validation rejects bad input", len(validate(replace(base, goal=0, years=0, savings=-1))) >= 3)
    check("validation accepts the sample household", validate(base) == [])

    # 13. what-if dashboard logic
    sp = apply_stress(base, "Inflation +5 points")
    check("stress preset: inflation +5 points", abs(sp.inflation - (base.inflation + 0.05)) < 1e-12 and sp.ret == base.ret)
    check("stress preset: return -4 points", abs(apply_stress(base, "Return -4 points").ret - (base.ret - 0.04)) < 1e-12)
    check("stress preset: no salary growth", apply_stress(base, "No salary growth (step-up 0)").step_up == 0.0)
    check("stress preset: contribution -20%", abs(apply_stress(base, "Contribution -20%").contribution - 0.8 * base.contribution) < 1e-9)
    same = compare_plans(base, base)
    check("what-if with unchanged sliders shows zero change",
          abs(same["wealth_real_delta"]) < 1e-9 and abs(same["gap_delta"]) < 1e-9 and not same["flipped"])
    up = compare_plans(base, replace(base, contribution=base.contribution * 2))
    check("doubling contribution raises wealth and shrinks the gap", up["wealth_real_delta"] > 0 and up["gap_delta"] < 0)
    big = compare_plans(base, replace(base, contribution=200000.0))
    check("a big enough contribution flips the verdict to on-track", big["flipped"] and big["outcome_alt"].on_track)
    worse = compare_plans(base, apply_stress(base, "Inflation +5 points"))
    check("higher inflation lowers real wealth and break-even stays below base",
          worse["wealth_real_delta"] < 0 and worse["gap_delta"] > 0)
    gi, gr, gz = gap_grid(base)
    zn = normalize_signed(gz)
    check("heatmap grid has both shortfall and surplus cells (orange and blue)", (gz > 0).any() and (gz < 0).any())
    check("normalised heatmap uses full range on BOTH sides", abs(zn.max() - 1) < 1e-12 and abs(zn.min() + 1) < 1e-12)
    check("normalisation preserves sign and zero",
          np.array_equal(np.sign(zn), np.sign(gz)))
    check("up to 5 scenarios are allowed", MAX_SCENARIOS == 5)
    gy = goal_year(base)
    check("goal year: reached in that year, not in the year before",
          gy is not None and outcome(replace(base, years=gy)).gap_real <= 0
          and (gy == 1 or outcome(replace(base, years=gy - 1)).gap_real > 0), f"{gy}")
    easy = replace(base, goal=base.savings * 0.5)
    check("goal year: goal already below today's savings is reached in year 1", goal_year(easy) == 1)
    check("goal year: impossible goal returns None", goal_year(replace(base, goal=1e15)) is None)
    if outcome(base).gap_real > 0:
        check("goal year agrees with required_years for a short plan", goal_year(base) == required_years(base).value)

    ok = sum(1 for _, c, _ in results if c)
    print("\nSELF-TESTS")
    print("=" * 78)
    for name, c, detail in results:
        print(f"[{'PASS' if c else 'FAIL'}] {name}" + (f"   ({detail})" if detail else ""))
    print("=" * 78)
    print(f"{ok}/{len(results)} passed")
    return 0 if ok == len(results) else 1


# =============================================================================
# 4. UI  (Streamlit + Plotly) - thin layer: it only draws what the engine returns
# =============================================================================
# Midnight theme. Page colours come from .streamlit/config.toml; the values below only
# colour the Plotly charts, which draw on a transparent background.
BG_COLOR = "#0b1220"
TEXT_COLOR = "#e6ebf5"
MUTED_COLOR = "#8a97b2"
GRID_COLOR = "rgba(138,151,178,0.16)"
SERIES_COLORS = ["#3b82f6", "#ff4b4b", "#10b981", "#f59e0b", "#8b5cf6"]   # blue, red, emerald, gold, purple (fixed order)
SCENARIO_COLORS = SERIES_COLORS + ["#14b8a6"]                           # live plan + up to 5 saved scenarios
SCENARIO_SYMBOLS = ["circle", "square", "diamond", "triangle-up", "cross", "x"]   # second cue so lines never rely on colour alone
GOAL_COLOR = "#9aa0a6"
SHORT_COLOR = "#ff4b4b"      # shortfall (red)
SURPLUS_COLOR = "#10b981"    # surplus (emerald)
NEUTRAL_COLOR = "#2b3856"    # heatmap midpoint: muted navy-grey

FONT_BODY = '"Inter", "Segoe UI", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif'
FONT_HEAD = FONT_BODY
STYLE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
html, body, .stApp, .stMarkdown, .stMarkdown p, .stMarkdown li, [data-testid="stWidgetLabel"] p,
[data-testid="stCaptionContainer"], [data-testid="stMetricLabel"], .stButton button, [data-testid="stTabs"] button p,
[data-testid="stExpander"] summary p, input, textarea, [data-baseweb="select"], h1, h2, h3, h4, h5, h6,
[data-testid="stMetricValue"], [data-testid="stDataFrame"] {
     font-family: "Inter", "Segoe UI", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif; }
h1 { font-size: 2rem; font-weight: 600; line-height: 1.2; }
h2, h3 { font-weight: 600; }
[data-testid="stMetricValue"] { font-weight: 600; font-variant-numeric: tabular-nums; }
[data-testid="stMetricLabel"] p { font-size: 0.9rem; }
h5 { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.1em; font-weight: 600; opacity: 0.65; margin: 0.9rem 0 0.2rem 0; }
hr { border: none; border-top: 1px solid rgba(138,151,178,0.25); margin: 1.5rem 0; }
.stButton button, [data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div,
[data-testid="stAlert"], [data-testid="stExpander"], [data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stDataFrame"], details { border-radius: 6px !important; }
.stButton button { font-weight: 500; padding: 0.4rem 1rem; }
[data-testid="stMetric"] { padding: 0.15rem 0 0.35rem 0; }
.block-container, [data-testid="stMainBlockContainer"] { padding-top: 2.5rem; padding-bottom: 4rem;
     padding-left: 2rem; padding-right: 2rem; max-width: 100%; }
[data-testid="stPlotlyChart"] { margin-top: 0.25rem; }
footer, #MainMenu, .stDeployButton, [data-testid="stAppDeployButton"], [data-testid="stMainMenu"],
[data-testid="stStatusWidget"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebarCollapseButton"], [data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebarHeader"] button, [data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] { opacity: 1 !important; visibility: visible !important; }
[data-testid="stSidebar"] .stButton button { justify-content: flex-start; text-align: left; border: none;
     background: transparent; box-shadow: none; padding: 0.4rem 0.7rem; font-weight: 400; font-size: 1rem; }
[data-testid="stSidebar"] .stButton button p { font-size: 1rem; }
[data-testid="stSidebar"] .stButton button > div, [data-testid="stSidebar"] .stButton button p { justify-content: flex-start; text-align: left; width: 100%; }
[data-testid="stSidebar"] .stButton button:hover { background: rgba(138,151,178,0.10); }
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] { background: rgba(138,151,178,0.18) !important;
     color: inherit !important; font-weight: 500; }
[data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] { min-height: calc(100vh - 7rem); }
[data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] > div:last-child { margin-top: auto; }
.rr-brand { font-size: 1.8rem; font-weight: 600; padding: 0.2rem 0.7rem 0.6rem; }
.rr-foot { font-size: 0.85rem; opacity: 0.7; padding: 0 0.7rem; }
</style>
"""

PLOT_CONFIG = {"displayModeBar": True, "displaylogo": False, "scrollZoom": False,
               "modeBarButtons": [["zoomIn2d", "zoomOut2d", "resetScale2d"]]}
PRESETS = ["Latest month", "Pick a month", "FY27 so far (Jul-Oct 2026)", "5-year average (FY22-FY26)",
           "7-year average (FY20-FY26)", "Custom"]
DEMO = dict(in_savings=500000.0, in_contrib=25000.0, in_stepup=8.0, in_years=15,
            in_goal=8_000_000.0, in_return=14.0, preset="Latest month")
MONTH_NAMES = [m for m, _ in reversed(MONTHLY_YOY)]
VIEWS = ["Real", "Nominal", "Both"]
NAV = {"Planner": ["Your Plan", "Analysis", "Dashboard"],
       "Reference": ["Inflation Data", "Mathematical Model"]}
# Widget state is dropped when a page does not draw the widget; these keys are re-saved on every run.
PERSIST_KEYS = ["in_savings", "in_contrib", "in_stepup", "in_years", "in_goal", "in_return", "preset", "preset_month",
                "in_custom", "adv_timing", "adv_conv", "adv_beta", "view3", "stress_max",
                "wi_infl", "wi_ret", "wi_contrib", "wi_step", "wi_years"]


def random_demo(rng) -> dict:
    preset = str(rng.choice([x for x in PRESETS if x != "Custom"]))
    d = dict(
        in_savings=float(rng.choice(np.arange(100000, 2000001, 50000))),
        in_contrib=float(rng.choice(np.arange(10000, 60001, 5000))),
        in_stepup=float(rng.choice([0, 3, 5, 8, 10])),
        in_years=int(rng.choice([10, 15, 20])),
        in_goal=float(rng.choice(np.arange(3_000_000, 30_000_001, 1_000_000))),
        in_return=float(rng.choice(np.arange(10, 19, 1))),
        preset=preset,
    )
    if preset == "Pick a month":
        d["preset_month"] = str(rng.choice(MONTH_NAMES))
    return d


def resolve_inflation(ss):
    """(fraction, description) for the chosen inflation preset, or (None, None)."""
    preset = ss.get("preset")
    if preset is None:
        return None, None
    if preset == "Latest month":
        name, v = MONTHLY_YOY[-1]
        return v / 100, f"{name} year-on-year CPI"
    if preset == "Pick a month":
        name = ss.get("preset_month") or MONTHLY_YOY[-1][0]
        return dict(MONTHLY_YOY)[name] / 100, f"{name} year-on-year CPI"
    if preset.startswith("FY27"):
        return FY27_YTD[0] / 100, FY27_YTD[1] + ", a four-month average"
    if preset.startswith("5-year"):
        return fy_average(5) / 100, "geometric mean of fiscal-year CPI, FY22-FY26"
    if preset.startswith("7-year"):
        return fy_average(7) / 100, "geometric mean of fiscal-year CPI, FY20-FY26"
    v = ss.get("in_custom")
    return (None, None) if v is None else (v / 100, "custom assumption")


def build_params(ss):
    """-> (Params | None, missing_labels). Percent inputs become fractions."""
    need = [("in_savings", "current savings"), ("in_contrib", "monthly contribution"),
            ("in_stepup", "yearly increase"), ("in_years", "time horizon"),
            ("in_goal", "goal"), ("in_return", "expected return")]
    missing = [label for key, label in need if ss.get(key) is None]
    infl, _ = resolve_inflation(ss)
    if infl is None:
        missing.append("inflation assumption")
    if missing:
        return None, missing
    ret = ss["in_return"] / 100
    if (ss.get("adv_conv") or "Effective annual") != "Effective annual":
        ret = effective_from_nominal(ret)
    p = Params(savings=float(ss["in_savings"]), contribution=float(ss["in_contrib"]),
               step_up=ss["in_stepup"] / 100, years=int(ss["in_years"]), goal=float(ss["in_goal"]),
               ret=ret, inflation=infl,
               timing_start=((ss.get("adv_timing") or "End of month") == "Start of month"),
               passthrough=float(ss.get("adv_beta") or 0.0))
    return anchor(p), []


def plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


# ----- notes (rule-based facts tied to the results) ---------------------------
def get_tips(step: int, p: Params, o: Outcome, ctx: dict) -> list[str]:
    t = []
    if step == 1:
        a5, latest = fy_average(5), MONTHLY_YOY[-1][1]
        if (ctx.get("preset") or "").startswith(("5-year", "7-year", "Latest", "Pick")) and abs(a5 - latest) > 3:
            t.append(f"5-year fiscal-year average: {a5:.2f}%. Latest month: {latest:.2f}%.")
    if step == 3:
        loss = 1 - o.wealth_real / o.wealth if o.wealth else 0
        t.append(f"Inflation reduces final wealth by {loss:.0%} in real terms: {fmt_rs(o.wealth)} in future rupees "
                 f"equals {fmt_rs(o.wealth_real)} today.")
        if o.real_return < 0:
            t.append("Return is below inflation: purchasing power falls while the balance grows.")
        else:
            t.append(f"Real return: {o.real_return:.1%} = (1 + return) / (1 + inflation) - 1.")
    if step == 4:
        be = ctx.get("break_even")
        if be is not None and be.status == "ok":
            margin = be.value - p.inflation
            if margin < 0:
                t.append(f"The plan misses the goal at the assumed inflation. Break-even is {be.value:.2%}, "
                         f"{-margin * 100:.2f} points below the assumption.")
            else:
                t.append(f"Margin to break-even: {margin * 100:.2f} percentage points of inflation.")
        if p.passthrough > 0:
            t.append(f"Return pass-through: {p.passthrough:.0%} of any change in inflation (assumption).")
    if step == 5:
        t.append("Costs are present values in today's rupees, discounted at the inflation rate.")
        fixes = ctx.get("fixes") or []
        if fixes and fixes[0]["feasible"] and fixes[0]["key"] == "years":
            t.append("Lowest-cost fix: a longer horizon.")
    return t[:2]


# ----- Plotly figure builders ----------------------------------------------
def _layout(go, fig, title, ytitle, xtitle=None, height=480, legend=False, right=20):
    fig.update_layout(title=dict(text=title, x=0, xanchor="left", y=0.97, yanchor="top", yref="container",
                                 font=dict(family=FONT_HEAD, size=19, color=TEXT_COLOR)), height=height,
                      font=dict(family=FONT_BODY, size=15, color=TEXT_COLOR),
                      hoverlabel=dict(font=dict(family=FONT_BODY, size=15)),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10, r=right, t=(90 if legend else 60) if title else (60 if legend else 20), b=50), hovermode="closest",
                      modebar=dict(bgcolor="rgba(0,0,0,0)", color=MUTED_COLOR, activecolor=TEXT_COLOR),
                      showlegend=legend,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                                  font=dict(size=15, color=TEXT_COLOR)),
                      yaxis=dict(title=dict(text=ytitle, font=dict(size=15, color=MUTED_COLOR)), tickfont=dict(size=14, color=MUTED_COLOR),
                                 automargin=True, gridcolor=GRID_COLOR, zeroline=False),
                      xaxis=dict(title=dict(text=xtitle, font=dict(size=15, color=MUTED_COLOR)), tickfont=dict(size=14, color=MUTED_COLOR),
                                 automargin=True, gridcolor="rgba(138,151,178,0.08)", zeroline=False))
    return fig


def _line(go, x, y, name, color, div, dash=None, end_label=False, label_pos="middle right", symbol=None, width=3, rank=None):
    n = len(x)
    if symbol:       # a marker every 5 years and at the end, in this line's own shape
        sizes = [9 if (i % 5 == 0 or i == n - 1) else 0 for i in range(n)]
        mk = dict(size=sizes, color=color, symbol=symbol, line=dict(color=BG_COLOR, width=1.5))
    else:            # one small filled dot at the line's end
        mk = dict(size=[0] * (n - 1) + [9], color=color, line=dict(width=0))
    return go.Scatter(
        x=list(x), y=[v / div for v in y], name=name, legendrank=rank, mode="lines+markers+text" if end_label else "lines+markers",
        line=dict(color=color, width=width, dash=dash), textfont=dict(size=15, color=color), marker=mk,
        text=[""] * (n - 1) + [name] if end_label else None, textposition=label_pos, cliponaxis=False,
        customdata=[fmt_rs(v) for v in y], hovertemplate="Year %{x}: %{customdata}<extra>" + name + "</extra>")


OVERLAP_DASHES = ["dash", "dot", "dashdot", "longdash", "longdashdot"]


def _add_series(go, fig, specs, div):
    """specs: [(name, years, values, colour, marker symbol)]. Where a later line sits exactly on an earlier one
    (3+ consecutive years), the later line is redrawn dashed on top so both colours show."""
    n = len(specs)
    for i in reversed(range(n)):             # earlier series on top, legend order kept by rank
        name, x, y, col, sym = specs[i]
        fig.add_trace(_line(go, x, y, name, col, div, symbol=sym, rank=i + 1))
    for i in range(1, n):
        name, x, y, col, _ = specs[i]
        prev = [dict(zip(list(sp[1]), list(sp[2]))) for sp in specs[:i]]
        hit = [any(abs(v - pm[xx]) <= 1e-6 * max(1.0, abs(v)) for pm in prev if xx in pm) for xx, v in zip(x, y)]
        k = 0
        while k < len(hit):
            if hit[k]:
                e = k
                while e + 1 < len(hit) and hit[e + 1]:
                    e += 1
                if e - k + 1 >= 3:
                    fig.add_trace(go.Scatter(x=list(x)[k:e + 1], y=[v / div for v in list(y)[k:e + 1]], mode="lines",
                                             line=dict(color=col, width=3, dash=OVERLAP_DASHES[(i - 1) % 5]),
                                             showlegend=False, hoverinfo="skip"))
                k = e + 1
            else:
                k += 1


def _goal_line(go, x1, y, name, width=2, dash="dash"):
    """Flat goal line; its name appears in the legend."""
    return go.Scatter(x=[0, x1], y=[y, y], name=name, mode="lines",
                      line=dict(color=GOAL_COLOR, width=width, dash=dash), hoverinfo="skip")


def fig_projection(go, df, view, p):
    if view in ("Nominal", "Both"):
        ymax = max(df.nominal.max(), df.goal_nominal.max())
    else:
        ymax = max(df.real.max(), p.goal)
    div, unit = axis_scale(ymax)
    fig = go.Figure()
    if view == "Real":
        fig.add_trace(_line(go, df.year, df.real, "Real wealth (today's Rs)", SERIES_COLORS[1], div))
        fig.add_trace(_line(go, df.year, df.goal_real, "Goal (today's Rs)", GOAL_COLOR, div, dash="dash"))
    elif view == "Nominal":
        fig.add_trace(_line(go, df.year, df.nominal, "Nominal wealth", SERIES_COLORS[0], div))
        fig.add_trace(_line(go, df.year, df.goal_nominal, "Goal (future Rs)", GOAL_COLOR, div, dash="dash"))
    else:
        fig.add_trace(_line(go, df.year, df.nominal, "Nominal wealth", SERIES_COLORS[0], div))
        fig.add_trace(_line(go, df.year, df.real, "Real wealth (today's Rs)", SERIES_COLORS[1], div))
        fig.add_trace(_line(go, df.year, df.goal_nominal, "Goal (future Rs)", GOAL_COLOR, div, dash="dot"))
        fig.add_trace(_line(go, df.year, df.goal_real, "Goal (today's Rs)", GOAL_COLOR, div, dash="dash"))
    return _layout(go, fig, "Projected wealth against goal", unit, "Years from now", legend=True)


def fig_break_even(go, p, be, max_pct):
    p = anchor(p)
    xs = np.arange(0, max_pct + 0.01, 0.5)
    ys = [outcome(replace(p, inflation=x / 100)).wealth_real for x in xs]
    div, unit = axis_scale(max(max(ys), p.goal))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(xs), y=[v / div for v in ys], name="Real wealth (today's Rs)", mode="lines",
                             line=dict(color=SERIES_COLORS[1], width=3),
                             customdata=[fmt_rs(v) for v in ys],
                             hovertemplate="Inflation %{x}%: %{customdata}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0, max_pct], y=[p.goal / div] * 2, name="Goal (today's Rs)", mode="lines",
                             line=dict(color=GOAL_COLOR, width=2.5, dash="dash"), hoverinfo="skip"))
    ytop = max(max(ys), p.goal) / div
    fig.add_trace(go.Scatter(x=[p.inflation * 100] * 2, y=[0, ytop], name="Assumed inflation", mode="lines",
                             line=dict(color=SERIES_COLORS[0], width=2.5, dash="dot"), hoverinfo="skip"))
    if be.status == "ok" and 0 <= be.value * 100 <= max_pct:
        fig.add_trace(go.Scatter(x=[be.value * 100], y=[p.goal / div], name=f"Break-even {be.value:.2%}", mode="markers+text",
                                 marker=dict(size=15, color=SERIES_COLORS[1], line=dict(color=BG_COLOR, width=2)),
                                 text=[f"{be.value:.2%}"], textposition="top right", textfont=dict(size=15, color=TEXT_COLOR),
                                 hoverinfo="skip"))
    return _layout(go, fig, "Break-even inflation", unit, "Annual inflation (%)", legend=True)


def fig_tornado(go, tdf):
    d = tdf.iloc[::-1]
    div, unit = axis_scale(max(d.low_input_delta.abs().max(), d.high_input_delta.abs().max()) * 2)
    labels = [f"{r.input} ({r.shock})" for r in d.itertuples()]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=labels, x=[v / div for v in d.low_input_delta], orientation="h", name="Input decreased",
                         marker=dict(color=SERIES_COLORS[3]), customdata=[fmt_rs(v) for v in d.low_input_delta],
                         hovertemplate="%{y}<br>%{customdata}<extra>Input decreased</extra>"))
    fig.add_trace(go.Bar(y=labels, x=[v / div for v in d.high_input_delta], orientation="h", name="Input increased",
                         marker=dict(color=SERIES_COLORS[0]), customdata=[fmt_rs(v) for v in d.high_input_delta],
                         hovertemplate="%{y}<br>%{customdata}<extra>Input increased</extra>"))
    fig.update_layout(barmode="overlay")
    _layout(go, fig, "Sensitivity of final wealth", None, f"Change in real wealth ({unit})", height=500, legend=True)
    return fig


def fig_heatmap(go, p, grid):
    infl, ret, z = grid
    zn = normalize_signed(z)       # each side uses its own full colour range
    labels = [[("short " if v > 0 else "surplus ") + fmt_rs(abs(v)) for v in row] for row in z]
    fig = go.Figure()
    fig.add_trace(go.Heatmap(z=zn.tolist(), x=infl.tolist(), y=ret.tolist(), zmin=-1, zmax=1,
                             colorscale=[[0, SURPLUS_COLOR], [0.5, NEUTRAL_COLOR], [1, SHORT_COLOR]],
                             customdata=labels,
                             colorbar=dict(title=dict(text="Gap", font=dict(size=15)), tickfont=dict(size=14), tickvals=[-1, 0, 1],
                                           ticktext=["largest surplus", "break-even", "largest shortfall"]),
                             hovertemplate="Inflation %{x}%, return %{y}%<br>%{customdata}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[p.inflation * 100], y=[p.ret * 100], mode="markers", name="This plan",
                             marker=dict(size=15, color=TEXT_COLOR, line=dict(color=BG_COLOR, width=2.5)),
                             hovertemplate="This plan<extra></extra>"))
    return _layout(go, fig, "Savings gap by inflation and return",
                   "Expected return (%)", "Annual inflation (%)", height=500)


def fig_fixes(go, fixes):
    ok = [f for f in fixes if f["feasible"]][::-1]
    div, unit = axis_scale(max(f["pv_cost"] for f in ok))
    fig = go.Figure(go.Bar(y=[f["label"] for f in ok], x=[f["pv_cost"] / div for f in ok], orientation="h",
                           marker=dict(color=SERIES_COLORS[0]),
                           text=[fmt_rs(f["pv_cost"]) for f in ok], textposition="outside", cliponaxis=False,
                           textfont=dict(size=15, color=TEXT_COLOR),
                           customdata=[fmt_rs(f["pv_cost"]) for f in ok],
                           hovertemplate="%{y}<br>Extra cost: %{customdata}<extra></extra>"))
    _layout(go, fig, "Cost of each fix", None, f"Present value of extra contributions ({unit})", height=320)
    fig.update_xaxes(range=[0, max(f["pv_cost"] for f in ok) / div * 1.25])
    return fig


def fig_scenarios(go, items):
    """items: [(name, Params)], live plan first. Solid lines, own colour and marker shape each, legend on top."""
    fig = go.Figure()
    dfs = [(n, yearly_series(sp), sp) for n, sp in items]
    ymax = max(max(d.real.max(), sp.goal) for _, d, sp in dfs)
    div, unit = axis_scale(ymax)
    _add_series(go, fig, [(name, d.year, d.real, SCENARIO_COLORS[i % 6], SCENARIO_SYMBOLS[i % 6])
                          for i, (name, d, sp) in enumerate(dfs)], div)
    gmax = max(d.year.max() for _, d, _ in dfs)
    fig.add_trace(_goal_line(go, gmax, dfs[0][2].goal / div, "Goal (today's Rs)", dash="dot"))
    _layout(go, fig, "", f"Real wealth ({unit})", "Years from now", height=560, legend=True)
    fig.update_layout(hovermode="x unified", yaxis_range=[0, ymax / div * 1.1])
    return fig


def fig_whatif(go, base, alt):
    sb, sa = yearly_series(base), yearly_series(alt)
    div, unit = axis_scale(max(sb.real.max(), sa.real.max(), base.goal))
    fig = go.Figure()
    _add_series(go, fig, [("Plan", sb.year, sb.real, SERIES_COLORS[0], "circle"),
                          ("What-if", sa.year, sa.real, SERIES_COLORS[3], "square")], div)
    gmax = max(sb.year.max(), sa.year.max())
    fig.add_trace(_goal_line(go, gmax, base.goal / div, "Goal (today's Rs)", dash="dot"))
    gy = goal_year(alt)
    if gy is not None and gy <= alt.years:
        fig.add_trace(go.Scatter(x=[gy], y=[alt.goal / div], mode="markers+text", name=f"Goal year {gy}",
                                 marker=dict(size=13, color=SERIES_COLORS[2], line=dict(color=BG_COLOR, width=2)),
                                 text=[f"Year {gy}"], textposition="bottom center", textfont=dict(size=15, color=TEXT_COLOR),
                                 hoverinfo="skip"))
    return _layout(go, fig, "", f"Real wealth ({unit})", "Years from now", height=540, legend=True)


# ----- the app ---------------------------------------------------------------
def fmt_delta(d: float) -> str:
    return ("+" if d >= 0 else "-") + fmt_rs(abs(d))


def whatif_ranges(p: Params) -> dict:
    """Slider ranges for the what-if controls (wide enough that every stress preset fits)."""
    return dict(
        infl=(min(0.0, p.inflation * 100), min(100.0, max(40.0, p.inflation * 100 + 10))),
        ret=(min(0.0, p.ret * 100), min(100.0, max(40.0, p.ret * 100 + 10))),
        contrib=(0.0, float(max(2 * p.contribution, 10000.0))),
        step=(0.0, STEPUP_CAP * 100),
        years=(1, max(40, p.years)),
    )


def _st_version(st) -> tuple:
    import re
    nums = re.findall(r"\d+", str(getattr(st, "__version__", "0")))[:2]
    return tuple(int(n) for n in nums) + (0,) * (2 - len(nums))


def render(st, go):
    st.set_page_config(page_title="Real Rupee", layout="wide", initial_sidebar_state="expanded")
    st.markdown(STYLE_CSS, unsafe_allow_html=True)
    ss = st.session_state
    for k in PERSIST_KEYS:                       # keep widget values while another page is open
        if k in ss:
            ss[k] = ss[k]
    ss.setdefault("scenarios", [])
    ss.setdefault("demo_n", 0)
    ss.setdefault("page", "Your Plan")
    STRETCH = {"width": "stretch"} if _st_version(st) >= (1, 50) else {"use_container_width": True}

    # ----- small helpers ------------------------------------------------------
    def use_demo():
        ss["demo_n"] = 0
        ss["scenarios"] = []
        for k, v in DEMO.items():
            ss[k] = v

    def refresh_demo():
        ss["demo_n"] += 1
        ss["scenarios"] = []
        for k, v in random_demo(np.random.default_rng(1000 + ss["demo_n"])).items():
            ss[k] = v

    def go_page(name):
        ss["page"] = name

    def tips(lst):
        for t in lst:
            st.caption("Note: " + t)

    def cols(spec):
        """Columns whose widgets line up on their bottom edge."""
        try:
            return st.columns(spec, vertical_alignment="bottom")
        except TypeError:
            return st.columns(spec)

    def seg(label, options, key, default=None, help=None, hide_label=False):
        """Segmented control (falls back to a horizontal radio on older Streamlit)."""
        vis = "collapsed" if hide_label else "visible"
        if hasattr(st, "segmented_control"):
            if default is not None:
                ss.setdefault(key, default)
            return st.segmented_control(label, options, selection_mode="single", key=key, help=help, label_visibility=vis)
        idx = None if (default is None or key in ss) else options.index(default)
        return st.radio(label, options, index=idx, horizontal=True, key=key, help=help, label_visibility=vis)

    def chart(fig):
        st.plotly_chart(fig, config=PLOT_CONFIG, **STRETCH)

    def table(df):
        st.dataframe(df, hide_index=True, **STRETCH)

    def status(ok, text):
        """Plain status row: coloured word, then the fact."""
        st.markdown(f":{'green' if ok else 'red'}[**{'On track' if ok else 'Short'}**] · {text}")

    def footnote(text):
        st.caption(text)

    def plan_source():
        _, d = resolve_inflation(ss)
        footnote("Source: author's calculations using Pakistan Bureau of Statistics CPI data. "
                 f"Inflation assumption: {d or 'not set'}.")

    def add_scenario(name, params):
        if len(ss["scenarios"]) >= MAX_SCENARIOS:
            st.caption(f"Scenario limit reached ({MAX_SCENARIOS}). Remove one on the Dashboard.")
            return False
        nm = (name or "").strip() or f"Scenario {len(ss['scenarios']) + 1}"
        if nm in [s["name"] for s in ss["scenarios"]] + [LIVE_NAME]:
            nm = f"{nm} ({len(ss['scenarios']) + 1})"
        ss["scenarios"].append(dict(name=nm, p=params))
        return True

    # ----- Analysis page ------------------------------------------------------
    def analysis(p, o):
        st.subheader("Status")
        with st.container(border=True):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Nominal wealth", fmt_rs(o.wealth))
            vs_goal = -o.gap_real
            m2.metric("Real wealth (today's Rs)", fmt_rs(o.wealth_real),
                      delta=f"{fmt_delta(vs_goal)} vs goal" if abs(vs_goal) >= 1 else None,
                      help="Nominal wealth divided by (1 + inflation)^years. The arrow compares it with the goal.")
            m3.metric("Goal (today's Rs)", fmt_rs(p.goal))
            m4.metric("Surplus" if o.gap_real <= 0 else "Shortfall", fmt_rs(abs(o.gap_real)), help="In today's rupees.")
        if o.on_track:
            status(True, f"{fmt_rs(-o.gap_real)} above the goal in today's rupees.")
        else:
            status(False, f"{fmt_rs(o.gap_real)} below the goal in today's rupees ({fmt_rs(o.gap_nominal)} in future rupees).")
        gy = goal_year(p)
        if gy is None:
            st.caption(f"Goal year: not reached within {plural(MAX_YEARS, 'year')}.")
        elif gy < p.years:
            st.caption(f"Goal year: {gy} ({plural(p.years - gy, 'year')} before the horizon).")
        elif gy == p.years:
            st.caption(f"Goal year: {gy} (at the horizon).")
        else:
            st.caption(f"Goal year: {gy} ({plural(gy - p.years, 'year')} after the horizon).")

        st.divider()
        st.subheader("Projection")
        seg("View", VIEWS, "view3", default="Real")
        view = ss.get("view3") or "Real"
        series = yearly_series(p)
        chart(fig_projection(go, series, view, p))
        with st.expander("Data table"):
            t = series.copy()
            for c in ("nominal", "real", "goal_nominal", "goal_real", "paid_in"):
                t[c] = t[c].map(fmt_rs)
            table(t.rename(columns={"year": "Year", "nominal": "Nominal wealth", "real": "Real wealth (today's Rs)",
                                    "goal_nominal": "Goal (future Rs)", "goal_real": "Goal (today's Rs)", "paid_in": "Paid in"}))
        tips(get_tips(3, p, o, {}))

        st.divider()
        st.subheader("Break-even")
        be = break_even_inflation(p)
        if be.status == "ok":
            st.metric("Break-even inflation", f"{be.value:.2%}",
                      delta=f"{(be.value - p.inflation) * 100:+.2f} pts vs assumed {p.inflation:.2%}", delta_color="normal",
                      help="Inflation rate at which the plan exactly reaches the goal.")
        elif be.status == "fails_at_zero":
            status(False, "The plan misses the goal even at zero inflation.")
        else:
            status(True, "The plan reaches the goal even at 100% inflation.")
        ss.setdefault("stress_max", 30)
        max_pct = st.slider("Highest inflation shown (%)", 10, 60, step=5, key="stress_max")
        chart(fig_break_even(go, p, be, max_pct))
        tips(get_tips(4, p, o, dict(break_even=be)))

        st.divider()
        st.subheader("Fixes")
        rf = ranked_fixes(p)
        if rf["on_track"]:
            status(True, "No fix required. The Dashboard shows the inflation margin.")
        else:
            feas = [f for f in rf["fixes"] if f["feasible"]]
            if feas:
                chart(fig_fixes(go, rf["fixes"]))
            t5 = pd.DataFrame([dict(Rank=(str(i + 1) if f["feasible"] else "-"), Fix=f["label"], Change=f["detail"],
                                    Cost=(fmt_rs(f["pv_cost"]) if f["feasible"] else "not feasible")) for i, f in enumerate(rf["fixes"])])
            table(t5)
            alt = rf["alternatives"]
            with st.container(border=True):
                a1, a2 = st.columns(2)
                if alt["return_needed"].status == "ok":
                    a1.metric("Required return", f"{alt['return_needed'].value:.1%} a year",
                              help="Not ranked: it carries more risk, not a rupee cost.")
                else:
                    a1.metric("Required return", "not realistic")
                a2.metric("Achievable goal (today's Rs)", fmt_rs(alt["goal_achievable"]),
                          help="Goal the current plan delivers, in today's rupees.")
            if feas:
                labels = {f["label"]: f for f in feas}
                pick = st.selectbox("Fix to save", list(labels))
                if st.button("Save fix as scenario"):
                    f = labels[pick]
                    newp = {"contribution": lambda: replace(p, contribution=f["value"]),
                            "step_up": lambda: replace(p, step_up=f["value"]),
                            "years": lambda: replace(p, years=int(f["value"]))}[f["key"]]()
                    if add_scenario(f["label"], newp):
                        st.caption("Saved. Compare it on the Dashboard.")
        tips(get_tips(5, p, o, dict(fixes=rf["fixes"])))
        st.divider()
        plan_source()

    # ----- Dashboard page -----------------------------------------------------
    def dashboard(p, o):
        def set_wi(sp, base):
            rg = whatif_ranges(base)
            clamp = lambda v, lohi: min(max(v, lohi[0]), lohi[1])
            ss["wi_infl"] = round(float(clamp(sp.inflation * 100, rg["infl"])), 4)
            ss["wi_ret"] = round(float(clamp(sp.ret * 100, rg["ret"])), 4)
            ss["wi_contrib"] = round(float(clamp(sp.contribution, rg["contrib"])), 2)
            ss["wi_step"] = round(float(clamp(sp.step_up * 100, rg["step"])), 4)
            ss["wi_years"] = int(clamp(sp.years, rg["years"]))
            # exact values behind the rounded slider positions: an untouched slider must reproduce the plan exactly
            ss["wi_exact"] = dict(infl=clamp(sp.inflation * 100, rg["infl"]) / 100, ret=clamp(sp.ret * 100, rg["ret"]) / 100,
                                  contrib=float(clamp(sp.contribution, rg["contrib"])), step=clamp(sp.step_up * 100, rg["step"]) / 100,
                                  years=int(clamp(sp.years, rg["years"])))
            ss["wi_rounded"] = dict(infl=ss["wi_infl"], ret=ss["wi_ret"], contrib=ss["wi_contrib"], step=ss["wi_step"], years=ss["wi_years"])

        def stress_cb(name):
            set_wi(apply_stress(p, name), p)

        sig = (p.savings, p.contribution, p.step_up, p.years, p.goal, p.ret, p.inflation, p.timing_start, p.passthrough)
        if ss.get("wi_sig") != sig or "wi_infl" not in ss or "wi_exact" not in ss:
            set_wi(p, p)
            ss["wi_sig"] = sig

        st.subheader("What-if explorer")
        st.caption("Starts from the plan inputs. Changes here do not alter the plan.")
        rg = whatif_ranges(p)
        ex, rd = ss["wi_exact"], ss["wi_rounded"]
        same = lambda k: ss["wi_" + k] == rd[k]           # slider not moved since it was set
        wp = replace(p, inflation=ex["infl"] if same("infl") else ss["wi_infl"] / 100,
                     ret=ex["ret"] if same("ret") else ss["wi_ret"] / 100,
                     contribution=ex["contrib"] if same("contrib") else float(ss["wi_contrib"]),
                     step_up=ex["step"] if same("step") else ss["wi_step"] / 100,
                     years=ex["years"] if same("years") else int(ss["wi_years"]))
        wp_errs = validate(wp)
        wp_ok = not wp_errs
        if not wp_ok:
            for e in wp_errs:
                st.error(e)
        else:
            c = compare_plans(p, wp)
            oa = c["outcome_alt"]
            with st.container(border=True):
                k1, k2, k3, k4 = st.columns(4)
                dw, dg = c["wealth_real_delta"], c["gap_delta"]
                k1.metric("Real wealth (today's Rs)", fmt_rs(oa.wealth_real),
                          delta=fmt_delta(dw) if abs(dw) >= 1 else None, help="The arrow shows the change against the plan.")
                k2.metric("Surplus" if oa.gap_real <= 0 else "Shortfall", fmt_rs(abs(oa.gap_real)),
                          delta=fmt_delta(dg) if abs(dg) >= 1 else None, delta_color="inverse",
                          help="Change in the gap against the plan; a falling gap is better.")
                bb, ba = c["break_even_base"], c["break_even_alt"]
                if ba.status == "ok":
                    bval = f"{ba.value:.2%}"
                    bdel = f"{(ba.value - bb.value) * 100:+.2f} pts" if (bb.status == "ok" and abs(ba.value - bb.value) > 1e-9) else None
                else:
                    bval, bdel = {"fails_at_zero": "fails at 0%", "robust": "above 100%"}[ba.status], None
                k3.metric("Break-even inflation", bval, delta=bdel, help="Inflation at which the what-if exactly reaches the goal.")
                gya, gyb = goal_year(wp), goal_year(p)
                gdel = f"{gya - gyb:+d} yr" if (gya is not None and gyb is not None and gya != gyb) else None
                k4.metric("Goal year", f"{gya}" if gya else f"not in {MAX_YEARS}", delta=gdel, delta_color="inverse",
                          help="First year real wealth reaches the goal. Change is against the plan.")
            if c["flipped"] and oa.on_track:
                status(True, "The what-if reaches the goal. The plan does not.")
            elif c["flipped"]:
                status(False, "The what-if misses the goal. The plan reaches it.")
            elif oa.on_track:
                status(True, f"What-if: {fmt_rs(-oa.gap_real)} above the goal in today's rupees.")
            else:
                status(False, f"What-if: {fmt_rs(oa.gap_real)} below the goal in today's rupees.")
            chart(fig_whatif(go, p, wp))

        with st.container(border=True):
            st.markdown("**What-if controls**")
            q = cols(5)
            q[0].slider("Inflation (% a year)", rg["infl"][0], rg["infl"][1], step=0.25, key="wi_infl", format="%.2f")
            q[1].slider("Expected return (% a year)", rg["ret"][0], rg["ret"][1], step=0.25, key="wi_ret", format="%.2f")
            q[2].slider("Monthly contribution (Rs)", rg["contrib"][0], rg["contrib"][1], step=1000.0, key="wi_contrib", format="%.0f")
            q[3].slider("Yearly increase (%)", rg["step"][0], rg["step"][1], step=0.5, key="wi_step", format="%.1f")
            q[4].slider("Time horizon (years)", rg["years"][0], rg["years"][1], step=1, key="wi_years")
            st.markdown("**Stress presets**")
            b = cols(5)
            for i, name in enumerate(STRESS_PRESETS):
                b[i].button(name, on_click=stress_cb, args=(name,), key=f"stress_{i}", **STRETCH)
            b[4].button("Reset to plan", on_click=set_wi, args=(p, p), key="wi_reset", **STRETCH)
            if wp_ok:
                n1, n2 = cols([4, 1])
                wname = n1.text_input("Scenario name", value="What-if", key="wi_name")
                if n2.button("Save as scenario", key="wi_save", **STRETCH):
                    if add_scenario(wname, wp):
                        st.caption("Saved to scenario comparison.")

        # ----- sensitivity of the what-if plan -------------------------------
        st.divider()
        st.subheader("Sensitivity analysis")
        st.caption("Follows the what-if controls.")
        ap = wp if wp_ok else p
        sl, sr = st.columns(2)
        with sl:
            chart(fig_tornado(go, tornado(ap)))
            st.caption("Bars show the change in final wealth when one input is lowered or raised. Longest bar: largest effect.")
        with sr:
            chart(fig_heatmap(go, ap, gap_grid(ap)))
            st.caption("Red: shortfall. Green: surplus. Colour scale is relative to the largest value on each side. "
                       "Dot: this plan.")
        with st.expander("Sensitivity table"):
            s2 = sensitivities(ap)
            s2["effect"] = s2["effect"].map(fmt_rs)
            table(s2.rename(columns={"input": "Input", "change": "If it rises by", "effect": "Change in real wealth (today's Rs)"}))

        # ----- compare scenarios ---------------------------------------------
        st.divider()
        st.subheader("Scenario comparison")
        s1, s2c = cols([4, 1])
        scen = ss["scenarios"]
        name = s1.text_input("Name for the current plan", value=f"Scenario {len(scen) + 1}", key=f"sc_name_{len(scen)}")
        if s2c.button("Save plan", key="sc_save", **STRETCH):
            if add_scenario(name, p):
                st.rerun()
        items = [(LIVE_NAME, p)] + [(sc["name"], sc["p"]) for sc in scen]
        chart(fig_scenarios(go, items))
        rows = []
        for i, (nm, sp) in enumerate(items):
            so = outcome(sp)
            sbe = break_even_inflation(sp)
            rows.append({"Scenario": nm + (" (live)" if i == 0 else " (saved)"),
                         "Assumptions": f"{fmt_rs(sp.contribution)}/mo, +{sp.step_up:.0%}/yr, {sp.years} yrs, "
                                        f"return {sp.ret:.1%}, inflation {sp.inflation:.2%}",
                         "Real wealth (today's Rs)": fmt_rs(so.wealth_real),
                         "Gap": ("surplus " if so.gap_real <= 0 else "short ") + fmt_rs(abs(so.gap_real)),
                         "Status": "On track" if so.on_track else "Short",
                         "Break-even inflation": f"{sbe.value:.2%}" if sbe.status == "ok" else sbe.status.replace("_", " ")})
        table(pd.DataFrame(rows))
        if scen:
            rm = cols(len(scen))
            for i, sc in enumerate(scen):
                short = sc["name"] if len(sc["name"]) <= 16 else sc["name"][:15] + "…"
                if rm[i].button(f"Remove {short}", key=f"del_{i}", **STRETCH):
                    ss["scenarios"].pop(i)
                    st.rerun()
        st.divider()
        footnote("Source: author's calculations. Your plan is live and follows the Your Plan inputs; saved scenarios keep the "
                 "assumptions they were saved with.")

    # ----- sidebar -------------------------------------------------------------
    page = ss["page"]
    with st.sidebar:
        st.markdown('<div class="rr-brand">Real Rupee</div>', unsafe_allow_html=True)
        for group, pages in NAV.items():
            st.markdown(f"##### {group}")
            for name in pages:
                st.button(name, key=f"nav_{name}", type="primary" if page == name else "secondary",
                          on_click=go_page, args=(name,), **STRETCH)
        st.markdown('<div class="rr-foot">Inflation-adjusted savings planner, Pakistan</div>', unsafe_allow_html=True)

    p, missing = build_params(ss)
    ready, o = False, None
    if p is not None:
        errs = validate(p)
        ready = not errs
        if ready:
            o = outcome(p)

    # ----- pages -----------------------------------------------------------------
    if page == "Your Plan":
        h1, h2, h3 = st.columns([6, 1.4, 1.4])
        with h1:
            st.title("Your Plan")
        with h2:
            st.button("Use Demo Data", on_click=use_demo, help="Fills the inputs with a sample household.", **STRETCH)
        with h3:
            st.button("Refresh Demo", on_click=refresh_demo, help="Replaces the inputs with a different sample household.", **STRETCH)

        with st.container(border=True):
            st.subheader("Financial Details")
            c1, c2, c3 = st.columns(3)
            with c1:
                st.number_input("Current Savings (Rs)", min_value=0.0, value=None, step=10000.0, format="%.0f", key="in_savings",
                                help="Savings held today. Enter 0 if starting from nothing.")
                st.number_input("Monthly Contribution (Rs)", min_value=0.0, value=None, step=1000.0, format="%.0f", key="in_contrib")
            with c2:
                st.number_input("Time Horizon (Years)", min_value=1, max_value=MAX_YEARS, value=None, step=1, key="in_years")
                st.number_input("Yearly Increase (%)", min_value=0.0, max_value=STEPUP_CAP * 100, value=None,
                                step=0.5, format="%.1f", key="in_stepup",
                                help="Annual percentage increase in the monthly contribution.")
            with c3:
                st.number_input("Goal (Today's Rs)", min_value=0.0, value=None, step=100000.0, format="%.0f", key="in_goal",
                                help="Cost of the goal at today's prices. The model adjusts it for inflation.")
                st.number_input("Expected Return (% p.a.)", min_value=-50.0, max_value=100.0, value=None, step=0.5,
                                format="%.1f", key="in_return", help="Nominal return on savings, before inflation.")

            st.divider()
            st.markdown("**Inflation Assumption**")
            seg("Inflation assumption", PRESETS, "preset", hide_label=True,
                help="Latest month and monthly figures are year-on-year. FY27 so far is a four-month average. Other averages are fiscal-year (Jul-Jun) geometric means.")
            if ss.get("preset") == "Pick a month":
                st.selectbox("Month", MONTH_NAMES, key="preset_month")
            if ss.get("preset") == "Custom":
                st.number_input("Inflation (% a year)", min_value=-5.0, max_value=100.0, value=None, step=0.5, format="%.2f", key="in_custom")
            infl, infl_desc = resolve_inflation(ss)
            if infl is not None:
                st.caption(f"Inflation used: **{infl:.2%}** ({infl_desc}).")
            with st.expander("Advanced Options"):
                seg("Contribution timing", ["End of month", "Start of month"], "adv_timing", default="End of month")
                seg("Return quoted as", ["Effective annual", "Nominal, compounded monthly"], "adv_conv", default="Effective annual",
                    help="Banks often quote a nominal annual rate paid monthly; this converts it to an effective annual rate.")
                ss.setdefault("adv_beta", 0.0)
                st.slider("Return pass-through", 0.0, 1.0, step=0.05, key="adv_beta",
                          help="0: fixed nominal return. 1: return rises one-for-one with inflation. Assumption, not a forecast.")

        # Rebuild after widgets have updated session state.
        p, missing = build_params(ss)
        if p is None:
            st.caption("Missing inputs: " + ", ".join(missing) + ".")
        else:
            errs = validate(p)
            for e in errs:
                st.error(e)
            if not errs:
                tips(get_tips(1, p, outcome(p), dict(preset=ss.get("preset") or "")))
        footnote(DATA_NOTE)

    elif page == "Analysis":
        st.title("Analysis")
        if not ready:
            st.caption("Complete the Your Plan inputs to view the analysis.")
        else:
            analysis(p, o)

    elif page == "Dashboard":
        st.title("Dashboard")
        if not ready:
            st.caption("Complete the Your Plan inputs to view the dashboard.")
        else:
            dashboard(p, o)

    elif page == "Inflation Data":
        st.title("Inflation Data")
        st.markdown("##### Fiscal-year average CPI inflation")
        table(pd.DataFrame([{"Fiscal year": k, "Average CPI inflation (%)": f"{v:.2f}"} for k, v in FY_INFLATION.items()]))
        st.markdown("##### Summary")
        table(pd.DataFrame([
            {"Measure": "5-year geometric average (FY22-FY26)", "Inflation (%)": f"{fy_average(5):.2f}"},
            {"Measure": "7-year geometric average (FY20-FY26)", "Inflation (%)": f"{fy_average(7):.2f}"},
            {"Measure": FY27_YTD[1], "Inflation (%)": f"{FY27_YTD[0]:.2f}"}]))
        st.markdown("##### Monthly year-on-year CPI inflation")
        table(pd.DataFrame([{"Month": m, "Year-on-year CPI inflation (%)": f"{v:.2f}"} for m, v in MONTHLY_YOY]))
        footnote(DATA_NOTE)

    elif page == "Mathematical Model":
        st.title("Mathematical Model")
        st.caption("All rates are effective annual.")
        st.markdown("##### Monthly rate")
        st.latex(r"i=(1+r)^{1/12}-1")
        st.markdown("##### Wealth at horizon (savings growth and contributions rising by g each year)")
        st.latex(r"W = S_0(1+r)^T + C\,\frac{r}{i}\,\frac{(1+r)^T-(1+g)^T}{r-g}")
        st.markdown("##### Real value (discount function)")
        st.latex(r"W_{real}=\frac{W}{(1+\pi)^T}")
        st.markdown("##### Real return (Fisher)")
        st.latex(r"1+r_{real}=\frac{1+r}{1+\pi}")
        st.markdown("##### Goal in future rupees")
        st.latex(r"G_{future}=G\,(1+\pi)^T")
        st.markdown("##### Savings gap (real)")
        st.latex(r"\text{gap}=G-W_{real}")
        st.markdown("##### Break-even inflation (fixed return)")
        st.latex(r"\pi^{*}=\left(\frac{W}{G}\right)^{1/T}-1")
        st.markdown("##### Return pass-through")
        st.latex(r"r(\pi)=(1+r_0)\left(\frac{1+\pi}{1+\pi_0}\right)^{\beta}-1")
        st.markdown("##### Required contribution (W is linear in C)")
        st.latex(r"C^{*}=\frac{G(1+\pi)^T-S_0(1+r)^T}{\dfrac{r}{i}\cdot\dfrac{(1+r)^T-(1+g)^T}{r-g}}")
        st.markdown("##### Sensitivity (central difference)")
        st.latex(r"\frac{\partial W}{\partial x}\approx\frac{W(x+h)-W(x-h)}{2h}")
        st.markdown("##### Numerical methods")
        table(pd.DataFrame([
            {"Quantity": "Break-even inflation with return pass-through", "Method": "Brent's method"},
            {"Quantity": "Required yearly increase", "Method": "Brent's method"},
            {"Quantity": "Required return", "Method": "Brent's method"},
            {"Quantity": "Sensitivities", "Method": "Central finite differences"}]))
        st.caption("Verification: python wealth_planner.py --test")


def _in_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return False


if __name__ == "__main__":
    if "--test" in sys.argv:
        sys.exit(run_tests())
    if _in_streamlit():
        import streamlit as _st
        import plotly.graph_objects as _go
        render(_st, _go)
    else:
        print("Run the dashboard with:  streamlit run wealth_planner.py\n"
              "Run the self-tests with: python wealth_planner.py --test")
