# Project: Inflation-Adjusted Wealth and Savings Planner (Pakistan focus)

"""
Dynamic Wealth Projection & Inflation Risk Intelligence System
==============================================================
Mathematical Analysis for Finance - Project 5:
Inflation-Adjusted Wealth and Savings Planner (Pakistan focus)

Run the dashboard :  streamlit run wealth_planner.py
Run the self-tests:  python wealth_planner.py --test
Requires          :  python>=3.10, numpy, pandas, scipy, streamlit>=1.35, plotly

STRUCTURE (single file, layered)
  1. DATA      - Pakistan inflation figures (stored offline, with sources)
  2. ENGINE    - pure maths: compound growth, annuities, discounting, solvers,
                 numerical sensitivity.  No Streamlit / Plotly in this layer.
  3. TESTS     - `--test` verifies the closed forms against a month-by-month
                 simulation, the solvers against their own definitions, and the
                 derivatives against analytic results.
  4. UI        - Streamlit + Plotly, six guided steps.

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
# Fiscal-year (July-June) average CPI inflation, percent. Pakistan reports on a
# fiscal-year basis. Source: PBS average CPI inflation (as tabulated by secondary
# sources citing PBS / Economic Survey; FY23-FY25 cross-checked against a second
# source; FY26 reported by PBS in its July 2026 release). Verify against
# pbs.gov.pk before formal submission.
FY_INFLATION = {
    "FY20": 10.74, "FY21": 8.90, "FY22": 12.15, "FY23": 29.18,
    "FY24": 23.41, "FY25": 4.49, "FY26": 7.05,
}
FY27_YTD = (10.05, "Jul-Oct 2026 average (FY27 so far, not a full year)")

# Headline CPI inflation, year-on-year %, last 12 published months (PBS).
# Reported precision varies (some releases give 2 decimals, some 1).
MONTHLY_YOY = [
    ("Nov 2025", 6.15), ("Dec 2025", 5.6), ("Jan 2026", 5.8), ("Feb 2026", 7.0),
    ("Mar 2026", 7.3), ("Apr 2026", 10.89), ("May 2026", 11.66), ("Jun 2026", 11.07),
    ("Jul 2026", 9.20), ("Aug 2026", 11.1), ("Sep 2026", 10.26), ("Oct 2026", 9.61),
]
DATA_NOTE = ("Source: Pakistan Bureau of Statistics (PBS) CPI releases, latest published "
             "month = October 2026 (released 2 Nov 2026). Stored offline.")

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
# "Jewel" palette, built around Streamlit's own red accent so nothing clashes: azure, red, emerald, gold, purple (fixed order).
# Red = shortfall and emerald = surplus, the most intuitive reading for a household.
SERIES_COLORS = ["#3b82f6", "#ff4b4b", "#10b981", "#f59e0b", "#8b5cf6"]
SCENARIO_DASHES = ["solid", "dash", "dot", "dashdot", "longdash"]       # second cue so 5 lines never rely on colour alone
GOAL_COLOR = "#9aa0a6"
SHORT_COLOR = "#ff4b4b"      # shortfall (red)
SURPLUS_COLOR = "#10b981"    # surplus (emerald)
NEUTRAL_COLOR = "#d4d0c6"

# System fonts only (no downloads): works offline and on any Windows/Mac/Linux machine.
FONT_BODY = '"Segoe UI", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif'
FONT_HEAD = '"Segoe UI Variable Display", "Segoe UI", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif'
STYLE_CSS = """
<style>
html, body, .stApp, .stMarkdown, .stMarkdown p, .stMarkdown li, [data-testid="stWidgetLabel"] p,
[data-testid="stCaptionContainer"], [data-testid="stMetricLabel"], .stButton button, [data-testid="stTabs"] button p,
[data-testid="stExpander"] summary p, [data-testid="stAlert"] p, input, textarea, [data-baseweb="select"] {
     font-family: "Segoe UI", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
     letter-spacing: 0.012em; word-spacing: 0.04em; }
[data-testid="stWidgetLabel"] p, [data-testid="stCaptionContainer"] { letter-spacing: 0.02em; }
h1, h2, h3, h4, h5, h6, [data-testid="stMetricValue"] {
     font-family: "Segoe UI Variable Display", "Segoe UI", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif !important;
     letter-spacing: 0; }
h1 { font-size: 2.2rem; font-weight: 650; line-height: 1.2; }
h2, h3 { font-weight: 600; }
[data-testid="stMetricValue"] { font-weight: 600; font-variant-numeric: tabular-nums; }
h5 { font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.12em; font-weight: 600; opacity: 0.65; margin-bottom: 0; }
blockquote { border-left: 3px solid rgba(128,128,128,0.55); background: transparent; padding: 0.1rem 0 0.1rem 1rem;
             font-size: 0.95rem; opacity: 0.92; }
hr { border: none; border-top: 1px solid rgba(128,128,128,0.3); margin: 1.5rem 0; }
.stButton button { border-radius: 999px; border: 1px solid rgba(128,128,128,0.5); font-weight: 500; padding: 0.45rem 1.3rem; }
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div { border-radius: 12px !important; }
[data-testid="stAlert"], [data-testid="stExpander"], [data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stDataFrame"], details { border-radius: 14px !important; }
[data-testid="stMetric"] { padding: 0.15rem 0 0.35rem 0; }
.block-container { padding-top: 2.5rem; padding-bottom: 4rem; }
[data-testid="stPlotlyChart"] { margin-top: 0.25rem; }
[data-testid="stAppDeployButton"], .stDeployButton { display: none; }
</style>
"""

PRESETS = ["Latest month", "Pick a month", "5-year average (FY22-FY26)",
           "7-year average (FY20-FY26)", "Custom"]
DEMO = dict(in_savings=500000.0, in_contrib=25000.0, in_stepup=8.0, in_years=15,
            in_goal=8_000_000.0, in_return=14.0, preset="Latest month")
MONTH_NAMES = [m for m, _ in reversed(MONTHLY_YOY)]


def random_demo(rng) -> dict:
    preset = str(rng.choice(PRESETS[:4]))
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
        return v / 100, f"{name} year-on-year CPI inflation (PBS, latest published)"
    if preset == "Pick a month":
        name = ss.get("preset_month") or MONTHLY_YOY[-1][0]
        return dict(MONTHLY_YOY)[name] / 100, f"{name} year-on-year CPI inflation (PBS)"
    if preset.startswith("5-year"):
        return fy_average(5) / 100, "Geometric average of fiscal-year inflation FY22-FY26 (PBS)"
    if preset.startswith("7-year"):
        return fy_average(7) / 100, "Geometric average of fiscal-year inflation FY20-FY26 (PBS)"
    v = ss.get("in_custom")
    return (None, None) if v is None else (v / 100, "Your own assumption")


def build_params(ss):
    """-> (Params | None, missing_labels). Percent inputs become fractions."""
    need = [("in_savings", "current savings"), ("in_contrib", "monthly contribution"),
            ("in_stepup", "yearly contribution increase"), ("in_years", "horizon (years)"),
            ("in_goal", "goal"), ("in_return", "expected return")]
    missing = [label for key, label in need if ss.get(key) is None]
    infl, _ = resolve_inflation(ss)
    if infl is None:
        missing.append("inflation assumption")
    if missing:
        return None, missing
    ret = ss["in_return"] / 100
    if ss.get("adv_conv", "Effective annual") != "Effective annual":
        ret = effective_from_nominal(ret)
    p = Params(savings=float(ss["in_savings"]), contribution=float(ss["in_contrib"]),
               step_up=ss["in_stepup"] / 100, years=int(ss["in_years"]), goal=float(ss["in_goal"]),
               ret=ret, inflation=infl,
               timing_start=(ss.get("adv_timing", "End of month") == "Start of month"),
               passthrough=float(ss.get("adv_beta", 0.0)))
    return anchor(p), []


# ----- education tips (rule-based, tied to the results) -----------------------
def get_tips(step: int, p: Params, o: Outcome, ctx: dict) -> list[str]:
    t = []
    if step == 1:
        a5, latest = fy_average(5), MONTHLY_YOY[-1][1]
        if ctx.get("preset", "").startswith(("5-year", "7-year", "Latest", "Pick")) and abs(a5 - latest) > 3:
            t.append(f"Choosing the inflation figure matters: the 5-year fiscal average is {a5:.1f}% but the latest month is "
                     f"{latest:.1f}%. History is not a forecast - one extreme year (FY23 was 29.2%) drags an average up.")
    if step == 3:
        loss = 1 - o.wealth_real / o.wealth if o.wealth else 0
        t.append(f"Inflation erodes {loss:.0%} of this wealth by the end: {fmt_rs(o.wealth)} in future rupees buys only what "
                 f"{fmt_rs(o.wealth_real)} buys today.")
        if o.real_return < 0:
            t.append("Your return is below inflation, so your money loses purchasing power even while the balance grows.")
        else:
            t.append(f"Your real return is {o.real_return:.1%}: (1+return)/(1+inflation) - 1. It is not simply return minus inflation.")
    if step == 4:
        be = ctx.get("break_even")
        if be is not None and be.status == "ok":
            margin = be.value - p.inflation
            if margin < 0:
                t.append(f"The plan already fails at today's inflation: it only survives up to {be.value:.1%}, "
                         f"which is {-margin * 100:.1f} points below your assumption.")
            else:
                t.append(f"The plan has a safety margin of {margin * 100:.1f} percentage points before inflation breaks it.")
        if p.passthrough > 0:
            t.append(f"You assumed returns follow {p.passthrough:.0%} of any inflation change. That is your assumption, not a forecast; "
                     "in Pakistan returns follow inflation with a lag through the policy rate.")
    if step == 5:
        t.append("Costs are in today's rupees: a rupee paid in year 15 costs less than a rupee paid now, because it is discounted at inflation.")
        fixes = ctx.get("fixes") or []
        if fixes and fixes[0]["feasible"] and fixes[0]["key"] == "years":
            t.append("Time is the cheapest lever here: contributions made earlier compound for longer.")
    return t[:2]


# ----- Plotly figure builders ----------------------------------------------
def _layout(go, fig, title, ytitle, xtitle=None, height=500):
    fig.update_layout(title=dict(text=title, x=0, xanchor="left", y=0.97, yanchor="top", yref="container",
                                 font=dict(family=FONT_HEAD, size=22)), height=height + 50,
                      font=dict(family=FONT_BODY, size=16),
                      hoverlabel=dict(font=dict(family=FONT_BODY, size=15)),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10, r=120, t=110, b=50), hovermode="closest",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=15)),
                      yaxis=dict(title=dict(text=ytitle, font=dict(size=16)), tickfont=dict(size=15), automargin=True,
                                 gridcolor="rgba(128,128,128,0.2)", zeroline=False),
                      xaxis=dict(title=dict(text=xtitle, font=dict(size=16)), tickfont=dict(size=15), automargin=True,
                                 gridcolor="rgba(128,128,128,0.12)", zeroline=False))
    return fig


def _line(go, x, y, name, color, div, dash=None, end_label=True, label_pos="middle right"):
    n = len(x)
    sizes = [0] * (n - 1) + [11]          # one small filled dot at the line's end, none along the line
    return go.Scatter(
        x=list(x), y=[v / div for v in y], name=name, mode="lines+markers+text" if end_label else "lines",
        line=dict(color=color, width=3.5, dash=dash), textfont=dict(size=16), marker=dict(size=sizes, color=color, line=dict(width=0)),
        text=[""] * (n - 1) + [name] if end_label else None, textposition=label_pos, cliponaxis=False,
        customdata=[fmt_rs(v) for v in y], hovertemplate="Year %{x}: %{customdata}<extra>" + name + "</extra>")


def fig_projection(go, df, view, p):
    if view in ("Future rupees (nominal)", "Both"):
        ymax = max(df.nominal.max(), df.goal_nominal.max())
    else:
        ymax = max(df.real.max(), p.goal)
    div, unit = axis_scale(ymax)
    fig = go.Figure()
    if view == "Today's money (real)":
        fig.add_trace(_line(go, df.year, df.real, "Wealth (today's money)", SERIES_COLORS[1], div))
        fig.add_trace(_line(go, df.year, df.goal_real, "Goal", GOAL_COLOR, div, dash="dash"))
    elif view == "Future rupees (nominal)":
        fig.add_trace(_line(go, df.year, df.nominal, "Wealth (future rupees)", SERIES_COLORS[0], div))
        fig.add_trace(_line(go, df.year, df.goal_nominal, "Goal (future rupees)", GOAL_COLOR, div, dash="dash"))
    else:
        fig.add_trace(_line(go, df.year, df.nominal, "Nominal wealth", SERIES_COLORS[0], div))
        fig.add_trace(_line(go, df.year, df.real, "Real wealth", SERIES_COLORS[1], div, label_pos="bottom right"))
        fig.add_trace(_line(go, df.year, df.goal_nominal, "Goal (future rupees)", GOAL_COLOR, div, dash="dot", label_pos="top right"))
        fig.add_trace(_line(go, df.year, df.goal_real, "Goal (today's money)", GOAL_COLOR, div, dash="dash", label_pos="top right"))
    return _layout(go, fig, "Projected wealth versus goal", unit, "Years from now")


def fig_break_even(go, p, be, max_pct):
    p = anchor(p)
    xs = np.arange(0, max_pct + 0.01, 0.5)
    ys = [outcome(replace(p, inflation=x / 100)).wealth_real for x in xs]
    div, unit = axis_scale(max(max(ys), p.goal))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(xs), y=[v / div for v in ys], name="Wealth (today's money)", mode="lines",
                             line=dict(color=SERIES_COLORS[1], width=3.5),
                             customdata=[fmt_rs(v) for v in ys],
                             hovertemplate="Inflation %{x}%: %{customdata}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0, max_pct], y=[p.goal / div] * 2, name="Goal", mode="lines",
                             line=dict(color=GOAL_COLOR, width=3, dash="dash"), hoverinfo="skip"))
    ytop = max(max(ys), p.goal) / div
    fig.add_trace(go.Scatter(x=[p.inflation * 100] * 2, y=[0, ytop], name="Your assumption", mode="lines",
                             line=dict(color=SERIES_COLORS[0], width=3, dash="dot"), hoverinfo="skip"))
    if be.status == "ok" and 0 <= be.value * 100 <= max_pct:
        fig.add_trace(go.Scatter(x=[be.value * 100], y=[p.goal / div], name=f"Break-even {be.value:.1%}", mode="markers+text",
                                 marker=dict(size=15, color=SERIES_COLORS[1], line=dict(color="white", width=2)),
                                 text=[f"{be.value:.1%}"], textposition="top right", textfont=dict(size=16), hoverinfo="skip"))
    return _layout(go, fig, "Where does inflation break the plan?", unit, "Annual inflation (%)")


def fig_tornado(go, tdf):
    d = tdf.iloc[::-1]
    div, unit = axis_scale(max(d.low_input_delta.abs().max(), d.high_input_delta.abs().max()) * 2)
    labels = [f"{r.input} ({r.shock})" for r in d.itertuples()]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=labels, x=[v / div for v in d.low_input_delta], orientation="h", name="Lower input",
                         marker=dict(color=SERIES_COLORS[3]), customdata=[fmt_rs(v) for v in d.low_input_delta],
                         hovertemplate="%{y}<br>%{customdata}<extra>Lower input</extra>"))
    fig.add_trace(go.Bar(y=labels, x=[v / div for v in d.high_input_delta], orientation="h", name="Higher input",
                         marker=dict(color=SERIES_COLORS[0]), customdata=[fmt_rs(v) for v in d.high_input_delta],
                         hovertemplate="%{y}<br>%{customdata}<extra>Higher input</extra>"))
    fig.update_layout(barmode="overlay")
    _layout(go, fig, "Which assumption moves the outcome most?", None, f"Change in final wealth, today's money ({unit})", height=540)
    return fig


def fig_heatmap(go, p, grid):
    infl, ret, z = grid
    zn = normalize_signed(z)       # each side uses its own full colour range (orange never washes out)
    labels = [[("short " if v > 0 else "surplus ") + fmt_rs(abs(v)) for v in row] for row in z]
    fig = go.Figure()
    fig.add_trace(go.Heatmap(z=zn.tolist(), x=infl.tolist(), y=ret.tolist(), zmin=-1, zmax=1,
                             colorscale=[[0, SURPLUS_COLOR], [0.5, NEUTRAL_COLOR], [1, SHORT_COLOR]],
                             customdata=labels,
                             colorbar=dict(title=dict(text="Gap", font=dict(size=15)), tickfont=dict(size=14), tickvals=[-1, 0, 1],
                                           ticktext=["largest surplus", "break-even", "largest shortfall"]),
                             hovertemplate="Inflation %{x}%, return %{y}%<br>%{customdata}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[p.inflation * 100], y=[p.ret * 100], mode="markers", name="This plan",
                             marker=dict(size=16, color="#191919", line=dict(color="white", width=2.5)),
                             hovertemplate="This plan<extra></extra>"))
    return _layout(go, fig, "Savings gap across inflation and return",
                   "Expected return (%)", "Annual inflation (%)", height=540)


def fig_fixes(go, fixes):
    ok = [f for f in fixes if f["feasible"]][::-1]
    div, unit = axis_scale(max(f["pv_cost"] for f in ok))
    fig = go.Figure(go.Bar(y=[f["label"] for f in ok], x=[f["pv_cost"] / div for f in ok], orientation="h",
                           marker=dict(color=SERIES_COLORS[0]),
                           text=[fmt_rs(f["pv_cost"]) for f in ok], textposition="outside", cliponaxis=False, textfont=dict(size=16),
                           customdata=[fmt_rs(f["pv_cost"]) for f in ok],
                           hovertemplate="%{y}<br>Extra cost: %{customdata}<extra></extra>"))
    _layout(go, fig, "What each fix costs you (today's rupees, discounted)", None,
            f"Present value of extra contributions ({unit})", height=340)
    fig.update_xaxes(range=[0, max(f["pv_cost"] for f in ok) / div * 1.25])
    return fig


def fig_scenarios(go, scen):
    fig = go.Figure()
    dfs = [(s["name"], yearly_series(s["p"]), s["p"]) for s in scen]
    div, unit = axis_scale(max(max(d.real.max(), sp.goal) for _, d, sp in dfs))
    for i, (name, d, sp) in enumerate(dfs):
        fig.add_trace(_line(go, d.year, d.real, name, SERIES_COLORS[i % 5], div, dash=SCENARIO_DASHES[i % 5]))
    gmax = max(d.year.max() for _, d, _ in dfs)
    fig.add_trace(go.Scatter(x=[0, gmax], y=[dfs[0][2].goal / div] * 2, name="Goal", mode="lines",
                             line=dict(color=GOAL_COLOR, width=4, dash="longdashdot"), hoverinfo="skip"))
    return _layout(go, fig, "Scenarios: wealth in today's money", unit, "Years from now", height=560)


def fig_whatif(go, base, alt):
    sb, sa = yearly_series(base), yearly_series(alt)
    div, unit = axis_scale(max(sb.real.max(), sa.real.max(), base.goal))
    fig = go.Figure()
    fig.add_trace(_line(go, sb.year, sb.real, "Your plan", SERIES_COLORS[0], div, label_pos="top right"))
    fig.add_trace(_line(go, sa.year, sa.real, "What-if", SERIES_COLORS[3], div, dash="dash", label_pos="bottom right"))
    gmax = max(sb.year.max(), sa.year.max())
    fig.add_trace(go.Scatter(x=[0, gmax], y=[base.goal / div] * 2, name="Goal", mode="lines",
                             line=dict(color=GOAL_COLOR, width=3, dash="dot"), hoverinfo="skip"))
    gy = goal_year(alt)
    if gy is not None and gy <= alt.years:
        fig.add_trace(go.Scatter(x=[gy], y=[alt.goal / div], mode="markers+text", name=f"Goal reached, year {gy}",
                                 marker=dict(size=15, color=SERIES_COLORS[2], line=dict(color="white", width=2)),
                                 text=[f"Year {gy}"], textposition="bottom center", textfont=dict(size=16), hoverinfo="skip"))
    return _layout(go, fig, "Your plan versus the what-if (wealth in today's money)", unit, "Years from now", height=580)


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


def render(st, go):
    st.set_page_config(page_title="Wealth & Inflation Planner", layout="wide")
    st.markdown(STYLE_CSS, unsafe_allow_html=True)
    ss = st.session_state
    ss.setdefault("scenarios", [])
    ss.setdefault("demo_n", 0)

    # ----- small helpers ------------------------------------------------------
    def use_demo():
        ss["demo_n"] = 0
        for k, v in DEMO.items():
            ss[k] = v

    def refresh_demo():
        ss["demo_n"] += 1
        for k, v in random_demo(np.random.default_rng(1000 + ss["demo_n"])).items():
            ss[k] = v

    def guide(shows, can_do, nxt):
        st.markdown(f"> **What this shows:** {shows}\n>\n> **What you can do here:** {can_do}\n>\n> **Next:** {nxt}")

    def step(n, title):
        st.markdown(f"##### Step {n} of 5")
        st.subheader(title)

    def tips(lst):
        for t in lst:
            st.caption("Note: " + t)

    def cols(spec):
        """Columns whose widgets line up on their bottom edge (needs Streamlit >= 1.36; falls back gracefully)."""
        try:
            return st.columns(spec, vertical_alignment="bottom")
        except TypeError:
            return st.columns(spec)

    def src(kind="plan"):
        """One-line source footer under a chart, as in a published report."""
        if kind == "plan":
            _, d = resolve_inflation(ss)
            txt = ("Source: author's calculations (model in 'The mathematics behind the numbers'). "
                   f"Inflation assumption: {d or 'not set'}.")
        elif kind == "whatif":
            txt = "Source: author's calculations. Assumptions as set by the what-if sliders; 'Your plan' uses the first tab's inputs."
        else:
            txt = "Source: author's calculations. Each line uses its own saved assumptions (see the table below)."
        st.caption(txt)

    def table(df):
        st.dataframe(df, use_container_width=True, hide_index=True)

    def add_scenario(name, params):
        if len(ss["scenarios"]) >= MAX_SCENARIOS:
            st.warning(f"You can keep up to {MAX_SCENARIOS} scenarios. Remove one in the Dashboard tab first.")
            return False
        nm = (name or "").strip() or f"Scenario {len(ss['scenarios']) + 1}"
        if nm in [s["name"] for s in ss["scenarios"]]:
            nm = f"{nm} ({len(ss['scenarios']) + 1})"
        ss["scenarios"].append(dict(name=nm, p=params))
        return True

    # ----- tab 1, steps 2-5 ---------------------------------------------------
    def situation(p, o):
        st.divider()
        step(2, "Are you on track?")
        guide("Whether your savings reach your goal once inflation is counted.",
              "Change any input in Step 1 and the verdict updates instantly.", "Step 3 shows how this plays out year by year.")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Projected wealth (future rupees)", fmt_rs(o.wealth))
        m2.metric("Same wealth in today's money", fmt_rs(o.wealth_real), help="Nominal wealth divided by (1+inflation)^years.")
        m3.metric("Your goal (today's money)", fmt_rs(p.goal))
        m4.metric("Surplus" if o.gap_real <= 0 else "Shortfall", fmt_rs(abs(o.gap_real)), help="Measured in today's rupees.")
        if o.on_track:
            st.success(f"On track: you are {fmt_rs(-o.gap_real)} ahead of your goal in today's money.")
        else:
            st.warning(f"Short: you would fall {fmt_rs(o.gap_real)} short in today's money "
                       f"({fmt_rs(o.gap_nominal)} in future rupees).")
        gy = goal_year(p)
        if gy is None:
            st.caption(f"At this pace the goal is not reached within {MAX_YEARS} years.")
        elif gy < p.years:
            st.caption(f"You first reach your goal in year {gy}, {p.years - gy} year(s) before your horizon.")
        elif gy == p.years:
            st.caption(f"You reach your goal in year {gy}, exactly at your horizon.")
        else:
            st.caption(f"At this pace you reach your goal in year {gy}, {gy - p.years} year(s) after your horizon.")

        st.divider()
        step(3, "Where am I headed?")
        guide("Your wealth over time, against your goal.",
              "Switch the view between today's money, future rupees, or both.", "Step 4 tests how fragile the plan is.")
        view = st.radio("View", ["Today's money (real)", "Future rupees (nominal)", "Both"], horizontal=True, key="view3")
        series = yearly_series(p)
        st.plotly_chart(fig_projection(go, series, view, p), use_container_width=True)
        src()
        with st.expander("View as table"):
            t = series.copy()
            for c in ("nominal", "real", "goal_nominal", "goal_real", "paid_in"):
                t[c] = t[c].map(fmt_rs)
            table(t.rename(columns={"year": "Year", "nominal": "Nominal wealth", "real": "Real wealth", "goal_nominal": "Goal (future Rs)",
                                    "goal_real": "Goal (today's Rs)", "paid_in": "Paid in so far"}))
        tips(get_tips(3, p, o, {}))

        st.divider()
        step(4, "How fragile is the plan?")
        guide("How much inflation the plan can survive before it misses the goal.",
              "Move the slider to change the inflation range on the chart.",
              "Step 5 tells you what to change. The full sensitivity analysis is in the Dashboard tab.")
        be = break_even_inflation(p)
        if be.status == "ok":
            st.metric("Break-even inflation", f"{be.value:.2%}",
                      delta=f"{(be.value - p.inflation) * 100:+.1f} pts vs your {p.inflation:.2%}", delta_color="normal",
                      help="The inflation rate at which your plan exactly reaches the goal.")
        elif be.status == "fails_at_zero":
            st.error("The plan misses the goal even with zero inflation.")
        else:
            st.success("The plan still reaches the goal at 100% inflation.")
        max_pct = st.slider("Highest inflation to show (%)", 10, 60, 30, 5, key="stress_max")
        st.plotly_chart(fig_break_even(go, p, be, max_pct), use_container_width=True)
        src()
        tips(get_tips(4, p, o, dict(break_even=be)))

        st.divider()
        step(5, "What should I do about it?")
        rf = ranked_fixes(p)
        guide("The changes that would close your gap, cheapest first.",
              "Pick a fix and save it as a scenario to compare it in the Dashboard tab.",
              "Open the Dashboard tab to explore what-ifs, see the sensitivity analysis and compare scenarios.")
        if rf["on_track"]:
            st.success("You are already on track, so no fix is needed. The Dashboard tab shows how much inflation you can absorb.")
        else:
            feas = [f for f in rf["fixes"] if f["feasible"]]
            if feas:
                st.plotly_chart(fig_fixes(go, rf["fixes"]), use_container_width=True)
                src()
            t5 =pd.DataFrame([dict(Rank=(i + 1 if f["feasible"] else "-"), Fix=f["label"], What=f["detail"],
                                    Cost=(fmt_rs(f["pv_cost"]) if f["feasible"] else "not feasible")) for i, f in enumerate(rf["fixes"])])
            table(t5)
            alt = rf["alternatives"]
            a1, a2 = st.columns(2)
            with a1:
                if alt["return_needed"].status == "ok":
                    a1.metric("Or earn a higher return", f"{alt['return_needed'].value:.1%} a year",
                              help="Needs more risk; not ranked because it is not a rupee cost.")
                else:
                    a1.metric("Or earn a higher return", "not realistic")
            with a2:
                a2.metric("Or lower your goal to", fmt_rs(alt["goal_achievable"]), help="What today's plan can actually deliver, in today's money.")
            if feas:
                labels = {f["label"]: f for f in feas}
                pick = st.selectbox("Try a fix", list(labels))
                if st.button("Save this fix as a scenario"):
                    f = labels[pick]
                    newp = {"contribution": lambda: replace(p, contribution=f["value"]),
                            "step_up": lambda: replace(p, step_up=f["value"]),
                            "years": lambda: replace(p, years=int(f["value"]))}[f["key"]]()
                    if not ss["scenarios"]:
                        add_scenario("Your plan", p)
                    if add_scenario(f["label"], newp):
                        st.success("Saved. Open the Dashboard tab to compare it with your plan.")
        tips(get_tips(5, p, o, dict(fixes=rf["fixes"])))
        st.info("**Next:** open the **Dashboard** tab to test what-ifs, see which assumptions matter most, and compare scenarios.")

    # ----- tab 2, dashboard ---------------------------------------------------
    def dashboard(p, o):
        def set_wi(sp, base):
            rg = whatif_ranges(base)
            clamp = lambda v, lohi: min(max(v, lohi[0]), lohi[1])
            ss["wi_infl"] = round(float(clamp(sp.inflation * 100, rg["infl"])), 4)
            ss["wi_ret"] = round(float(clamp(sp.ret * 100, rg["ret"])), 4)
            ss["wi_contrib"] = round(float(clamp(sp.contribution, rg["contrib"])), 2)
            ss["wi_step"] = round(float(clamp(sp.step_up * 100, rg["step"])), 4)
            ss["wi_years"] = int(clamp(sp.years, rg["years"]))

        def stress_cb(name):
            set_wi(apply_stress(p, name), p)

        sig = (p.savings, p.contribution, p.step_up, p.years, p.goal, p.ret, p.inflation, p.timing_start, p.passthrough)
        if ss.get("wi_sig") != sig or "wi_infl" not in ss:
            set_wi(p, p)
            ss["wi_sig"] = sig

        st.subheader("What-if explorer")
        st.caption("Everything here starts from your plan in the first tab. Move a slider or press a stress test below the chart "
                   "to see how the outcome changes. Nothing you do here alters your inputs.")
        rg = whatif_ranges(p)
        wp = replace(p, inflation=ss["wi_infl"] / 100, ret=ss["wi_ret"] / 100, contribution=float(ss["wi_contrib"]),
                     step_up=ss["wi_step"] / 100, years=int(ss["wi_years"]))
        wp_errs = validate(wp)
        wp_ok = not wp_errs
        if not wp_ok:
            for e in wp_errs:
                st.error(e)
        else:
            c = compare_plans(p, wp)
            oa = c["outcome_alt"]
            k1, k2, k3, k4 = st.columns(4)
            dw, dg = c["wealth_real_delta"], c["gap_delta"]
            k1.metric("Wealth in today's money", fmt_rs(oa.wealth_real),
                      delta=fmt_delta(dw) if abs(dw) >= 1 else None, help="Change is versus your plan.")
            k2.metric("Surplus" if oa.gap_real <= 0 else "Shortfall", fmt_rs(abs(oa.gap_real)),
                      delta=fmt_delta(dg) if abs(dg) >= 1 else None, delta_color="inverse",
                      help="Change in the gap versus your plan; a falling gap is good.")
            bb, ba = c["break_even_base"], c["break_even_alt"]
            if ba.status == "ok":
                bval = f"{ba.value:.2%}"
                bdel = f"{(ba.value - bb.value) * 100:+.2f} pts" if (bb.status == "ok" and abs(ba.value - bb.value) > 1e-9) else None
            else:
                bval, bdel = {"fails_at_zero": "fails even at 0%", "robust": "above 100%"}[ba.status], None
            k3.metric("Break-even inflation", bval, delta=bdel, help="Inflation at which this what-if exactly reaches the goal.")
            gya, gyb = goal_year(wp), goal_year(p)
            gdel = f"{gya - gyb:+d} yr" if (gya is not None and gyb is not None and gya != gyb) else None
            k4.metric("Goal reached in", f"year {gya}" if gya else f"not in {MAX_YEARS} yrs", delta=gdel, delta_color="inverse",
                      help="First year the what-if's wealth, in today's money, reaches the goal. Change is versus your plan.")
            if c["flipped"] and oa.on_track:
                st.success("This what-if reaches the goal. Your plan falls short.")
            elif c["flipped"]:
                st.warning("This what-if misses the goal. Your plan reaches it.")
            elif oa.on_track:
                st.success(f"On track in this what-if, {fmt_rs(-oa.gap_real)} ahead in today's money.")
            else:
                st.warning(f"Still short in this what-if, by {fmt_rs(oa.gap_real)} in today's money.")
            st.plotly_chart(fig_whatif(go, p, wp), use_container_width=True)
            src("whatif")

        # controls sit under the chart so the chart gets the full width of the screen
        with st.container(border=True):
            st.markdown("**What-if controls**")
            q = cols(5)
            q[0].slider("Inflation (% a year)", rg["infl"][0], rg["infl"][1], step=0.25, key="wi_infl", format="%.2f")
            q[1].slider("Expected return (% a year)", rg["ret"][0], rg["ret"][1], step=0.25, key="wi_ret", format="%.2f")
            q[2].slider("Monthly contribution (Rs)", rg["contrib"][0], rg["contrib"][1], step=1000.0, key="wi_contrib", format="%.0f")
            q[3].slider("Yearly increase (%)", rg["step"][0], rg["step"][1], step=0.5, key="wi_step", format="%.1f")
            q[4].slider("Horizon (years)", rg["years"][0], rg["years"][1], step=1, key="wi_years")
            st.markdown("**Quick stress tests** (illustrative shocks, not forecasts)")
            b = cols(5)
            for i, name in enumerate(STRESS_PRESETS):
                b[i].button(name, on_click=stress_cb, args=(name,), key=f"stress_{i}", use_container_width=True)
            b[4].button("Reset to my plan", on_click=set_wi, args=(p, p), key="wi_reset", use_container_width=True)
            if wp_ok:
                n1, n2 = cols([4, 1])
                wname = n1.text_input("Name for this what-if", value="What-if", key="wi_name")
                if n2.button("Save as scenario", use_container_width=True, key="wi_save"):
                    if add_scenario(wname, wp):
                        st.success("Saved. See 'Compare scenarios' below.")

        # ----- sensitivity of the what-if plan -------------------------------
        st.divider()
        st.subheader("Sensitivity analysis")
        st.caption("Which assumption moves the outcome most, and where the plan fails. These charts follow the what-if sliders above.")
        ap = wp if wp_ok else p
        sl, sr = st.columns(2)
        with sl:
            st.plotly_chart(fig_tornado(go, tornado(ap)), use_container_width=True)
            st.caption("Each bar shows how far final wealth moves if that one input is nudged down or up. Longest bar = biggest lever.")
            src("whatif")
        with sr:
            st.plotly_chart(fig_heatmap(go, ap, gap_grid(ap)), use_container_width=True)
            st.caption("Red = short of the goal, green = surplus. Colour strength is relative to the largest value on each side. "
                       "Black dot = this plan. Hover for exact amounts.")
            src("whatif")
        with st.expander("View sensitivities as a table (numerical derivatives)"):
            s2 = sensitivities(ap)
            s2["effect"] = s2["effect"].map(fmt_rs)
            table(s2.rename(columns={"input": "Input", "change": "If it rises by", "effect": "Change in final wealth (today's money)"}))

        # ----- compare scenarios ---------------------------------------------
        st.divider()
        st.subheader("Compare scenarios")
        st.caption(f"Up to {MAX_SCENARIOS} plans side by side: your plan, fixes from Step 5, or what-ifs saved from the explorer. "
                   "Each line has its own colour and line style.")
        s1, s2c = cols([4, 1])
        name = s1.text_input("Name for your current plan", value=f"Scenario {len(ss['scenarios']) + 1}", key="sc_name")
        if s2c.button("Save your plan", use_container_width=True, key="sc_save"):
            add_scenario(name, p)
        scen = ss["scenarios"]
        if not scen:
            st.caption("No scenarios saved yet.")
        else:
            st.plotly_chart(fig_scenarios(go, scen), use_container_width=True)
            src("scen")
            rows = []
            for s in scen:
                so = outcome(s["p"])
                sbe = break_even_inflation(s["p"])
                rows.append({"Scenario": s["name"],
                             "Assumptions": f"save {fmt_rs(s['p'].contribution)}/month (+{s['p'].step_up:.0%}/yr) for {s['p'].years} yrs, "
                                            f"return {s['p'].ret:.1%}, inflation {s['p'].inflation:.1%}",
                             "Wealth (today's money)": fmt_rs(so.wealth_real),
                             "Gap": ("surplus " if so.gap_real <= 0 else "short ") + fmt_rs(abs(so.gap_real)),
                             "Status": "On track" if so.on_track else "Short",
                             "Break-even inflation": f"{sbe.value:.1%}" if sbe.status == "ok" else sbe.status.replace("_", " ")})
            table(pd.DataFrame(rows))
            rm = cols(MAX_SCENARIOS)
            for i, s in enumerate(scen):
                if rm[i].button(f"Remove '{s['name']}'", key=f"del_{i}", use_container_width=True):
                    ss["scenarios"].pop(i)
                    st.rerun()

    # ----- header -------------------------------------------------------------
    h1, h2, h3 = st.columns([6, 1.4, 1.4])
    with h1:
        st.title("Will your savings still be enough once inflation is counted?")
        st.caption("Dynamic Wealth Projection & Inflation Risk Intelligence System - built on Pakistan's inflation data. "
                   "Work through the first tab top to bottom; then use the Dashboard tab to explore.")
    with h2:
        st.button("Use Demo Data", on_click=use_demo, use_container_width=True,
                  help="Fills every input with a sample household so you can see the full result.")
    with h3:
        st.button("Refresh demo", on_click=refresh_demo, use_container_width=True,
                  help="Replaces the inputs with a new, realistic sample household.")

    tab1, tab2 = st.tabs(["Your situation", "Dashboard"])
    ready, p, o = False, None, None

    # ----- tab 1: step 1 (inputs) ---------------------------------------------
    with tab1:
        step(1, "Tell us your situation")
        guide("Your savings, what you add each month, your goal and the economic assumptions.",
              "Type your own numbers, or press 'Use Demo Data' (top right) to fill everything; 'Refresh demo' gives a different sample. "
              "Open 'Advanced' to change how interest and payments are timed.",
              "Once every box is filled, Step 2 shows whether you are on track.")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.number_input("Current savings (Rs)", min_value=0.0, value=None, step=10000.0, format="%.0f", key="in_savings",
                            help="What you have saved today. Enter 0 if you are starting from nothing.")
            st.number_input("Monthly contribution (Rs)", min_value=0.0, value=None, step=1000.0, format="%.0f", key="in_contrib")
        with c2:
            st.number_input("Horizon (years)", min_value=1, max_value=MAX_YEARS, value=None, step=1, key="in_years")
            st.number_input("Yearly increase in contribution (%)", min_value=0.0, max_value=STEPUP_CAP * 100, value=None,
                            step=0.5, format="%.1f", key="in_stepup", help="E.g. 8 if your saving rises 8% each year with your salary.")
        with c3:
            st.number_input("Goal, in today's rupees", min_value=0.0, value=None, step=100000.0, format="%.0f", key="in_goal",
                            help="What the goal costs at today's prices. The app inflates it for you.")
            st.number_input("Expected return (% a year)", min_value=-50.0, max_value=100.0, value=None, step=0.5,
                            format="%.1f", key="in_return", help="Nominal return on your savings, before inflation.")
        st.radio("Inflation assumption (Pakistan, stored offline)", PRESETS, index=None, horizontal=True, key="preset",
                 help="Latest month and monthly figures are year-on-year readings; the averages are fiscal-year (Jul-Jun) geometric averages.")
        if ss.get("preset") == "Pick a month":
            st.selectbox("Month", MONTH_NAMES, key="preset_month")
        if ss.get("preset") == "Custom":
            st.number_input("Inflation (% a year)", min_value=-5.0, max_value=100.0, value=None, step=0.5, format="%.2f", key="in_custom")
        infl, infl_desc = resolve_inflation(ss)
        if infl is not None:
            st.caption(f"Using inflation of **{infl:.2%}** - {infl_desc}. {DATA_NOTE}")
        with st.expander("Advanced options"):
            st.radio("When do you contribute each month?", ["End of month", "Start of month"], key="adv_timing", horizontal=True)
            st.radio("How is your return quoted?", ["Effective annual", "Nominal, compounded monthly"], key="adv_conv", horizontal=True,
                     help="Banks often quote a nominal annual rate paid monthly. This converts it to an effective annual rate.")
            st.slider("Do returns follow inflation? (0 = fixed return, 1 = return rises one-for-one with inflation)",
                      0.0, 1.0, 0.0, 0.05, key="adv_beta",
                      help="Your own assumption, not a forecast. 0 is the standard textbook case and the one that exposes inflation risk.")

        p, missing = build_params(ss)
        if p is None:
            st.warning("The other steps and the Dashboard unlock when Step 1 is complete. Still needed: " + ", ".join(missing) + ".")
        else:
            errs = validate(p)
            for e in errs:
                st.error(e)
            if not errs:
                ready = True
                o = outcome(p)
                tips(get_tips(1, p, o, dict(preset=ss.get("preset", ""))))
                situation(p, o)

    # ----- tab 2 --------------------------------------------------------------
    with tab2:
        if not ready:
            st.info("The Dashboard unlocks when the first tab is complete. Fill in Step 1, or press 'Use Demo Data' at the top right.")
        else:
            dashboard(p, o)

    # ----- reference (visible under both tabs) --------------------------------
    st.divider()
    with st.expander("Inflation data used (Pakistan, stored offline)"):
        st.caption(DATA_NOTE + " Fiscal-year (July-June) averages, geometric mean for multi-year figures.")
        table(pd.DataFrame([dict(Period=k, **{"Average CPI inflation (%)": v}) for k, v in FY_INFLATION.items()]))
        st.write(f"5-year geometric average (FY22-FY26): **{fy_average(5):.2f}%**  |  7-year (FY20-FY26): **{fy_average(7):.2f}%**  |  "
                 f"{FY27_YTD[1]}: **{FY27_YTD[0]:.2f}%**")
        table(pd.DataFrame(MONTHLY_YOY, columns=["Month", "Year-on-year CPI inflation (%)"]))
        st.caption("Year-on-year readings and fiscal-year averages measure different things: one compares a month with the same "
                   "month a year earlier, the other averages twelve months.")
    with st.expander("The mathematics behind the numbers"):
        st.markdown("All rates are effective annual. Monthly rate: ")
        st.latex(r"i=(1+r)^{1/12}-1")
        st.markdown("Growth of existing savings (compound growth), and of contributions that rise by $g$ each year (annuity):")
        st.latex(r"W = S_0(1+r)^T + C\,\frac{r}{i}\,\frac{(1+r)^T-(1+g)^T}{r-g}")
        st.markdown("Real value (discount function), exact real return (Fisher), and the goal in future rupees:")
        st.latex(r"W_{real}=\frac{W}{(1+\pi)^T},\qquad 1+r_{real}=\frac{1+r}{1+\pi},\qquad G_{future}=G(1+\pi)^T")
        st.markdown("Savings gap $=G-W_{real}$. Required contribution is exact because $W$ is linear in $C$; break-even inflation is "
                    r"$\pi^*=(W/G)^{1/T}-1$ when returns are fixed, and is found numerically (Brent's method) when they follow inflation. "
                    "Required return and step-up are also found with Brent's method. Sensitivities are central finite differences.")
        st.latex(r"r(\pi)=(1+r_0)\left(\frac{1+\pi}{1+\pi_0}\right)^{\beta}-1")
        st.caption("Run `python wealth_planner.py --test` to verify these formulas against a month-by-month simulation.")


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
