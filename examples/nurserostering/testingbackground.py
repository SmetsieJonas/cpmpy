############################################################################################
# Nurse rostering with the original hard rules in the BACKGROUND (always on, no switch).
# Only the requests (shift on / shift off) and the cover can be switched off.
# The main file testinginstances_SmetsJonas.py is not changed: only rules_on is imported from it.
############################################################################################
import time
from pathlib import Path
import cpmpy as cp
from cpmpy.tools.io.nurserostering import parse_scheduling_period, _model_nurserostering
from cpmpy.tools.explain.utils import make_assump_model
from cpmpy.transformations.get_variables import get_variables
from cpmpy.transformations.normalize import toplevel_list
from testinginstances_SmetsJonas import rules_on          # unchanged helper from the main file

############################################################################################
# BUILD THE INSTANCE: background rules and switchable rules, in two separate lists
############################################################################################
def build_background_model(path):
    """Returns (background, switchable, x) with x[nurse, day] the roster variables.
    background = CPMpy's original hard rules (always on).
    switchable = the requests and the exact cover, made hard (each gets a switch)."""
    data = parse_scheduling_period(path)
    model, x = _model_nurserostering(**data)       # CPMpy's own model (requests + cover soft)
    # the original hard rules: only the constraints on the roster variables
    # (this drops the objective and CPMpy's soft cover rules with their slack variables)
    roster = set(x.flat)
    background = [c for c in toplevel_list(model.constraints, merge_and=False)
                  if set(get_variables(c)) <= roster]

    SHIFTS = ["F"] + list(data["shifts"])
    idx = {n["ID"]: i for i, n in enumerate(data["staff"])}
    switchable = []
    for r in data["shift_on"]:                      # requests hard
        switchable.append(x[idx[r["EmployeeID"]], r["Day"]] == SHIFTS.index(r["ShiftID"]))
    for r in data["shift_off"]:
        switchable.append(x[idx[r["EmployeeID"]], r["Day"]] != SHIFTS.index(r["ShiftID"]))
    for r in data["cover"]:                         # cover hard (exact)
        switchable.append(cp.Count(x[:, r["Day"]], SHIFTS.index(r["ShiftID"])) == r["Requirement"])
    return background, switchable, x

############################################################################################
# SETUP: one solver, a switch per switchable constraint, the background without switches
############################################################################################
def setup(constraints, variables, solver, hard):
    """Same as setup() in the main file, except that the background (hard) goes in without switches:
    CPMpy's make_assump_model(soft, hard=...) does that, like in CPMpy's own mus(soft, hard).
    scope[i]    = our variables in switchable constraint i
    rules_of[v] = the switchable constraints that use variable v"""
    m, cons, switch = make_assump_model(constraints, hard=hard)
    s = cp.SolverLookup.get(solver, m)
    var_set = set(variables)
    scope = [set(get_variables(c)) & var_set for c in cons]
    rules_of = {v: set() for v in variables}
    for i, sc in enumerate(scope):
        for v in sc:
            rules_of[v].add(i)
    return s, cons, switch, scope, rules_of

############################################################################################
# ALGORITHM 1a / 1b: DELETION ON THE VARIABLE CORE, WITH BACKGROUND
# (same as vmus_deletion in the main file; only `hard` is new)
############################################################################################
def vmus_deletion(constraints, variables, hard, solver="exact", time_limit=None, ordered=False):
    """Deletion on the variable core, with the background rules (hard) always on.
    Only the switchable constraints decide which variables are needed.
    ordered=False (1a): roster order.  ordered=True (1b): low core score first.
    time_limit in seconds for finding the VMUS (setup not counted; None = no limit).
    Returns the VMUS, or None if time ran out. An empty VMUS means: the background alone is impossible."""
    def solve(on):        # one solver call, with only the switches in `on` ON (background always on)
        left = deadline - time.time() if deadline else None
        if left is not None and left <= 0:
            raise TimeoutError
        sat = s.solve(assumptions=on, time_limit=left)
        if s.status().exitstatus.name == "UNKNOWN":  # solver stopped because time ran out
            raise TimeoutError
        return sat

    t0 = time.time()
    s, cons, switch, scope, rules_of = setup(constraints, variables, solver, hard)
    t1 = time.time()
    deadline = t1 + time_limit if time_limit else None

    try:
        # ---- variable core: all switches ON -> core -> variables of those constraints ----
        solve(list(switch))
        rule_of = dict(zip(switch, range(len(cons))))
        core = [rule_of[sw] for sw in s.get_core()]                  # core constraints (indices)
        used = set().union(*(scope[i] for i in core))
        S = [v for v in variables if v in used]      # list, not set: keeps the roster order

        if ordered:
            # ---- ordering: score = in how many core constraints the variable appears ----
            # (the core only holds switchable constraints, so background rules are not counted)
            score = {v: 0 for v in S}
            for i in core:
                for v in scope[i]:
                    score[v] += 1
            S = sorted(S, key=lambda v: score[v])    # low score first; sorted() keeps ties in roster order
        t2 = time.time()

        # ---- deletion: leave out one variable at a time ----
        calls = 1
        S_set = set(S)                               # always impossible
        on = set(rules_on(S_set, scope, rules_of))   # the switchable constraints switched on by S_set
        for v in S:
            if v not in S_set:                       # already dropped by core refinement
                continue
            off = rules_of[v] & on                   # the constraints that switch off without v
            if not off:                              # same question as the current set -> impossible: drop v
                S_set.discard(v)
                continue
            calls += 1
            if not solve([switch[i] for i in sorted(on - off)]):   # still impossible -> v not needed
                S_set.discard(v)
                on -= off
                core_vars = set().union(*(scope[rule_of[sw]] for sw in s.get_core()))
                for u in S_set - core_vars:          # core refinement: drop what is outside the new core
                    on -= rules_of[u]
                S_set &= core_vars
        S = [v for v in S if v in S_set]
        t3 = time.time()
    except TimeoutError:
        print(f"TIMEOUT after {time.time() - t1:.1f}s (setup {t1-t0:.2f}s not counted)")
        return None

    if len(S) == 0:
        print("The background rules alone are already impossible: nothing to explain with variables.")
    step = "core+order" if ordered else "core"
    print(f"core: {len(used)} vars | VMUS: {len(S)} vars | {calls} solver calls")
    print(f"time: setup {t1-t0:.2f}s | {step} {t2-t1:.2f}s + deletion {t3-t2:.2f}s = {t3-t1:.2f}s")
    return S

def vmus_deletion_ordered(constraints, variables, hard, solver="exact", time_limit=None):
    """Same as 1a, but ordered: low core score first, ties keep roster order."""
    return vmus_deletion(constraints, variables, hard, solver=solver, time_limit=time_limit, ordered=True)

############################################################################################
# CHECK (optional, not timed): is the result really a VMUS, with the background always on?
############################################################################################
def check_vmus(constraints, vmus, hard, solver="ortools"):
    """Same check as in the main file (straight from the definition, fresh model, OR-Tools),
    but every fresh model also holds all background rules.
    Returns True or False."""
    t0 = time.time()
    scope = [set(get_variables(c)) for c in constraints]   # the variables of each switchable constraint

    def possible(var_list):  # a fresh model: the background + the switchable constraints inside var_list
        var_set = set(var_list)
        return cp.Model(hard + [c for c, sc in zip(constraints, scope) if sc <= var_set]).solve(solver=solver)

    ok = not possible(vmus) and all(possible([u for u in vmus if u is not v]) for v in vmus)
    print(f"check: {'OK, this is a VMUS' if ok else 'NOT a VMUS'} ({time.time() - t0:.2f}s, not counted)")
    return ok

############################################################################################
# MAIN: choose the instance, the time limit and the algorithm here
############################################################################################
ALGORITHMS = {
    "deletion": vmus_deletion,                       # 1a: deletion, no ordering
    "deletion_ordered": vmus_deletion_ordered,       # 1b: deletion, ordered by core score
}

if __name__ == "__main__":
    INSTANCE = 2                                     # <- which instance (1..24)
    TIME_LIMIT = 300                                 # <- seconds for finding the VMUS (setup not counted), or None
    ALGORITHM = "deletion"                           # <- which algorithm (a name from ALGORITHMS)
    CHECK = True                                     # <- afterwards check that the result is a VMUS (not timed)

    background, switchable, x = build_background_model(Path(__file__).parent / f"Instance{INSTANCE}.txt")
    print(f"{len(background)} background rules, {len(switchable)} switchable rules")
    vmus = ALGORITHMS[ALGORITHM](switchable, list(x.flat), background, time_limit=TIME_LIMIT)
    print("VMUS:", vmus)
    if CHECK and vmus is not None:
        check_vmus(switchable, vmus, background)