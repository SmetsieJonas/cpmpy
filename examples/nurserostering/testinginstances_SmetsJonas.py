############################################################################################
# Nurse rostering instances with ALL constraints hard (so they become UNSAT) + VMUS algorithms
############################################################################################
import time
from pathlib import Path
import cpmpy as cp
from cpmpy.tools.io.nurserostering import parse_scheduling_period, _model_nurserostering
from cpmpy.tools.explain.utils import make_assump_model
from cpmpy.transformations.get_variables import get_variables
from cpmpy.transformations.normalize import toplevel_list

############################################################################################
# BUILD THE INSTANCE: CPMpy's nurse model, with requests and cover made hard
############################################################################################
def build_hard_model(path):
    """All constraints hard. Returns (constraints, x) with x[nurse, day] the roster variables."""
    data = parse_scheduling_period(path)
    model, x = _model_nurserostering(**data)       # CPMpy's own model (requests + cover soft)
    # keep only the constraints on the roster variables: this drops the objective (-> pure satisfaction)
    # and CPMpy's soft cover rules (count - slack_over + slack_under == need), which use extra slack variables
    roster = set(x.flat)
    constraints = [c for c in toplevel_list(model.constraints, merge_and=False)
                   if set(get_variables(c)) <= roster]

    SHIFTS = ["F"] + list(data["shifts"])
    idx = {n["ID"]: i for i, n in enumerate(data["staff"])}
    for r in data["shift_on"]:                      # requests hard
        constraints.append(x[idx[r["EmployeeID"]], r["Day"]] == SHIFTS.index(r["ShiftID"]))
    for r in data["shift_off"]:
        constraints.append(x[idx[r["EmployeeID"]], r["Day"]] != SHIFTS.index(r["ShiftID"]))
    for r in data["cover"]:                         # cover hard (exact)
        constraints.append(cp.Count(x[:, r["Day"]], SHIFTS.index(r["ShiftID"])) == r["Requirement"])
    return constraints, x

############################################################################################
# SHARED: the setup (option 2: one solver, a switch per constraint) and which switches go on
############################################################################################
def setup(constraints, variables, solver):
    """The solver reads the problem once, with a switch per constraint.
    scope[i]    = our variables in constraint i
    rules_of[v] = the constraints that use variable v (so we never have to look at all constraints)"""
    m, cons, switch = make_assump_model(constraints)
    s = cp.SolverLookup.get(solver, m)
    var_set = set(variables)                        # built once (not once per constraint)
    scope = [set(get_variables(c)) & var_set for c in cons]
    rules_of = {v: set() for v in variables}
    for i, sc in enumerate(scope):
        for v in sc:
            rules_of[v].add(i)
    return s, cons, switch, scope, rules_of

def rules_on(var_set, scope, rules_of):
    """The constraints whose variables all lie in var_set (in index order).
    Only looks at the constraints of these variables, not at all constraints."""
    candidates = set().union(*(rules_of[v] for v in var_set))
    return sorted(i for i in candidates if scope[i] <= var_set)

############################################################################################
# ALGORITHM 1a: DELETION ON THE VARIABLE CORE (option: one solver, only switches change; no ordering of vars)
############################################################################################
def vmus_deletion(constraints, variables, solver="exact", time_limit=None, ordered=False):
    """Deletion on the variable core: leave out one variable at a time.
    Every "impossible" answer also gives a core: the variables outside that core are dropped
    without asking (core refinement). If leaving out a variable switches off no constraint,
    the question equals the current (impossible) set: the variable is dropped without asking.
    ordered=False (1a): variables are tried left to right (roster order), no ordering.
    ordered=True  (1b): low core score first, see 1b below.
    time_limit in seconds for finding the VMUS (setup not counted; None = no limit).
    Returns the VMUS, or None if time ran out."""
    def solve(on):        # one solver call, with only the switches in `on` ON
        left = deadline - time.time() if deadline else None
        if left is not None and left <= 0:
            raise TimeoutError
        sat = s.solve(assumptions=on, time_limit=left)
        if s.status().exitstatus.name == "UNKNOWN":  # solver stopped because time ran out
            raise TimeoutError
        return sat

    t0 = time.time()
    s, cons, switch, scope, rules_of = setup(constraints, variables, solver)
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
            score = {v: 0 for v in S}
            for i in core:
                for v in scope[i]:
                    score[v] += 1
            S = sorted(S, key=lambda v: score[v])    # low score first; sorted() keeps ties in roster order
        t2 = time.time()

        # ---- deletion: leave out one variable at a time ----
        calls = 1
        S_set = set(S)                               # always impossible
        on = set(rules_on(S_set, scope, rules_of))   # the constraints switched on by S_set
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

    step = "core+order" if ordered else "core"
    print(f"core: {len(used)} vars | VMUS: {len(S)} vars | {calls} solver calls")
    print(f"time: setup {t1-t0:.2f}s | {step} {t2-t1:.2f}s + deletion {t3-t2:.2f}s = {t3-t1:.2f}s")
    return S

############################################################################################
# ALGORITHM 1b: DELETION ON THE VARIABLE CORE (option: one solver, only switches change; YES ordering of vars)
############################################################################################
def vmus_deletion_ordered(constraints, variables, solver="exact", time_limit=None):
    """Same as 1a, but the variable core is ordered first:
    score = number of core constraints that use the variable,
    low score at the front, high score (probably in the VMUS) at the back, ties keep roster order."""
    return vmus_deletion(constraints, variables, solver=solver, time_limit=time_limit, ordered=True)

############################################################################################
# ALGORITHM 2a: QUICKXPLAIN ON THE VARIABLE CORE (option: one solver, only switches change; no ordering of vars)
############################################################################################
def vmus_quickxplain(constraints, variables, solver="exact", time_limit=None, ordered=False):
    """QuickXplain (Junker 2004) over variables instead of constraints.
    Split the candidates in a front and a back half. First find what is needed from the back half
    (with the whole front half switched on), then what is needed from the front half
    (with only that answer switched on). A piece of one variable is needed.
    QuickXplain prefers variables at the FRONT of the list.
    ordered=False (2a): roster order.  ordered=True (2b): high core score first, see 2b below.
    time_limit in seconds for finding the VMUS (setup not counted; None = no limit).
    Returns the VMUS, or None if time ran out."""
    def solve(on):        # one solver call, with only the switches in `on` ON
        left = deadline - time.time() if deadline else None
        if left is not None and left <= 0:
            raise TimeoutError
        sat = s.solve(assumptions=on, time_limit=left)
        if s.status().exitstatus.name == "UNKNOWN":  # solver stopped because time ran out
            raise TimeoutError
        return sat

    def impossible(var_list):  # one solver call: are these variables (with their rules) impossible?
        nonlocal calls
        on = [switch[i] for i in rules_on(set(var_list), scope, rules_of)]
        calls += 1
        return not solve(on)

    def qx(B, D, C):
        """B = switched on for sure, D = what was added to B last, C = candidates (in order).
        Returns the variables of C that are needed (together with B)."""
        if D and impossible(B):                      # B alone is already impossible -> nothing from C needed
            return []
        if len(C) == 1:                              # one variable left -> it is needed
            return list(C)
        k = len(C) // 2
        front, back = C[:k], C[k:]
        need_back = qx(B + front, front, back)       # needed from the back half, whole front half ON
        need_front = qx(B + need_back, need_back, front)  # needed from the front half, only need_back ON
        return need_front + need_back

    t0 = time.time()
    s, cons, switch, scope, rules_of = setup(constraints, variables, solver)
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
            score = {v: 0 for v in S}
            for i in core:
                for v in scope[i]:
                    score[v] += 1
            S = sorted(S, key=lambda v: -score[v])   # high score first; sorted() keeps ties in roster order
        t2 = time.time()

        # ---- QuickXplain on the (ordered) variable core ----
        calls = 1
        S = qx([], [], S)
        t3 = time.time()
    except TimeoutError:
        print(f"TIMEOUT after {time.time() - t1:.1f}s (setup {t1-t0:.2f}s not counted)")
        return None

    step = "core+order" if ordered else "core"
    print(f"core: {len(used)} vars | VMUS: {len(S)} vars | {calls} solver calls")
    print(f"time: setup {t1-t0:.2f}s | {step} {t2-t1:.2f}s + quickxplain {t3-t2:.2f}s = {t3-t1:.2f}s")
    return S

############################################################################################
# ALGORITHM 2b: QUICKXPLAIN ON THE VARIABLE CORE (option: one solver, only switches change; YES ordering of vars)
############################################################################################
def vmus_quickxplain_ordered(constraints, variables, solver="exact", time_limit=None):
    """Same as 2a, but the variable core is ordered first, with the same score as 1b
    (number of core constraints that use the variable), in the OTHER direction:
    high score (probably in the VMUS) at the front, ties keep roster order.
    (Deletion keeps the variables at the back, QuickXplain the ones at the front.)"""
    return vmus_quickxplain(constraints, variables, solver=solver, time_limit=time_limit, ordered=True)

############################################################################################
# ALGORITHM 3a: PROGRESSION ON THE VARIABLE CORE (option: one solver, only switches change; no ordering of vars)
############################################################################################
def vmus_progression(constraints, variables, solver="exact", time_limit=None, ordered=False):
    """Progression (Marques-Silva, Janota & Belov 2013) over variables.
    Each round: switch on the needed variables found so far, plus the first 1, 2, 4, 8 ... candidates,
    until it becomes impossible. Binary search inside that last jump finds one needed variable.
    Keep it, and go on with only the candidates that came before it.
    Before each new round: are the needed variables alone already impossible? Then done.
    Progression prefers variables at the FRONT of the list.
    ordered=False (3a): roster order.  ordered=True (3b): high core score first, see 3b below.
    time_limit in seconds for finding the VMUS (setup not counted; None = no limit).
    Returns the VMUS, or None if time ran out."""
    def solve(on):        # one solver call, with only the switches in `on` ON
        left = deadline - time.time() if deadline else None
        if left is not None and left <= 0:
            raise TimeoutError
        sat = s.solve(assumptions=on, time_limit=left)
        if s.status().exitstatus.name == "UNKNOWN":  # solver stopped because time ran out
            raise TimeoutError
        return sat

    def impossible(var_list):  # one solver call: are these variables (with their rules) impossible?
        nonlocal calls
        on = [switch[i] for i in rules_on(set(var_list), scope, rules_of)]
        calls += 1
        return not solve(on)

    t0 = time.time()
    s, cons, switch, scope, rules_of = setup(constraints, variables, solver)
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
            score = {v: 0 for v in S}
            for i in core:
                for v in scope[i]:
                    score[v] += 1
            S = sorted(S, key=lambda v: -score[v])   # high score first; sorted() keeps ties in roster order
        t2 = time.time()

        # ---- progression on the (ordered) variable core ----
        calls = 1
        needed, cand = [], S                         # always true: needed + cand is impossible
        while True:
            if not cand:  # no candidates left: needed alone is impossible (known) -> done
                break
            if needed and impossible(needed):  # check between rounds: needed alone impossible -> done
                break
            # jump ahead: first 1, 2, 4, 8 ... candidates, until it becomes impossible
            ok = 0  # first `ok` candidates (with needed): known possible
            size = 1
            while True:
                size = min(size, len(cand))
                if size == len(cand):  # needed + all candidates: known impossible, no solver call
                    bad = size
                    break
                if impossible(needed + cand[:size]):
                    bad = size                       # first `bad` candidates (with needed): impossible
                    break
                ok = size
                size *= 2
            # binary search between ok and bad: smallest number of candidates that is impossible
            while bad - ok > 1:
                mid = (ok + bad) // 2
                if impossible(needed + cand[:mid]):
                    bad = mid
                else:
                    ok = mid
            needed.append(cand[bad - 1])             # the candidate at position `bad` is needed
            cand = cand[:bad - 1]                    # go on with only the candidates before it
        S = needed
        t3 = time.time()
    except TimeoutError:
        print(f"TIMEOUT after {time.time() - t1:.1f}s (setup {t1-t0:.2f}s not counted)")
        return None

    step = "core+order" if ordered else "core"
    print(f"core: {len(used)} vars | VMUS: {len(S)} vars | {calls} solver calls")
    print(f"time: setup {t1-t0:.2f}s | {step} {t2-t1:.2f}s + progression {t3-t2:.2f}s = {t3-t1:.2f}s")
    return S

############################################################################################
# ALGORITHM 3b: PROGRESSION ON THE VARIABLE CORE (option: one solver, only switches change; YES ordering of vars)
############################################################################################
def vmus_progression_ordered(constraints, variables, solver="exact", time_limit=None):
    """Same as 3a, but the variable core is ordered first, with the same score as 1b and 2b
    (number of core constraints that use the variable):
    high score (probably in the VMUS) at the front, ties keep roster order."""
    return vmus_progression(constraints, variables, solver=solver, time_limit=time_limit, ordered=True)

############################################################################################
# CHECK (optional, not timed): is the result really a VMUS?
############################################################################################
def check_vmus(constraints, vmus, solver="ortools"):
    """Checks the result straight from the definition, independent of the algorithms:
    no switches, no setup(), no rules_on(), and another solver (OR-Tools instead of Exact).
    For a set of variables: put the constraints whose variables ALL lie in that set in a fresh model.
    vmus must be impossible, and possible as soon as any one of its variables is left out.
    Returns True or False."""
    t0 = time.time()
    scope = [set(get_variables(c)) for c in constraints]   # the variables of each constraint

    def possible(var_list):  # a fresh model with only the constraints inside var_list
        var_set = set(var_list)
        return cp.Model([c for c, sc in zip(constraints, scope) if sc <= var_set]).solve(solver=solver)

    ok = not possible(vmus) and all(possible([u for u in vmus if u is not v]) for v in vmus)
    print(f"check: {'OK, this is a VMUS' if ok else 'NOT a VMUS'} ({time.time() - t0:.2f}s, not counted)")
    return ok

############################################################################################
# MAIN: choose the instance, the time limit and the algorithm here
############################################################################################
ALGORITHMS = {
    "deletion": vmus_deletion,                       # 1a: deletion, no ordering
    "deletion_ordered": vmus_deletion_ordered,       # 1b: deletion, ordered by core score
    "quickxplain": vmus_quickxplain,                 # 2a: QuickXplain, no ordering
    "quickxplain_ordered": vmus_quickxplain_ordered, # 2b: QuickXplain, ordered by core score
    "progression": vmus_progression,                 # 3a: progression, no ordering
    "progression_ordered": vmus_progression_ordered, # 3b: progression, ordered by core score
}

if __name__ == "__main__":
    INSTANCE = 2                                     # <- which instance (1..24)
    TIME_LIMIT = 300                                 # <- seconds for finding the VMUS (setup not counted), or None
    ALGORITHM = "progression"                           # <- which algorithm (a name from ALGORITHMS)
    CHECK = True                                     # <- afterwards check that the result is a VMUS (not timed)

    constraints, x = build_hard_model(Path(__file__).parent / f"Instance{INSTANCE}.txt")
    vmus = ALGORITHMS[ALGORITHM](constraints, list(x.flat), time_limit=TIME_LIMIT)
    print("VMUS:", vmus)
    if CHECK and vmus is not None:
        check_vmus(constraints, vmus)