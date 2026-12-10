from collections import Counter
import random
import matplotlib as mpl
import matplotlib.pyplot as plt
import networkx as nx


class StopCondition(StopIteration):
    pass


class Simulation:
    """Simulate state transitions on a network."""

    def __init__(
        self,
        G,
        initial_state,
        state_transition,
        stop_condition=None,
        name="",
        compute_layout=False,
    ):
        self.G = G.copy()
        self._initial_state = initial_state
        self._state_transition = state_transition
        self._stop_condition = stop_condition
        if stop_condition and not callable(stop_condition):
            raise TypeError("'stop_condition' should be a function")
        self.name = name or "Simulation"

        self._states = []
        self._value_index = {}
        self._cmap = mpl.colormaps["tab10"]

        self._initialize()
        self._pos = nx.layout.spring_layout(self.G) if compute_layout else None

    def _append_state(self, state):
        self._states.append(state)
        for value in set(state.values()):
            if value not in self._value_index:
                self._value_index[value] = len(self._value_index)

    def _initialize(self):
        if callable(self._initial_state):
            state = self._initial_state(self.G)
        else:
            state = dict(self._initial_state)
        nx.set_node_attributes(self.G, state, "state")

        if any(self.G.nodes[n].get("state") is None for n in self.G.nodes):
            raise ValueError("All nodes must have an initial state")

        self._append_state(state)

    def _step(self):
        state = nx.get_node_attributes(self.G, "state")
        if self._stop_condition and self._stop_condition(self.G, state):
            raise StopCondition
        new_state = self._state_transition(self.G, state)
        state.update(new_state)
        nx.set_node_attributes(self.G, state, "state")
        self._append_state(state)

    def _categorical_color(self, value):
        index = self._value_index[value]
        return self._cmap(index)

    @property
    def steps(self):
        return len(self._states) - 1

    def state(self, step=-1):
        try:
            return self._states[step]
        except IndexError:
            raise IndexError(f"Simulation step {step} out of range")

    def draw(self, step=-1, labels=None, **kwargs):
        if self._pos is None:
            self._pos = nx.layout.spring_layout(self.G)

        state = self.state(step)
        node_colors = [self._categorical_color(state[n]) for n in self.G.nodes]
        nx.draw_networkx(self.G, pos=self._pos, node_color=node_colors, **kwargs)

        if labels is None:
            labels = sorted(set(state.values()), key=self._value_index.get)
        patches = [
            mpl.patches.Patch(color=self._categorical_color(l), label=l)
            for l in labels
        ]
        plt.legend(handles=patches)

        current_step = self.steps if step == -1 else step
        suffix = "initial state" if current_step == 0 else f"step {current_step}"
        plt.title(f"{self.name}: {suffix}" if self.name else suffix)

    def plot(self, min_step=None, max_step=None, labels=None, **kwargs):
        x_range = range(min_step or 0, max_step or len(self._states))
        counts = [Counter(s.values()) for s in self._states[min_step:max_step]]
        if labels is None:
            labels = sorted(
                {k for count in counts for k in count},
                key=self._value_index.get,
            )

        for label in labels:
            series = [
                count.get(label, 0) / sum(count.values()) for count in counts
            ]
            plt.plot(x_range, series, label=label, **kwargs)

        plt.title(
            f"{self.name}: node state proportions"
            if self.name
            else "node state proportions"
        )
        plt.xlabel("Simulation step")
        plt.ylabel("Proportion of nodes")
        plt.legend()
        plt.xlim(x_range.start)
        return plt.gca()

    def run(self, steps=1):
        for _ in range(steps):
            try:
                self._step()
            except StopCondition:
                print(f"Stop condition met at step {self.steps}.")
                break


# --- Auxiliary functions to propagate via predecessors ---


def make_initial_state(seeds):
    seed_set = set(seeds)

    def _init(G):
        return {
            node: ("active" if node in seed_set else "inactive")
            for node in G.nodes()
        }

    return _init


def make_predecessor_ic_transition(p=0.1, rng=None):
    """
    Independent Cascade evaluating G.predecessors(node):
    each active predecessor attempts to activate `node` (currently 'inactive') with probability `p`.
    """
    rand = rng if rng is not None else random.Random()

    def _transition(G, current_state):
        next_state = {}
        for node, st in current_state.items():
            if st != "inactive":
                next_state[node] = st
                continue

            active_preds = [
                pred
                for pred in G.predecessors(node)
                if current_state.get(pred) == "active"
            ]
            activated = False
            for _ in active_preds:
                if rand.random() < p:
                    activated = True
                    break

            next_state[node] = "active" if activated else "inactive"
        return next_state

    return _transition


def has_potential_spread(G, state):
    """Return True if at least one active node has an inactive successor."""
    for u, s in state.items():
        if s == "active":
            for v in G.successors(u):
                if state.get(v) == "inactive":
                    return True
    return False


def select_seeds(
    G,
    strategy=None,
    k=10,
    seed_ids=None,
    rng=None,
    dept_attr="dept",
    target_dept=None,
):
    if seed_ids is not None:
        missing = [n for n in seed_ids if n not in G]
        if missing:
            raise ValueError(f"Seed nodes not found in graph: {missing}")
        selected = list(dict.fromkeys(seed_ids))
        return selected[:k] if k is not None else selected

    rand = rng if rng is not None else random.Random(42)

    if strategy == "out_degree":
        ranked = sorted(
            G.nodes(), key=lambda n: G.out_degree(n), reverse=True
        )
        return ranked[:k]

    if strategy == "pagerank":
        pr = nx.pagerank(G)
        ranked = sorted(G.nodes(), key=lambda n: pr[n], reverse=True)
        return ranked[:k]

    if strategy == "betweenness":
        bc = nx.betweenness_centrality(G)
        ranked = sorted(G.nodes(), key=lambda n: bc[n], reverse=True)
        return ranked[:k]

    if strategy == "random":
        nodes = list(G.nodes())
        return rand.sample(nodes, k=min(k, len(nodes)))

    if strategy == "dept" and target_dept is not None:
        dept_nodes = [
            n for n, d in G.nodes(data=dept_attr) if d == target_dept
        ]
        return rand.sample(dept_nodes, k=min(k, len(dept_nodes)))

    raise ValueError(
        "Provide either `seed_ids` or a valid `strategy` "
        "('out_degree', 'pagerank', 'betweenness', 'random', 'dept')."
    )


def run_single_spread(G, seeds, p=0.1, max_steps=50, rng=None, dept_attr="dept"):
    rand = rng if rng is not None else random.Random()
    sim = Simulation(
        G,
        initial_state=make_initial_state(seeds),
        state_transition=make_predecessor_ic_transition(p=p, rng=rand),
        name="IC Predecessors",
    )

    iterations_to_stop = 0
    effective_steps = 0
    stop_reason = "max_steps_reached"

    for _ in range(max_steps):
        prev = sim.state(-1).copy()
        sim.run(steps=1)
        curr = sim.state(-1)
        iterations_to_stop += 1

        if curr != prev:
            effective_steps += 1

        if not has_potential_spread(G, curr):
            stop_reason = "no_potential_spread"
            break

    final_state = sim.state(-1)
    active_nodes = [n for n, st in final_state.items() if st == "active"]
    reached_depts = {
        G.nodes[n].get(dept_attr)
        for n in active_nodes
        if G.nodes[n].get(dept_attr) is not None
    }

    return {
        "reached_count": len(active_nodes),
        "reached_frac": len(active_nodes) / max(1, G.number_of_nodes()),
        "num_depts": len(reached_depts),
        "iterations_to_stop": iterations_to_stop,
        "effective_steps": effective_steps,
        "steps_run": sim.steps,
        "stop_reason": stop_reason,
        "sim": sim,
    }