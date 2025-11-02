import math, random, time, yaml
from collections import defaultdict
from matplotlib.animation import FuncAnimation

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None 


# --------------------- Налаштування ---------------------
INSTANCE_FILE = "example2.yaml"  # Шлях до YAML-файлу з інстансом задачі
ANTS = 2         # Кол-во муравьев (для анимации лучше меньше)
ITERATIONS = 10  # Кол-во итераций ACO (для анимации лучше меньше)
ALPHA = 1.0       # Вага феромону у виборі наступної точки
BETA = 3.0        # Вага видимості (1/відстань) у виборі наступної точки
RHO = 0.1         # Коефіцієнт випаровування феромону
Q = 100           # Коефіцієнт для кількості феромону, що відкладається
SEED = 42         # Насіння для генератора випадкових чисел (відтворюваність)
TWO_OPT = True    # Використовувати локальну оптимізацію 2-opt

# --------------------- Завантаження інстансу ---------------------
def load_instance(path):
    with open(path, "r", encoding="utf-8") as f:
        inst = yaml.safe_load(f)
    
    inst["depot"] = int(inst.get("depot", 0))
    inst["capacity"] = int(inst["capacity"])
    
    inst["demand"] = {int(k): int(v) for k, v in inst.get("demand", {}).items()}

    nodes = sorted({inst["depot"]} | set(inst["demand"].keys()))
    n = max(nodes) + 1

    dist = [[float("inf")] * n for _ in range(n)]
    for i in nodes:
        dist[i][i] = 0.0
    for i, row in inst["dist"].items():
        for j, d in row.items():
            dist[int(i)][int(j)] = float(d)
    
    inst["n"] = n
    inst["nodes"] = nodes
    inst["dist_matrix"] = dist
    return inst


# --------------------- Допоміжні функції ---------------------
def route_cost(route, dist):
    return sum(dist[a][b] for a, b in zip(route[:-1], route[1:]))

def two_opt_route(route, dist):
    best = route[:]
    improved = True
    while improved:
        improved = False
        for i in range(1, len(best) - 2):
            for k in range(i + 1, len(best) - 1):
                newr = best[:i] + best[i:k+1][::-1] + best[k+1:]
                if route_cost(newr, dist) < route_cost(best, dist):
                    best = newr
                    improved = True
                    break
            if improved:
                break
    return best


# --------------------- Simple ACO ---------------------
class SimpleACO_CVRP:
    def __init__(self, inst, ants, iterations, alpha, beta, rho, q, two_opt=False, seed=None):
        self.inst = inst
        self.dist = inst["dist_matrix"]
        self.demand = inst["demand"]
        self.capacity = inst["capacity"]
        self.nodes = inst["nodes"]
        self.depot = inst["depot"]
        self.customers = [n for n in self.nodes if n != self.depot]

        self.ants = ants
        self.iterations = iterations
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.q = q
        self.two_opt = two_opt

        self.n = inst["n"]
        self.tau = [[1.0 for _ in range(self.n)] for _ in range(self.n)]
        self.eta = [[1.0 / self.dist[i][j] if self.dist[i][j] > 0 else 0 for j in range(self.n)] for i in range(self.n)]
        
        self.best_cost = float("inf")
        self.best_solution = None

        if seed is not None:
            random.seed(seed)

    def construct_solution(self):
        unvisited_master = set(self.customers)
        routes = []
        total_cost = 0.0

        while unvisited_master:
            cur = self.depot
            cap = self.capacity
            route = [self.depot]

            while True:
                candidates = [c for c in unvisited_master if self.demand[c] <= cap]
                if not candidates:
                    break

                probs = [(j, (self.tau[cur][j] ** self.alpha) * (self.eta[cur][j] ** self.beta)) for j in candidates]
                denom = sum(val for _, val in probs)
                if denom == 0:
                    j = random.choice(candidates)
                else:
                    r = random.random() * denom
                    s = 0
                    for cand, val in probs:
                        s += val
                        if s >= r:
                            j = cand
                            break

                route.append(j)
                total_cost += self.dist[cur][j]
                cap -= self.demand[j]
                unvisited_master.remove(j)
                cur = j

            route.append(self.depot)
            total_cost += self.dist[cur][self.depot]
            routes.append(route)
        return routes, total_cost

    def update_pheromone(self, solutions, costs):
        for i in range(self.n):
            for j in range(self.n):
                self.tau[i][j] *= (1 - self.rho)
        for sol, cost in zip(solutions, costs):
            delta = self.q / cost
            for route in sol:
                for a, b in zip(route[:-1], route[1:]):
                    self.tau[a][b] += delta
                    self.tau[b][a] += delta

    def run(self, verbose=True):
        history = []
        for it in range(1, self.iterations + 1):
            sols, costs = [], []
            for _ in range(self.ants):
                sol, cost = self.construct_solution()
                if self.two_opt:
                    sol = [two_opt_route(r, self.dist) for r in sol]
                    cost = sum(route_cost(r, self.dist) for r in sol)
                sols.append(sol)
                costs.append(cost)

            min_idx = min(range(len(costs)), key=lambda i: costs[i])
            if costs[min_idx] < self.best_cost:
                self.best_cost = costs[min_idx]
                self.best_solution = sols[min_idx]

            self.update_pheromone(sols, costs)
            history.append(self.best_cost)

            if verbose and it % (self.iterations // 10 or 1) == 0:
                print(f"Iter {it}/{self.iterations}: best={self.best_cost:.2f}")

        return self.best_solution, self.best_cost, history


# --------------------- Візуалізація ---------------------
def plot_solution(inst, sol, cost):
    if plt is None:
        print("matplotlib не встановлено")
        return
    nodes = inst["nodes"]
    depot = inst["depot"]
    N = len(nodes)
    angles = {node: 2 * math.pi * i / N for i, node in enumerate(sorted(nodes))}
    pos = {node: (math.cos(angles[node]), math.sin(angles[node])) for node in nodes}
    plt.figure(figsize=(6, 6))
    for r in sol:
        xs = [pos[n][0] for n in r]
        ys = [pos[n][1] for n in r]
        plt.plot(xs, ys)
    for n in nodes:
        x, y = pos[n]
        plt.scatter(x, y)
        plt.text(x * 1.08, y * 1.08, f"{n}" + ("(D)" if n == depot else f"(d={inst['demand'].get(n,0)})"))
    plt.title(f"Simple ACO (cost={cost:.2f})")
    plt.axis("off")
    plt.show()


def animate_aco(inst, solver):
    if plt is None:
        print("matplotlib не встановлено — анімація недоступна")
        return

    nodes = inst["nodes"]
    depot = inst["depot"]
    N = len(nodes)

    angles = {node: 2 * math.pi * i / N for i, node in enumerate(sorted(nodes))}
    pos = {node: (math.cos(angles[node]), math.sin(angles[node])) for node in nodes}

    fig, ax = plt.subplots(figsize=(6,6))
    ax.set_title("ACO Route Animation")
    ax.axis("off")

    # точки
    for n in nodes:
        x, y = pos[n]
        ax.scatter(x, y, s=50)
        ax.text(x*1.08, y*1.08, f"{n}" + ("(D)" if n==depot else ""))

    #routes = solver.best_solution
    all_routes = []
    for _ in range(solver.ants):
        sol, _ = solver.construct_solution()
        all_routes.extend(sol)
    routes = all_routes

    lines = []
    ants = []

    # створюємо лінії і точки для кожної мурахи
    for route in routes:
        line, = ax.plot([], [], lw=2)
        ant, = ax.plot([], [], 'ro', markersize=5)
        lines.append(line)
        ants.append(ant)

    # підготовка “фреймів” для анімації
    anim_frames = []
    steps_per_segment = 15
    for route_idx, route in enumerate(routes):
        for a, b in zip(route[:-1], route[1:]):
            x1, y1 = pos[a]
            x2, y2 = pos[b]
            for t in range(steps_per_segment):
                xt = x1 + (x2 - x1) * (t / steps_per_segment)
                yt = y1 + (y2 - y1) * (t / steps_per_segment)
                anim_frames.append((route_idx, a, b, xt, yt))

    # словник для накопичення маршруту
    current_paths = [[] for _ in routes]

    def update(frame):
        route_idx, a, b, xt, yt = frame
        path = current_paths[route_idx]

        # додаємо початкову точку сегменту, якщо потрібно
        if not path or path[-1] != pos[a]:
            path.append(pos[a])

        # поточна позиція мурахи
        path.append((xt, yt))
        xs, ys = zip(*path)
        lines[route_idx].set_data(xs, ys)
        ants[route_idx].set_data([xt], [yt])

        return lines + ants

    anim = FuncAnimation(fig, update, frames=anim_frames, interval=60, repeat=False)
    plt.show()
    return anim



# --------------------- Запуск ---------------------
if __name__ == "__main__":
    inst = load_instance(INSTANCE_FILE)

    solver = SimpleACO_CVRP(inst, ants=ANTS, iterations=ITERATIONS,
                            alpha=ALPHA, beta=BETA, rho=RHO, q=Q,
                            two_opt=TWO_OPT, seed=SEED)

    start = time.time()
    sol, cost, hist = solver.run()
    end = time.time()

    print(f"\nНайкраща вартість: {cost:.3f} (час {end-start:.2f}s)")
    for i, r in enumerate(sol, 1):
        print(f"Маршрут {i}: {' -> '.join(map(str, r))}, вартість={route_cost(r, solver.dist):.2f}")

    plot_solution(inst, sol, cost)
    print("Запуск анімації...")
    animate_aco(inst, solver)
