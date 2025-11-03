import math, random, time, yaml
from collections import defaultdict
from matplotlib.animation import FuncAnimation

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None 


# --------------------- Налаштування ---------------------
INSTANCE_FILE = "example4.yaml"  # Шлях до YAML-файлу з інстансом задачі
ANTS = 5        # Кол-во муравьев (для анимации лучше меньше)
ITERATIONS = 10  # Кол-во итераций ACO (для анимации лучше меньше)
ALPHA = 1.0       # Вага феромону у виборі наступної точки
BETA = 3.0        # Вага видимості (1/відстань) у виборі наступної точки
RHO = 0.1         # Коефіцієнт випаровування феромону
Q = 100           # Коефіцієнт для кількості феромону, що відкладається
SEED = None       # Якщо хочеш відтворюваність — постав 42, інакше None
TWO_OPT = True    # Використовувати локальну оптимізацію 2-opt


# --------------------- Завантаження інстансу (виправлений) ---------------------
def load_instance(path):
    with open(path, "r", encoding="utf-8") as f:
        inst = yaml.safe_load(f)
    
    inst["depot"] = int(inst.get("depot", 0))
    inst["capacity"] = int(inst["capacity"])
    inst["demand"] = {int(k): int(v) for k, v in inst.get("demand", {}).items()}

    nodes = sorted({inst["depot"]} | set(inst["demand"].keys()))
    n = max(nodes) + 1

    # Ініціалізація матриці inf
    dist = [[float("inf")] * n for _ in range(n)]
    for i in range(n):
        dist[i][i] = 0.0

    # Заповнюємо те, що є в YAML
    for i_key, row in inst.get("dist", {}).items():
        i = int(i_key)
        for j_key, d in row.items():
            j = int(j_key)
            dist[i][j] = float(d)

    # Симетризуємо: якщо i->j задано, але j->i не задано, копіюємо
    for i in range(n):
        for j in range(n):
            if dist[i][j] != float("inf") and dist[j][i] == float("inf"):
                dist[j][i] = dist[i][j]

    inst["n"] = n
    inst["nodes"] = nodes
    inst["dist_matrix"] = dist
    return inst


# --------------------- Допоміжні функції ---------------------
def route_cost(route, dist):
    c = 0.0
    for a, b in zip(route[:-1], route[1:]):
        d = dist[a][b]
        if d == float("inf"):
            return float("inf")
        c += d
    return c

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
        # eta: якщо dist==0 або inf -> 0
        self.eta = [[(1.0 / self.dist[i][j]) if (self.dist[i][j] not in (0.0, float("inf"))) else 0.0
                     for j in range(self.n)] for i in range(self.n)]
        
        self.best_cost = float("inf")
        self.best_solution = None

        self.seed = seed
        if seed is not None:
            random.seed(seed)

    def construct_solution(self):
        """
        Побудова одного набору маршрутів (одна мурашина = повне розбиття на маршрути)
        Повертає (routes, total_cost) — total_cost == inf якщо є ребро без шляху.
        """
        unvisited_master = set(self.customers)
        routes = []
        total_cost = 0.0

        while unvisited_master:
            cur = self.depot
            cap_left = self.capacity
            route = [self.depot]

            while True:
                # кандидати, які влазять в залишок ємності
                candidates = [c for c in unvisited_master if self.demand.get(c, 0) <= cap_left]
                if not candidates:
                    break

                # відкидаємо кандидатів, до яких немає шляху з cur
                finite_cands = [c for c in candidates if self.dist[cur][c] != float("inf")]
                if not finite_cands:
                    # якщо до жодного кандидата немає прямого шляху — виходимо з циклу маршруту
                    break

                # обчислюємо ваги
                probs = []
                for j in finite_cands:
                    tau = self.tau[cur][j]
                    eta = self.eta[cur][j]
                    probs.append((j, (tau ** self.alpha) * (eta ** self.beta)))

                denom = sum(val for _, val in probs)

                if denom == 0:
                    # Жадібний fallback: вибрати найкоротший серед finite_cands
                    j = min(finite_cands, key=lambda x: self.dist[cur][x])
                else:
                    r = random.random() * denom
                    s = 0.0
                    j = None
                    for cand, val in probs:
                        s += val
                        if s >= r:
                            j = cand
                            break
                    if j is None:
                        j = probs[-1][0]

                # додаємо вибраного вузла
                route.append(j)
                d = self.dist[cur][j]
                if d == float("inf"):
                    # повинно бути захищено раніше; тут додатково виводимо inf cost
                    total_cost = float("inf")
                    cap_left -= self.demand.get(j, 0)
                    unvisited_master.discard(j)
                    cur = j
                    continue

                total_cost += d
                cap_left -= self.demand.get(j, 0)
                unvisited_master.remove(j)
                cur = j

            # повернення на депо
            if self.dist[cur][self.depot] == float("inf"):
                # немає шляху назад — помилка для цього маршруту
                total_cost = float("inf")
                route.append(self.depot)  # все одно додаємо, щоб маршрут структурно був валідний
            else:
                route.append(self.depot)
                total_cost += self.dist[cur][self.depot]

            routes.append(route)

        return routes, total_cost

    def deterministic_greedy_solution(self):
        """
        Простий deterministic nearest-neighbour fallback (без феромону),
        повертає (routes, cost)
        """
        unvisited_master = set(self.customers)
        routes = []
        total_cost = 0.0

        while unvisited_master:
            cur = self.depot
            cap_left = self.capacity
            route = [self.depot]

            while True:
                candidates = [c for c in unvisited_master if self.demand.get(c, 0) <= cap_left]
                finite_cands = [c for c in candidates if self.dist[cur][c] != float("inf")]
                if not finite_cands:
                    break
                j = min(finite_cands, key=lambda x: self.dist[cur][x])
                route.append(j)
                total_cost += self.dist[cur][j]
                cap_left -= self.demand.get(j, 0)
                unvisited_master.remove(j)
                cur = j

            if self.dist[cur][self.depot] == float("inf"):
                total_cost = float("inf")
                route.append(self.depot)
            else:
                route.append(self.depot)
                total_cost += self.dist[cur][self.depot]

            routes.append(route)

        return routes, total_cost

    def update_pheromone(self, solutions, costs):
        # випаровування
        for i in range(self.n):
            for j in range(self.n):
                self.tau[i][j] *= (1 - self.rho)

        # додаємо феромон тільки для коректних рішень (cost finite and > 0)
        for sol, cost in zip(solutions, costs):
            if cost == 0 or cost == float("inf"):
                continue
            delta = self.q / cost
            for route in sol:
                for a, b in zip(route[:-1], route[1:]):
                    # уникаємо оновлення для ребер з inf
                    if self.dist[a][b] == float("inf"):
                        continue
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

            # вибираємо найкращий серед скінченних рішень
            finite = [(s, c) for s, c in zip(sols, costs) if c != float("inf")]
            if finite:
                min_sol, min_cost = min(finite, key=lambda sc: sc[1])
                if min_cost < self.best_cost:
                    self.best_cost = min_cost
                    self.best_solution = min_sol
            else:
                # Якщо всі cost == inf — спробуємо deterministic greedy fallback
                fallback_sol, fallback_cost = self.deterministic_greedy_solution()
                if fallback_cost != float("inf") and fallback_cost < self.best_cost:
                    self.best_cost = fallback_cost
                    self.best_solution = fallback_sol
                # else — нічого не робимо, залишаємо best як є (може бути inf або попереднє)

            # Оновлюємо феромон на базі всіх мурашиних рішень (update_pheromone вже ігнорує inf)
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
    for _ in range(max(1, solver.ants)):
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
    steps_per_segment = 5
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

    if sol is None or cost == float("inf"):
        print("❌ Рішення не знайдено — перевір матрицю dist у YAML (вона має бути симетричною або повною).")
        # Додатково запропонуємо deterministic fallback
        fb_sol, fb_cost = solver.deterministic_greedy_solution()
        if fb_cost != float("inf"):
            print("Але знайдено детерміністичне жадібне рішення (fallback):")
            sol = fb_sol
            cost = fb_cost
        else:
            exit()

    for i, r in enumerate(sol, 1):
        print(f"Маршрут {i}: {' -> '.join(map(str, r))}, вартість={route_cost(r, solver.dist):.2f}")

    plot_solution(inst, sol, cost)
    print("Запуск анімації...")
    animate_aco(inst, solver)
