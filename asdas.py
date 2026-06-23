import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial import KDTree
import scipy.linalg
from matplotlib.colors import Normalize
import matplotlib.cm as cm
from numba import njit
import time

# ==========================================
# 1. ПАРАМЕТРЫ МАТЕРИАЛА И МОДЕЛИ (Al ГЦК)
# ==========================================
rho = 2700.0  # Плотность, кг/м^3
C11 = 108e9  # Па
C12 = 62e9  # Па
C44 = 28e9  # Па

tau_c = 20e6  # Начальное напряжение текучести, Па
gamma_0 = 1e-3  # Начальная скорость сдвига (откорректирована для численной стабильности)
n_exponent = 10.0  # Показатель степени в законе течения (типичный для стадий деформации)

# Эквивалентный изотропный модуль для оценки CFL шага
E_max = C11

# Глобальные базовые векторы систем скольжения ГЦК (111)<110>
b_global = np.array([
    [-1, 1, 0], [1, 0, -1], [0, -1, 1], [1, 0, 1], [-1, -1, 0], [0, 1, -1],
    [-1, 0, 1], [0, -1, -1], [1, 1, 0], [1, -1, 0], [-1, 0, -1], [0, 1, 1]
], dtype=np.float64)
for i in range(12): b_global[i] /= np.linalg.norm(b_global[i])

n_global = np.array([
    [1, 1, 1], [1, 1, 1], [1, 1, 1], [-1, 1, 1], [-1, 1, 1], [-1, 1, 1],
    [1, -1, 1], [1, -1, 1], [1, -1, 1], [-1, -1, 1], [-1, -1, 1], [-1, -1, 1]
], dtype=np.float64)
for i in range(12): n_global[i] /= np.linalg.norm(n_global[i])

# Четвертый ранг тензора упругости анизотропного кристалла
C = np.zeros((3, 3, 3, 3))
for i in range(3):
    for j in range(3):
        if i == j:
            C[i, i, i, i] = C11
            for k in range(3):
                if k != i: C[i, i, k, k] = C12
        else:
            C[i, j, i, j] = C44


# ==========================================
# 2. ОПТИМИЗИРОВАННЫЕ NUMBA-ФУНКЦИИ
# ==========================================
@njit
def rotate_elastic_tensor(C, R):
    C_rotated = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    for p in range(3):
                        for q in range(3):
                            for r in range(3):
                                for s in range(3):
                                    C_rotated[i, j, k, l] += R[p, i] * R[q, j] * R[r, k] * R[s, l] * C[p, q, r, s]
    return C_rotated


@njit
def compute_force_state_single(P, K_inv, xi, xi_norm):
    # Весовая функция интегрирована внутрь
    wij = np.exp(-(xi_norm) ** 2)
    return wij * (P @ K_inv @ xi)


@njit
def compute_shear_stress_numba(stress, b_rot, n_rot):
    tau = np.zeros(12)
    for k in range(12):
        S = np.outer(b_rot[k], n_rot[k])
        tau[k] = np.sum(stress * S)
    return tau


@njit
def compute_L_p_numba(stress, b_vec, n_vec, tau_c, gamma_0, n_exp):
    tau = compute_shear_stress_numba(stress, b_vec, n_vec)
    L_p = np.zeros((3, 3))
    for k in range(12):
        if abs(tau[k]) > tau_c:
            d_gamma = gamma_0 * (abs(tau[k]) / tau_c) ** n_exp * np.sign(tau[k])
            L_p += d_gamma * np.outer(b_vec[k], n_vec[k])
    return L_p


def visualize_model_stages(particles, size):
    """
    Очищенная визуализация: сплошные гладкие шары без сеток.
    Третий график показывает РЕАЛЬНОЕ конечное положение с исходным цветом зерен.
    """
    fig = plt.subplots(1, 3, figsize=(18, 5.5), subplot_kw={'projection': '3d'})[0]

    # Подготовка данных
    angles = np.array([p.rotation_angle for p in particles])

    # Настройка сплошного цвета по ориентациям (как на первом графике)
    norm_ang = Normalize(vmin=angles.min(), vmax=angles.max())
    cmap_ang = cm.get_cmap('jet')

    # Генерация геометрии гладкой сферы (увеличим шаги до 20 для гладкости)
    u = np.linspace(0, 2 * np.pi, 20)
    v = np.linspace(0, np.pi, 20)
    xs_base = np.outer(np.cos(u), np.sin(v))
    ys_base = np.outer(np.sin(u), np.sin(v))
    zs_base = np.outer(np.ones(np.size(u)), np.cos(v))

    r_particle = 0.45  # Оптимальный радиус для плотной упаковки куба 7х7х7
    z_min_bound = 0.0
    z_max_bound = size - 1.0

    # ====================================================
    # ГРАФИК 1: НАЧАЛЬНАЯ КОНФИГУРАЦИЯ
    # ====================================================
    ax1 = fig.axes[0]
    for p, ang in zip(particles, angles):
        color = cmap_ang(norm_ang(ang))
        xs = r_particle * xs_base + p.x_ref[0]
        ys = r_particle * ys_base + p.x_ref[1]
        zs = r_particle * zs_base + p.x_ref[2]
        # Магия гладкости: rstride=1, cstride=1 и antialiased=False убирают сетку
        ax1.plot_surface(xs, ys, zs, color=color, rstride=1, cstride=1,
                         antialiased=False, shade=True)

    ax1.set_title('1. Начальная конфигурация\n(Цвет: текстура зерен)', fontsize=10, fontweight='bold')

    # ====================================================
    # ГРАФИК 2: ГРАНИЧНЫЕ УСЛОВИЯ
    # ====================================================
    ax2 = fig.axes[1]
    for p in particles:
        if p.x_ref[2] <= z_min_bound:
            color = 'blue'  # Нижняя заделка
            r_p = 0.45
            alpha = 1.0
        elif p.x_ref[2] >= z_max_bound:
            color = 'red'  # Верхнее растяжение
            r_p = 0.45
            alpha = 1.0
        else:
            color = '#E0E0E0'  # Внутренние узлы (светло-серый)
            r_p = 0.40
            alpha = 0.9

        xs = r_p * xs_base + p.x_ref[0]
        ys = r_p * ys_base + p.x_ref[1]
        zs = r_p * zs_base + p.x_ref[2]
        ax2.plot_surface(xs, ys, zs, color=color, rstride=1, cstride=1,
                         antialiased=False, shade=True, alpha=alpha)

    ax2.set_title('2. Граничные условия\n(Синий: заделка, Красный: растяжение)', fontsize=10, fontweight='bold')

    # ====================================================
    # ГРАФИК 3: КОНЕЧНОЕ ПОЛОЖЕНИЕ (РЕАЛЬНЫЙ СДВИГ И ВЫТЯГИВАНИЕ)
    # ====================================================
    ax3 = fig.axes[2]
    for p, ang in zip(particles, angles):
        color = cmap_ang(norm_ang(ang))
        # Отрисовка в ТЕКУЩИХ координатах x_curr
        xs = r_particle * xs_base + p.x_curr[0]
        ys = r_particle * ys_base + p.x_curr[1]
        zs = r_particle * zs_base + p.x_curr[2]
        ax3.plot_surface(xs, ys, zs, color=color, rstride=1, cstride=1,
                         antialiased=False, shade=True)

    ax3.set_title('3. Конечная конфигурация\n(Реальное смещение частиц)', fontsize=10, fontweight='bold')

    # Единое оформление и масштабы осей
    for ax in fig.axes[:3]:
        ax.set_xlabel('X', fontsize=8)
        ax.set_ylabel('Y', fontsize=8)
        ax.set_zlabel('Z', fontsize=8)

        ax.set_xlim(-0.5, size - 0.5)
        ax.set_ylim(-0.5, size - 0.5)
        # Даем запас по Z сверху, чтобы уехавшие ряды не упирались в потолок графика
        ax.set_zlim(-0.5, size + 1.5)

        ax.view_init(elev=15, azim=35)
        ax.set_box_aspect([1, 1, 1.2])  # Слегка вытягиваем бокс по Z для наглядности

    plt.tight_layout()
    plt.show()

# ==========================================
# 3. КЛАССЫ СТРУКТУРЫ ДАННЫХ
# ==========================================
class Particle:
    def __init__(self, idx, x_ref, rotation_angle):
        self.idx = idx
        self.x_ref = x_ref
        self.x_curr = x_ref.copy()
        self.u_curr = np.zeros(3)
        self.u_prev = np.zeros(3)
        self.force = np.zeros(3)
        self.F = np.eye(3)
        self.F_p = np.eye(3)
        self.K_tensor = np.zeros((3, 3))
        self.stress = np.zeros((3, 3))
        self.rotation_angle = rotation_angle

        # Поворот структуры зерен
        theta = np.radians(rotation_angle)
        self.R = np.array([
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1]
        ])
        self.b_rot = (self.R @ b_global.T).T
        self.n_rot = (self.R @ n_global.T).T
        self.C_rot = rotate_elastic_tensor(C, self.R)


# ==========================================
# 4. ИНИЦИАЛИЗАЦИЯ ГЕОМЕТРИИ
# ==========================================
size = 7  # Уменьшим размер куба для ускорения демонстрационного расчета
np.random.seed(42)
x, y, z = np.meshgrid(np.linspace(0, size - 1, size), np.linspace(0, size - 1, size), np.linspace(0, size - 1, size),
                      indexing='ij')
points = np.column_stack((x.ravel(), y.ravel(), z.ravel()))

# Генерация текстуры зерен (псевдо-Вороной)
num_crystallites = 20
centers = np.random.uniform(0, size, (num_crystallites, 3))
angles = np.random.uniform(-25, 25, num_crystallites)
labels = np.argmin(np.linalg.norm(points[:, None] - centers, axis=2), axis=1)
misorientations = angles[labels]

h = np.linalg.norm(points[1] - points[0])
horizon = 1.6 * h
particles = [Particle(i, points[i], misorientations[i]) for i in range(len(points))]

# Поиск соседей через KD-Дерево
tree = KDTree(points)
neighbors_dict = {i: tree.query_ball_point(p.x_ref, horizon) for i, p in enumerate(particles)}
for i in neighbors_dict: neighbors_dict[i].remove(i)

# Пре-расчет тензора формы K (он константен в отсчетной конфигурации)
for p in particles:
    K_i = np.zeros((3, 3))
    for j in neighbors_dict[p.idx]:
        xi = particles[j].x_ref - p.x_ref
        wij = np.exp(-(np.linalg.norm(xi)) ** 2)
        K_i += wij * np.outer(xi, xi) * (h ** 3)
    p.K_tensor = K_i


# ==========================================
# 5. ГЛАВНЫЙ ЦИКЛ СИМУЛЯЦИИ (ADRS БЕЗ ЗАВИСАНИЙ)
# ==========================================
def run_simulation(particles, neighbors_dict, steps=300):
    # Строгий консервативный шаг по времени (условие Куранта)
    dt = (0.4 * h) / np.sqrt(E_max / rho)
    print(f"Стабильный шаг времени (CFL): {dt:.3e} с")

    # Глобальный коэффициент затухания для ADRS (динамической релаксации)
    damping_c = 1.5 / dt

    sigma_history = []
    epsilon_history = []

    z_min_bound = 0.0
    z_max_bound = size - 1.0

    start_time = time.time()

    for step in range(steps):
        # Шаг 1. Расчет градиентов деформации F
        for p in particles:
            F_i = np.zeros((3, 3))
            for j in neighbors_dict[p.idx]:
                dy = particles[j].x_curr - p.x_curr
                xi = particles[j].x_ref - p.x_ref
                wij = np.exp(-(np.linalg.norm(xi)) ** 2)
                F_i += wij * np.outer(dy, xi) * (h ** 3)
            p.F = F_i @ np.linalg.inv(p.K_tensor)

        # Шаг 2. Обновление пластики и расчет упругих напряжений
        for p in particles:
            # Упругая часть деформации
            F_e = p.F @ np.linalg.inv(p.F_p)
            E_e = 0.5 * (F_e.T @ F_e - np.eye(3))

            # Напряжение второго рода Пиола-Кирхгофа S = C : E_e
            S = np.zeros((3, 3))
            for i in range(3):
                for j in range(3):
                    for k in range(3):
                        for l in range(3):
                            S[i, j] += p.C_rot[i, j, k, l] * E_e[k, l]

            # Первый тензор Пиола-Кирхгофа P = F_e * S
            p.stress = F_e @ S

            # Эволюция пластического течения
            L_p = compute_L_p_numba(p.stress, p.b_rot, p.n_rot, tau_c, gamma_0, n_exponent)
            p.F_p = (np.eye(3) + L_p * dt) @ p.F_p

        # Шаг 3. Расчет внутренних сил
        # Сначала считаем векторы парных сил взаимодействия
        force_states = {}
        for p in particles:
            K_inv = np.linalg.inv(p.K_tensor)
            for j in neighbors_dict[p.idx]:
                xi = particles[j].x_ref - p.x_ref
                xi_norm = np.linalg.norm(xi)
                # Расчет силового состояния по формуле (4) статьи
                force_states[(p.idx, j)] = compute_force_state_single(p.stress, K_inv, xi, xi_norm)

        # Интегрирование сил по горизонту
        for p in particles:
            p.force = np.zeros(3)
            # Внутренние силы
            for j in neighbors_dict[p.idx]:
                p.force += (force_states[(p.idx, j)] - force_states[(j, p.idx)]) * (h ** 3)

        # Шаг 4. Численное интегрирование уравнений движения (ADRS схема)
        for p in particles:
            # Граничные условия
            if p.x_ref[2] <= z_min_bound:
                # Жесткая заделка снизу
                p.u_curr = np.zeros(3)
            elif p.x_ref[2] >= z_max_bound:
                # Кинематическое растяжение сверху
                p.u_curr = np.array([0.0, 0.0, 0.04 * (step / steps)])
            else:
                # Внутренние свободные узлы по схеме релаксации
                u_next = (2.0 * p.u_curr - p.u_prev + (dt ** 2 / rho) * p.force + 0.5 * damping_c * dt * p.u_prev) / (
                            1.0 + 0.5 * damping_c * dt)
                p.u_prev = p.u_curr.copy()
                p.u_curr = u_next

            # Обновление текущей геометрии
            p.x_curr = p.x_ref + p.u_curr

        # Статистика гомогенизированных макронапряжений/деформаций
        sigma_vm = []
        epsilon_vm = []
        for p in particles:
            dev_stress = p.stress - np.trace(p.stress) / 3.0 * np.eye(3)
            sigma_vm.append(np.sqrt(3.0 / 2.0 * np.sum(dev_stress ** 2)))
            E_total = 0.5 * (p.F.T @ p.F - np.eye(3))
            epsilon_vm.append(np.sqrt(2.0 / 3.0 * np.sum(E_total ** 2)))

        sigma_history.append(np.mean(sigma_vm) / 1e6)
        epsilon_history.append(np.mean(epsilon_vm))

        if step % 20 == 0:
            print(f"Шаг {step}/{steps} выполнен успешно. Среднее напряжение: {sigma_history[-1]:.2f} МПа")

    print(f"Расчет завершен за {time.time() - start_time:.2f} сек.")
    return epsilon_history, sigma_history


# Запуск
eps_hist, sig_hist = run_simulation(particles, neighbors_dict, steps=600)
#visualize_model_stages(particles, size)
# Построение итогового графика деформирования
plt.figure(figsize=(7, 4))
plt.plot(eps_hist, sig_hist, 'r-', linewidth=2)
plt.xlabel('Интенсивность деформации')
plt.ylabel('Интенсивность напряжения, МПа')
plt.title('Кривая деформирования поликристалла Алюминия')
plt.grid(True, linestyle='--')
plt.legend()
plt.show()