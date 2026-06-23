import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial import KDTree
import scipy.linalg
from matplotlib.colors import Normalize
import matplotlib.cm as cm
# Параметры материала (Алюминий ГЦК)
E = 70e9  # Модуль Юнга, Па
nu = 0.33  # Коэффициент Пуассона
rho = 2700  # Плотность, кг/м^3
C11 = 108e9  # Па
C12 = 62e9  # Па
C44 = 28e9  # Па

tau_c = 20e6  # Начальное напряжение текучести, Па
gamma_0 = 1e-3  # Начальная скорость сдвига
n = 50  # Показатель степени в законе течения

b_vectors = np.array([
    [-1/np.sqrt(2), 1/np.sqrt(2), 0],
    [1/np.sqrt(2), 0, -1/np.sqrt(2)],
    [0, -1/np.sqrt(2), 1/np.sqrt(2)],

    [1/np.sqrt(2), 0, 1/np.sqrt(2)],
    [-1/np.sqrt(2), -1/np.sqrt(2), 0],
    [0, 1/np.sqrt(2), -1/np.sqrt(2)],

    [-1/np.sqrt(2), 0, 1/np.sqrt(2)],
    [0, -1/np.sqrt(2), -1/np.sqrt(2)],
    [1/np.sqrt(2), 1/np.sqrt(2), 0],

    [1/np.sqrt(2), -1/np.sqrt(2), 0],
    [-1/np.sqrt(2), 0, -1/np.sqrt(2)],
    [0, 1/np.sqrt(2), 1/np.sqrt(2)]
])


# Векторы нормали скольжения (n1, n2, n3) для каждой системы скольжения
n_vectors = np.array([
    [1/np.sqrt(3), 1/np.sqrt(3), 1/np.sqrt(3)],
    [1/np.sqrt(3), 1/np.sqrt(3), 1/np.sqrt(3)],
    [1/np.sqrt(3), 1/np.sqrt(3), 1/np.sqrt(3)],

    [-1/np.sqrt(3), 1/np.sqrt(3), 1/np.sqrt(3)],
    [-1/np.sqrt(3), 1/np.sqrt(3), 1/np.sqrt(3)],
    [-1/np.sqrt(3), 1/np.sqrt(3), 1/np.sqrt(3)],

    [1/np.sqrt(3), -1/np.sqrt(3), 1/np.sqrt(3)],
    [1/np.sqrt(3), -1/np.sqrt(3), 1/np.sqrt(3)],
    [1/np.sqrt(3), -1/np.sqrt(3), 1/np.sqrt(3)],

    [-1/np.sqrt(3), -1/np.sqrt(3), 1/np.sqrt(3)],
    [-1/np.sqrt(3), -1/np.sqrt(3), 1/np.sqrt(3)],
    [-1/np.sqrt(3), -1/np.sqrt(3), 1/np.sqrt(3)]
])


C = np.zeros((3, 3, 3, 3))
C[0, 0, 0, 0] = C[1, 1, 1, 1] = C[2, 2, 2, 2] = C11
C[0, 0, 1, 1] = C[1, 1, 0, 0] = C[1, 1, 2, 2] = C[2, 2, 1, 1] = C[0, 0, 2, 2] = C[2, 2, 0, 0] = C12
C[0, 1, 0, 1] = C[1, 0, 0, 1] = C[0, 1, 1, 0] = C[1, 0, 1, 0] = C[1, 2, 1, 2] = C[2, 1, 1, 2] = \
    C[1, 2, 2, 1] = C[2, 1, 2, 1] = C[2, 0, 2, 0] = C[0, 2, 2, 0] = C[0, 2, 0, 2] = C[2, 0, 0, 2] = C44



def find_neighbors(points, horizon):
    """
    Находит соседей для каждой частицы в заданном радиусе (horizon).

    Parameters:
        points (np.ndarray): Массив координат частиц формы (N, 3).
        horizon (float): Радиус взаимодействия.

    Returns:
        dict: Словарь, где ключи — индексы частиц, значения — списки индексов их соседей.
    """
    tree = KDTree(points)
    neighbors_dict = {}
    for i, point in enumerate(points):
        indices = tree.query_ball_point(point, horizon)
        indices.remove(i)  # Удаляем саму частицу из списка соседей
        neighbors_dict[i] = indices
    return neighbors_dict


def compute_shape_tensor(particles, neighbors_dict, weight_func=None):
    """
    Вычисляет тензор формы K для каждой частицы согласно уравнению (2):
    K(x) = ∫ w(||ξ||) (ξ ⊗ ξ) dV_x'

    Parameters:
        particles: List[Particle] (должны иметь x_ref)
        neighbors_dict: Dict[int, List[int]] (соседи каждой частицы)
        weight_func: Callable (по умолчанию w=1)
    """
    if weight_func is None:
        weight_func = lambda xi: 1.0

    for i, particle in enumerate(particles):
        K_i = np.zeros((3, 3))
        xi = particle.x_ref

        for j in neighbors_dict[i]:
            xi_j = particles[j].x_ref - xi
            wij = weight_func(np.linalg.norm(xi_j))
            K_i += wij * np.outer(xi_j, xi_j)

        particle.K = K_i


def compute_deformation_gradient(particles, neighbors_dict, weight_func=None):
    """
    Вычисляет градиент деформации F согласно уравнению (1):
    F(x,t) = [∫ w(||ξ||) (y' - y) ⊗ ξ dV_x'] K(x)^-1

    Parameters:
        particles: List[Particle] (должны иметь x_ref, x_curr, K)
        neighbors_dict: Dict[int, List[int]]
        weight_func: Callable (по умолчанию w=1)
    """
    if weight_func is None:
        weight_func = lambda xi: np.exp(-np.linalg.norm(xi))

    for i, particle in enumerate(particles):
        F_i = np.zeros((3, 3))
        xi, yi = particle.x_ref, particle.x_curr

        for j in neighbors_dict[i]:
            dy = particles[j].x_curr - yi
            xi_j = particles[j].x_ref - xi
            wij = weight_func(np.linalg.norm(xi_j))
            F_i += wij * np.outer(dy, xi_j)

        # Умножение на K^-1 с проверкой
        if np.linalg.det(particle.K) > 1e-10:
            particle.F = F_i @ np.linalg.inv(particle.K)
        else:
            particle.F = np.eye(3)  # Резервный вариант

def compute_force_state(particle, neighbor_pos, stress_P, weight_func=None):
    """
    Вычисляет силовую векторную функцию T[x,t]〈ξ〉 для одной связи.

    Parameters:
        particle (Particle): Частица с атрибутами K (тензор формы).
        neighbor_pos (np.ndarray): Референсная позиция соседа (x').
        stress_P (np.ndarray): Первый тензор Пиола–Кирхгофа P для частицы.
        weight_func (callable): Функция веса w(||ξ||). По умолчанию w=1.

    Returns:
        np.ndarray: Вектор силы T[x,t]〈ξ〉 (размерность 3x1).
    """
    if weight_func is None:
        weight_func = lambda xi: np.exp(-np.linalg.norm(xi))

    xi = neighbor_pos - particle.x_ref
    w = weight_func(np.linalg.norm(xi))

    # Проверка на вырожденность K
    if np.linalg.det(particle.K) > 1e-10:
        K_inv = np.linalg.inv(particle.K)
        force = w * stress_P @ K_inv @ xi
    else:
        force = np.zeros(3)  # Нулевая сила при вырожденном K
    return force


def compute_piola_kirchhoff_stress(particle):
    # Проверка и регуляризация F_p
    if np.linalg.det(particle.F_p) < 1e-10:
        F_e = particle.F
        particle.F_p = np.eye(3)
    else:
        F_p_reg = particle.F_p + 1e-8 * np.eye(3)
        F_e = particle.F @ np.linalg.inv(F_p_reg)

    E_e = 0.5 * (F_e.T @ F_e - np.eye(3))
    S = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    S[i, j] += C[i, j, k, l] * E_e[k, l]
    P = F_e @ S
    return P


def compute_forces(particles, neighbors_dict):
    """Вычисляем результирующие силы для всех частиц"""
    for i, p in enumerate(particles):
        p.force = np.zeros(3)  # Обнуляем силу
        P = compute_piola_kirchhoff_stress(p)  # Получаем тензор напряжений

        for j in neighbors_dict[i]:
            # Вычисляем силу взаимодействия между p и соседом j
            xj = particles[j].x_ref
            T_ij = compute_force_state(p, xj, P)
            p.force += T_ij

        # Добавляем внешнюю силу (если есть)
        if hasattr(p, 'external_force'):
            p.force += p.external_force


def apply_boundary_conditions(particles, bounds):
    """Применяем граничные условия"""
    for p in particles:
        # Закрепляем частицы в нижнем слое (z=0)
        if p.x_ref[2] <= bounds['zmin'] + 1e-6:
            p.x_curr = p.x_ref.copy()
            p.velocity = np.zeros(3)
            p.force = np.zeros(3)

        # Прикладываем силу к верхнему слою (z=max)
        if p.x_ref[2] >= bounds['zmax'] - 1e-6:
            p.external_force = np.array([0, 0, 1e10])  # Сила вдоль Z


def compute_resolved_shear_stress(particle, system_idx):
    """Вычисляет напряжение сдвига для заданной системы скольжения"""
    S = np.outer(b_vectors[system_idx], n_vectors[system_idx])  # Тензор Шмида
    tau = np.sum(particle.stress * S)  # Скалярное произведение
    return tau


def update_plastic_deformation(particle, dt):
    L_p = np.zeros((3, 3))
    for i in range(len(b_vectors)):
        tau = compute_resolved_shear_stress(particle, i)
        if abs(tau) > tau_c:
            d_gamma = gamma_0 * ((abs(tau) / tau_c) ** n) * np.sign(tau) * dt
            L_p += d_gamma * np.outer(b_vectors[i], n_vectors[i])

    # Масштабирование L_p
    max_val = np.max(np.abs(L_p))
    if max_val > 1e6:
        L_p = L_p / max_val * 1e6

    # Обновление F_p
    if np.linalg.norm(L_p) < 1e-10:
        return

    try:
        particle.F_p = scipy.linalg.expm(L_p * dt) @ particle.F_p
    except:
        particle.F_p = np.eye(3)



class Particle:
    def __init__(self, idx, x_ref, material):
        self.idx = idx               # Индекс частицы
        self.x_ref = x_ref           # Референсные координаты
        self.x_curr = x_ref.copy()   # Текущие координаты (y = x + u)
        self.displacement = np.zeros(3)
        self.velocity = np.zeros(3)
        self.acceleration = np.zeros(3)
        self.force = np.zeros(3)
        self.F = np.eye(3)           # Градиент деформации
        self.F_p = np.eye(3)         # Пластическая часть F
        self.stress = np.zeros((3,3))
        self.K = np.zeros((3,3))     # Тензор формы
        self.material = material     # Объект Material
        self.u_prev = x_ref.copy()  # Инициализация предыдущего перемещения (u_prev)

class Crystallite:
    def __init__(self, center, rotation_angle):
        self.center = center
        self.rotation_angle = rotation_angle


class Crystal:
    def __init__(self, size, num_crystallites, rotation_range):
        self.size = size
        self.num_crystallites = num_crystallites
        self.rotation_range = rotation_range
        self.crystallites = []
        self.create_crystallites()

    def create_crystallites(self):
        np.random.seed(50)
        centers = np.random.uniform(0, self.size, (self.num_crystallites, 3))
        rotation_angles = np.random.uniform(*self.rotation_range, self.num_crystallites)
        self.crystallites = [Crystallite(centers[i], rotation_angles[i]) for i in range(self.num_crystallites)]

    def get_rotation_angles(self, points):
        crystallite_labels = np.argmin(
            np.linalg.norm(points[:, None] - [c.center for c in self.crystallites], axis=2), axis=1)
        return np.array([self.crystallites[label].rotation_angle for label in crystallite_labels])


# Параметры модели
size = 20
num_crystallites = 2
rotation_range = (-25, 25)

# Создание кристалла и сетки точек
crystal = Crystal(size, num_crystallites, rotation_range)
x, y, z = np.meshgrid(np.linspace(0, size-1, size), np.linspace(0, size-1, size), np.linspace(0, size-1, size), indexing='ij')
points = np.column_stack((x.ravel(), y.ravel(), z.ravel()))

# Поиск соседей
h = np.linalg.norm(points[1] - points[0])  # Шаг сетки
horizon = 1 * h  # Радиус взаимодействия
neighbors = find_neighbors(points, horizon)
particles = [Particle(idx=i, x_ref=points[i], material='Al') for i in range(len(points))]
bounds = {'zmin': 0, 'zmax': size-1}
print(particles)

def visualize_crystal_cube(particles, crystallites, misorientations):
    """
    Визуализирует 3D кубик, где цвет частиц зависит от угла разориентации с осью z.

    particles: np.ndarray (N, 3) - координаты частиц
    crystallites: np.ndarray (N,) - индекс кристаллита для каждой частицы
    misorientations: np.ndarray (M,) - углы разориентации кристаллитов (в градусах)
    """

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')

    norm = Normalize(vmin=-25, vmax=25)
    cmap = cm.jet

    colors = [cmap(norm(misorientations[p.idx])) for p in particles]

    x = np.array([p.x_ref[0] for p in particles])
    y = np.array([p.x_ref[1] for p in particles])
    z = np.array([p.x_ref[2] for p in particles])

    ax.scatter(x, y, z, c=colors, marker='o', s=5)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('Поликристалл')

    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.6, aspect=20)
    cbar.set_label('Разориентация с осью Z (в градусах)')
    plt.show()

misorientations = crystal.get_rotation_angles(points)
#visualize_crystal_cube(particles, crystal.crystallites, misorientations)


def visualize_with_boundary_conditions(particles, bounds, force_direction=np.array([0, 0, 1])):
    """
    Визуализирует поликристалл с выделением закрепленной грани и стрелкой силы.
    Все свободные частицы - синие, закрепленные - красные.

    Parameters:
        particles: список объектов Particle
        bounds: словарь с границами {'zmin', 'zmax'}
        force_direction: направление силы (по умолчанию вдоль Z)
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Разделяем частицы на закрепленные и свободные
    fixed_particles = []
    free_particles = []
    for p in particles:
        if p.x_ref[2] <= bounds['zmin'] + 1e-6:
            fixed_particles.append(p)
        else:
            free_particles.append(p)

    # Визуализация свободных частиц (единый синий цвет)
    x_free = np.array([p.x_curr[0] for p in free_particles])
    y_free = np.array([p.x_curr[1] for p in free_particles])
    z_free = np.array([p.x_curr[2] for p in free_particles])

    ax.scatter(x_free, y_free, z_free, c='blue', s=5, alpha=0.7, label='Незакрепленные частицы')

    # Визуализация закрепленных частиц (красный цвет)
    x_fixed = np.array([p.x_curr[0] for p in fixed_particles])
    y_fixed = np.array([p.x_curr[1] for p in fixed_particles])
    z_fixed = np.array([p.x_curr[2] for p in fixed_particles])

    ax.scatter(x_fixed, y_fixed, z_fixed, c='red', s=10, label='Закрепленная грань')

    # Добавляем стрелку для силы
    force_center = np.array([size / 2, size / 2, bounds['zmax']])
    force_scale = size * 0.6
    ax.quiver(force_center[0], force_center[1], force_center[2],
              force_direction[0], force_direction[1], force_direction[2],
              length=force_scale, color='green', arrow_length_ratio=0.2,
              linewidth=2, label='Приложенная сила')

    # Настройки графика
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('Поликристалл с граничными условиями')
    ax.legend()

    plt.tight_layout()
    plt.show()


# Вызов функции визуализации
visualize_with_boundary_conditions(particles, bounds)
# NOVOE
sigma_u_values = []
epsilon_u_values = []
def run_simulation():
    dt = 1e-10
    n_steps = 10

    # Инициализация
    compute_shape_tensor(particles, neighbors)

    for step in range(n_steps):
        # 0. Обнуление напряжений и сил
        for p in particles:
            p.stress = np.zeros((3, 3))
            p.force = np.zeros(3)

        # 1. Граничные условия
        apply_boundary_conditions(particles, bounds)

        # 2. Градиент деформации
        compute_deformation_gradient(particles, neighbors)

        # 3. Напряжения и пластичность
        for p in particles:
            p.stress = compute_piola_kirchhoff_stress(p)
            update_plastic_deformation(p, dt)

        # 4. Силы
        compute_forces(particles, neighbors)

        # 5. Интегрирование
        for p in particles:
            if not np.allclose(p.x_ref[2], bounds['zmin']):  # Для незакрепленных
                p.acceleration = p.force / rho
                p.velocity += p.acceleration * dt
                p.x_curr += p.velocity * dt
                p.displacement = p.x_curr - p.x_ref

        """for p in particles:
            # Вычисляем ускорение как f/ρ
            p.acceleration = p.force / rho
            # Обновляем перемещение согласно формуле ADRS:
            # u_next = [2*dt²*f + 4*u_current + (c*dt - 2)*u_prev] / (2 + c*dt)
            u_current = p.x_curr.copy()
            u_next = (2 * dt ** 2 * p.acceleration + 4 * u_current + (1 * dt - 2) * p.u_prev) / (2 + 1 * dt)
            # Обновляем скорость с помощью центральной разностной аппроксимации:
            p.velocity = (u_next - p.u_prev) / (2 * dt)
            # Сохраняем текущее перемещение как предыдущий для следующего шага
            p.u_prev = u_current.copy()
            # Обновляем положение и вычисляем дислокацию
            p.x_curr = u_next.copy()
            p.displacement = p.x_curr - p.x_ref"""
        #print("stress", p.stress)
        #print("displacement", p.displacement)
        stress_total = 0
        strain_total = 0
        count = 0
        for p in particles:
            if np.isclose(p.x_ref[2], bounds['zmax']):  # только верхний слой
                s = np.sqrt(3 / 2 * np.tensordot(p.stress, p.stress.T, axes=2))
                strain_tensor = 0.5 * (p.F.T @ p.F - np.eye(3))
                e = np.sqrt(2 / 3 * np.tensordot(strain_tensor, strain_tensor.T, axes=2))
                stress_total += s
                strain_total += e
                count += 1

        if count > 0:
            sigma_u_values.append(stress_total / count)
            epsilon_u_values.append(strain_total / count)
        if step % 1 == 0:
            print(f"Step {step}, max displacement: {max(np.linalg.norm(p.x_curr - p.x_ref) for p in particles)}")

run_simulation()


def plot_deformation(particles):
    fig = plt.figure(figsize=(12, 6))

    # Вычисляем перемещения
    displacements = np.array([np.linalg.norm(p.x_curr - p.x_ref) for p in particles])

    # Начальная конфигурация
    ax1 = fig.add_subplot(121, projection='3d')
    sc1 = ax1.scatter(*zip(*[p.x_ref for p in particles]), c='blue', s=5)
    ax1.set_title('Initial Configuration')

    # Деформированная конфигурация
    ax2 = fig.add_subplot(122, projection='3d')
    sc2 = ax2.scatter(*zip(*[p.x_curr for p in particles]), c=displacements, cmap='viridis', s=5)
    ax2.set_title('Deformed Configuration')
    plt.colorbar(sc2, ax=ax2, label='Displacement magnitude')

    plt.tight_layout()
    plt.show()


def plot_stress(particles):
    stresses = np.array([np.linalg.norm(p.stress) for p in particles])
    z_pos = np.array([p.x_curr[2] for p in particles])

    plt.figure(figsize=(12, 6))
    sc = plt.scatter(z_pos, stresses, c=stresses, cmap='jet',
                     vmin=0, vmax=5e10)  # Фиксированный диапазон
    plt.colorbar(sc, label='Stress (Pa)')
    plt.xlabel('Z Position', fontsize=12)
    plt.ylabel('Stress Magnitude (Pa)', fontsize=12)
    plt.title('Stress Distribution along Z-axis', fontsize=14)
    plt.grid(True)
    plt.show()


plot_deformation(particles)
plot_stress(particles)

def plot_stress_strain_curve(particles):
    # Собираем данные для графика напряжения-деформация
    displacements = np.array([np.linalg.norm(p.x_curr - p.x_ref) for p in particles])  # Деформации
    stresses = np.array([np.linalg.norm(p.stress) for p in particles])  # Напряжения

    # Среднее значение напряжений и деформаций
    #avg_displacement = np.mean(displacements)
    #avg_stress = np.mean(stresses)
    #print(avg_displacement)
    #print(avg_stress)
    # Строим график
    plt.figure(figsize=(8, 6))
    plt.plot(displacements, stresses, label='Напряжение - Деформация', color='b')
    plt.xlabel('Деформация (м)', fontsize=12)
    plt.ylabel('Напряжение (Па)', fontsize=12)
    #plt.title(f'График напряжения-деформации\nСредняя деформация: {avg_displacement:.4e}, Среднее напряжение: {avg_stress:.4e}', fontsize=14)
    plt.grid(True)
    plt.legend()
    plt.show()


# Вызовем функцию для отображения графика напряжение-деформация
#plot_stress_strain_curve(particles)

plt.figure(figsize=(10, 5))
plt.plot(epsilon_u_values, sigma_u_values)
plt.xlabel('Интенсивность деформации')
plt.ylabel('Интенсивность напряжения (МПа)')
plt.title('Кривая напряжение-деформация с переходом в пластику')
plt.grid(True)
plt.show()


