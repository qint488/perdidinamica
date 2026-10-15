import time

import matplotlib.pyplot as plt
import numpy as np
from numba import njit
from scipy.spatial import KDTree


# ============================================================
# ПАРАМЕТРЫ МАТЕРИАЛА
# ============================================================

RHO = 7800.0  # плотность стали, кг/м^3

# Феррит (ОЦК)
C11_FERRITE = 230e9
C12_FERRITE = 135e9
C44_FERRITE = 115e9
TAU_C_FERRITE = 150e6

# Направления скольжения феррита
B_BCC = np.array([
    [1, 1, 1], [1, 1, 1],
    [1, 1, -1], [1, 1, -1],
    [1, -1, 1], [1, -1, 1],
    [-1, 1, 1], [-1, 1, 1],
    [1, -1, -1], [1, -1, -1],
    [-1, 1, -1], [-1, 1, -1]
], dtype=np.float64)

N_BCC = np.array([
    [1, -1, 0], [1, 0, -1],
    [1, -1, 0], [0, 1, 1],
    [1, 1, 0], [0, 1, 1],
    [1, 1, 0], [1, 0, 1],
    [1, 1, 0], [1, 0, -1],
    [1, 1, 0], [0, 1, 1]
], dtype=np.float64)


# Аустенит (ГЦК)
C11_AUSTENITE = 198e9
C12_AUSTENITE = 125e9
C44_AUSTENITE = 122e9
TAU_C_AUSTENITE = 100e6

# Направления скольжения аустенита
B_FCC = np.array([
    [-1, 1, 0], [1, 0, -1],
    [0, -1, 1], [1, 0, 1],
    [-1, -1, 0],[0, 1, -1],
    [-1, 0, 1], [0, -1, -1],
    [1, 1, 0], [1, -1, 0],
    [-1, 0, -1],[0, 1, 1]
], dtype=np.float64)

N_FCC = np.array([
    [1, 1, 1], [1, 1, 1],
    [1, 1, 1], [-1, 1, 1],
    [-1, 1, 1], [-1, 1, 1],
    [1, -1, 1], [1, -1, 1],
    [1, -1, 1], [-1, -1, 1],
    [-1, -1, 1], [-1, -1, 1]
], dtype=np.float64)


# Параметры закона пластического течения
GAMMA_0 = 2e-5
N_EXPONENT = 20.0


# Нормируем направления скольжения.
for i in range(12):
    B_BCC[i] /= np.linalg.norm(B_BCC[i])
    N_BCC[i] /= np.linalg.norm(N_BCC[i])

    B_FCC[i] /= np.linalg.norm(B_FCC[i])
    N_FCC[i] /= np.linalg.norm(N_FCC[i])


# ============================================================
# УПРУГИЕ СВОЙСТВА
# ============================================================

def build_elastic_tensor(c11, c12, c44):
    """Создаёт тензор упругих констант для кубического материала."""

    tensor = np.zeros((3, 3, 3, 3))

    for i in range(3):
        for j in range(3):
            if i == j:
                tensor[i, i, i, i] = c11

                for k in range(3):
                    if k != i:
                        tensor[i, i, k, k] = c12

            else:
                tensor[i, j, i, j] = c44

    return tensor


FERRITE_ELASTIC_TENSOR = build_elastic_tensor(
    C11_FERRITE,
    C12_FERRITE,
    C44_FERRITE
)

AUSTENITE_ELASTIC_TENSOR = build_elastic_tensor(
    C11_AUSTENITE,
    C12_AUSTENITE,
    C44_AUSTENITE
)


@njit
def rotate_elastic_tensor(tensor, rotation):
    """Поворачивает тензор упругих констант в соответствии с ориентацией зерна."""

    rotated = np.zeros((3, 3, 3, 3))

    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    for p in range(3):
                        for q in range(3):
                            for r in range(3):
                                for s in range(3):
                                    rotated[i, j, k, l] += (rotation[p, i] * rotation[q, j] * rotation[r, k] * rotation[s, l] * tensor[p, q, r, s])

    return rotated


# ============================================================
# ПЕРИДИНАМИЧЕСКИЕ И ПЛАСТИЧЕСКИЕ РАСЧЁТЫ
# ============================================================

@njit
def compute_interparticle_force(stress_i, stress_j, K_inv_i, K_inv_j, xi, xi_norm, is_broken):
    """
    Вычисляет взаимодействие между двумя частицами.

    Разрушенная связь не передаёт усилие.
    """

    if is_broken:
        return np.zeros(3)

    weight = np.exp(-(xi_norm ** 2))

    force_i = weight * (stress_i @ K_inv_i @ xi)
    force_j = weight * (stress_j @ K_inv_j @ xi)

    return 0.5 * (force_i + force_j)


@njit
def compute_plastic_velocity_gradient(stress, slip_directions, slip_normals, critical_stress, gamma_0, exponent):
    """Вычисляет пластический градиент скорости по системам скольжения."""

    plastic_gradient = np.zeros((3, 3))

    for system in range(12):
        slip_tensor = np.outer(slip_directions[system],slip_normals[system])

        resolved_stress = np.sum(stress * slip_tensor)

        if abs(resolved_stress) > critical_stress:
            plastic_rate = (
                gamma_0
                * (abs(resolved_stress) / critical_stress) ** exponent
                * np.sign(resolved_stress)
            )

            plastic_gradient += plastic_rate * slip_tensor

    return plastic_gradient


# ============================================================
# ЧАСТИЦА
# ============================================================

class Particle:
    """
    Одна материальная частица бикристалла.

    phase_id:
        0 — феррит,
        1 — аустенит.
    """

    FERRITE = 0
    AUSTENITE = 1

    def __init__(self, index, reference_position, phase_id, orientation):
        self.index = index
        self.x_ref = np.array(reference_position, dtype=np.float64)
        self.x_curr = self.x_ref.copy()

        self.phase_id = phase_id

        # Перемещения
        self.u_curr = np.zeros(3)
        self.u_prev = np.zeros(3)

        # Силы
        self.force = np.zeros(3)

        # Деформация
        self.F = np.eye(3)
        self.F_p = np.eye(3)

        # Тензор формы и его обратный
        self.K_tensor = np.zeros((3, 3))
        self.K_inv = np.zeros((3, 3))

        # Напряжение
        self.stress = np.zeros((3, 3))

        # Матрица ориентации зерна
        angle = np.radians(orientation)

        self.R = np.array([
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0]
        ])

        # Выбираем кристаллические параметры в зависимости от фазы.
        if phase_id == self.FERRITE:
            self.b = (self.R @ B_BCC.T).T
            self.n = (self.R @ N_BCC.T).T

            self.elastic_tensor = rotate_elastic_tensor(
                FERRITE_ELASTIC_TENSOR,
                self.R
            )

            self.critical_stress = TAU_C_FERRITE

        else:
            self.b = (self.R @ B_FCC.T).T
            self.n = (self.R @ N_FCC.T).T

            self.elastic_tensor = rotate_elastic_tensor(
                AUSTENITE_ELASTIC_TENSOR,
                self.R
            )

            self.critical_stress = TAU_C_AUSTENITE


# ============================================================
# БИКРИСТАЛЛ
# ============================================================

class PeridynamicBicrystal:

    def __init__(
        self,
        n_ferrite_x = 3,
        n_austenite_x = 3,
        n_y = 4,
        n_z = 4,
        spacing = 1.0,
        horizon_factor = 2
    ):
        self.spacing = spacing
        self.volume = spacing ** 3

        # Горизонт взаимодействия.
        self.horizon = horizon_factor * spacing + 0.01

        self.z_max = (n_z - 1) * spacing

        self.particles = []

        # --------------------------------------------------------
        # Создание регулярной решётки частиц
        # --------------------------------------------------------

        total_x = n_ferrite_x + n_austenite_x

        ix, iy, iz = np.meshgrid(
            np.arange(total_x),
            np.arange(n_y),
            np.arange(n_z),
            indexing="ij"
        )

        points = np.column_stack((
            ix.ravel() * spacing,
            iy.ravel() * spacing,
            iz.ravel() * spacing
        ))

        x_indices = ix.ravel()

        for index, point in enumerate(points):
            phase = (
                Particle.FERRITE
                if x_indices[index] < n_ferrite_x
                else Particle.AUSTENITE
            )

            # Ориентации двух фаз.
            orientation = -10.0 if phase == Particle.FERRITE else 15.0

            self.particles.append(
                Particle(
                    index,
                    point,
                    phase,
                    orientation
                )
            )
        # --------------------------------------------------------
        # Поиск соседей
        # --------------------------------------------------------

        tree = KDTree(points)
        self.neighbors = {}

        for particle in self.particles:
            neighbor_indices = tree.query_ball_point(
                particle.x_ref,
                self.horizon
            )

            neighbor_indices.remove(particle.index)

            self.neighbors[particle.index] = neighbor_indices

        # --------------------------------------------------------
        # Тензор формы для каждой частицы
        # --------------------------------------------------------

        for particle in self.particles:
            K = np.zeros((3, 3))

            for neighbor_index in self.neighbors[particle.index]:
                neighbor = self.particles[neighbor_index]

                xi = neighbor.x_ref - particle.x_ref
                distance = np.linalg.norm(xi)

                weight = np.exp(-(distance ** 2))

                K += (
                    weight
                    * np.outer(xi, xi)
                    * self.volume
                )

            particle.K_tensor = K
            particle.K_inv = np.linalg.inv(K)

        # --------------------------------------------------------
        # Критические деформации разрушения связей
        # --------------------------------------------------------

        self.critical_stretch_ferrite = 0.04
        self.critical_stretch_austenite = 0.06
        self.critical_stretch_interface = 0.005

        # --------------------------------------------------------
        # Состояние связей.
        #
        # Ключ хранится только в одном порядке:
        # (меньший индекс, больший индекс)
        # --------------------------------------------------------

        self.broken_bonds = {}

        for particle in self.particles:
            for neighbor_index in self.neighbors[particle.index]:

                if particle.index < neighbor_index:
                    self.broken_bonds[(particle.index, neighbor_index)] = False

    # ========================================================
    # ВСПОМОГАТЕЛЬНЫЕ МЕТОДЫ
    # ========================================================

    def get_bond_key(self, i, j):
        """Возвращает ключ связи независимо от порядка частиц."""

        return (i, j) if i < j else (j, i)

    def get_particle_damage(self, particle):
        """Возвращает долю разрушенных связей частицы."""

        total_bonds = len(self.neighbors[particle.index])

        if total_bonds == 0:
            return 0.0

        broken_bonds = 0

        for neighbor_index in self.neighbors[particle.index]:
            key = self.get_bond_key(
                particle.index,
                neighbor_index
            )

            if self.broken_bonds[key]:
                broken_bonds += 1

        return broken_bonds / total_bonds

    def get_critical_stretch(self, particle_i, particle_j):
        """Определяет критическое растяжение для связи."""

        if particle_i.phase_id == particle_j.phase_id:
            if particle_i.phase_id == Particle.FERRITE:
                return self.critical_stretch_ferrite

            return self.critical_stretch_austenite

        return self.critical_stretch_interface

    # ========================================================
    # РАСЧЁТ ГРАДИЕНТА ДЕФОРМАЦИИ
    # ========================================================

    def update_deformation_gradients(self):
        """Вычисляет градиент деформации для всех частиц."""

        for particle in self.particles:
            F = np.zeros((3, 3))

            for neighbor_index in self.neighbors[particle.index]:
                neighbor = self.particles[neighbor_index]

                xi = neighbor.x_ref - particle.x_ref
                dy = neighbor.x_curr - particle.x_curr

                weight = np.exp(-(np.linalg.norm(xi) ** 2))

                F += (
                    weight
                    * np.outer(dy, xi)
                    * self.volume
                )

            particle.F = F @ particle.K_inv

    # ========================================================
    # ПЛАСТИЧНОСТЬ И НАПРЯЖЕНИЯ
    # ========================================================

    def update_stress_and_plasticity(self, dt):
        """Вычисляет напряжения и обновляет пластическую деформацию."""

        identity = np.eye(3)

        for particle in self.particles:

            try:
                F_p_inv = np.linalg.inv(particle.F_p)

            except np.linalg.LinAlgError:
                # Если пластический градиент вырождается,
                # начинаем этот шаг с единичной матрицы.
                particle.F_p = identity.copy()
                F_p_inv = identity

            # Упругая часть градиента деформации.
            F_e = particle.F @ F_p_inv

            # Тензор упругой деформации Грина.
            E_e = 0.5 * (F_e.T @ F_e - identity)

            # Второй тензор Пиолы-Кирхгофа.
            S = np.zeros((3, 3))

            for i in range(3):
                for j in range(3):
                    for k in range(3):
                        for l in range(3):
                            S[i, j] += (
                                particle.elastic_tensor[i, j, k, l]
                                * E_e[k, l]
                            )

            # Текущий тензор напряжений.
            particle.stress = F_e @ S

            # Пластический градиент скорости.
            L_p = compute_plastic_velocity_gradient(
                particle.stress,
                particle.b,
                particle.n,
                particle.critical_stress,
                GAMMA_0,
                N_EXPONENT
            )

            # Обновление пластического градиента.
            dF_p = L_p * dt

            # Ограничиваем максимальное приращение,
            # чтобы не получить слишком большой скачок за один шаг.
            max_increment = np.max(np.abs(dF_p))

            if max_increment > 0.05:
                dF_p *= 0.05 / max_increment

            particle.F_p = (
                identity + dF_p
            ) @ particle.F_p

    # ========================================================
    # СВЯЗИ И РАЗРУШЕНИЕ
    # ========================================================

    def update_bonds_and_forces(self):
        """Проверяет разрушение связей и вычисляет силы взаимодействия."""

        force_states = {}

        for particle in self.particles:
            for neighbor_index in self.neighbors[particle.index]:

                if particle.index >= neighbor_index:
                    continue

                neighbor = self.particles[neighbor_index]

                xi = neighbor.x_ref - particle.x_ref
                xi_norm = np.linalg.norm(xi)

                # Изменение длины связи.
                relative_position = (
                    neighbor.x_curr - particle.x_curr
                )

                displacement_difference = (
                    relative_position - xi
                )

                current_length = np.linalg.norm(
                    xi + displacement_difference
                )

                stretch = (
                    (current_length - xi_norm)
                    / xi_norm
                )

                bond_key = (
                    particle.index,
                    neighbor.index
                )

                # Проверяем, не превысило ли растяжение
                # критическое значение для этой связи.
                if not self.broken_bonds[bond_key]:

                    critical_stretch = self.get_critical_stretch(
                        particle,
                        neighbor
                    )

                    if stretch > critical_stretch:
                        self.broken_bonds[bond_key] = True

                is_broken = self.broken_bonds[bond_key]

                # Сила связи.
                force = compute_interparticle_force(
                    particle.stress,
                    neighbor.stress,
                    particle.K_inv,
                    neighbor.K_inv,
                    xi,
                    xi_norm,
                    is_broken
                )

                force_states[(particle.index, neighbor.index)] = force
                force_states[(neighbor.index, particle.index)] = -force

        # Суммируем силы от всех соседей.
        for particle in self.particles:
            particle.force = np.zeros(3)

            for neighbor_index in self.neighbors[particle.index]:
                particle.force += (force_states[(particle.index, neighbor_index)] * self.volume)

    # ========================================================
    # ДИНАМИЧЕСКАЯ РЕЛАКСАЦИЯ
    # ========================================================

    def update_positions(self, dt, damping, loading_velocity):
        """
        Выполняет один шаг динамической релаксации.

        Нижняя поверхность закреплена.
        Верхняя поверхность перемещается с заданной скоростью.
        """

        for particle in self.particles:

            # Нижняя поверхность закреплена.
            if particle.x_ref[2] <= 0.0:
                particle.u_curr = np.zeros(3)

            # Верхняя поверхность перемещается по оси Z.
            elif particle.x_ref[2] >= self.z_max:
                particle.u_curr[2] += loading_velocity * dt
            else:
                # ADRS-схема для внутренних частиц.
                next_displacement = (2.0 * particle.u_curr - particle.u_prev + (dt ** 2 / RHO) * particle.force + 0.5 * damping * dt * particle.u_prev) / (1.0 + 0.5 * damping * dt)

                particle.u_prev = particle.u_curr.copy()
                particle.u_curr = next_displacement

            particle.x_curr = (particle.x_ref + particle.u_curr)

    # ========================================================
    # МАКРОСКОПИЧЕСКИЕ ХАРАКТЕРИСТИКИ
    # ========================================================
    def calculate_particle_nds(self, particle):

        # -------------------------------
        # Интенсивность напряжений мизеса
        # -------------------------------

        stress = particle.stress

        deviator_stress = (stress - np.trace(stress) / 3.0 * np.eye(3))

        von_mises_stress = np.sqrt(3.0 / 2.0 * np.sum(deviator_stress ** 2))

        # -------------------------------
        # Интенсивность деформации
        # -------------------------------

        strain_tensor = 0.5 * ((particle.F.T @ particle.F) - np.eye(3))
        strain_intens = np.sqrt(2.0 / 3.0 * np.sum(strain_tensor ** 2))

        return strain_intens, von_mises_stress
    def calculate_nds_statistics(self):
        """
        Рассчет стат характеристики НДС для всего расчетного объема и отдельно для фаз.
        """
        phases = {
            "all": self.particles,
            "ferrite": [
                p for p in self.particles
                if p.phase_id == Particle.FERRITE
            ],
            "austenite":[
                p for p in self.particles
                if p.phase_id == Particle.AUSTENITE
            ]
        }
        statistics = {}

        for phase_name, particles in phases.items():

            if len(particles) == 0:
                continue

            strains = []
            stresses = []

            for particle in particles:
                strain, stress = self.calculate_particle_nds(particle)
                strains.append(strain)
                stresses.append(stress)

            strains = np.array(strains)
            stresses = np.array(stresses)

            mean_strain = np.mean(strains)
            mean_stress = np.mean(stresses)

            std_strain = np.std(strains)
            std_stress = np.std(stresses)

            cv_strain = (std_strain / mean_strain * 100.0 if mean_strain > 1e-12 else 0.0)
            cv_stress = (std_stress / mean_stress * 100.0 if mean_stress > 1e-12 else 0.0)

            statistics[phase_name] = {
                "mean_strain": mean_strain,
                "std_strain": std_strain,
                "cv_strain": cv_strain,

                "mean_stress": mean_stress,
                "std_stress": std_stress,
                "cv_stress": cv_stress
            }
        return statistics
    def calculate_macroscopic_response(self):
        """
        Вычисляет интенсивности напряжения и деформации.

        Напряжение дополнительно уменьшается с учётом
        повреждения частицы.
        """

        stresses = []
        strains = []

        for particle in self.particles:

            damage = self.get_particle_damage(particle)

            # Учитываем потерю связей при вычислении
            # эффективного напряжения.
            effective_stress = (particle.stress * (1.0 - damage))

            # Интенсивность напряжений Мизеса.
            deviatoric_stress = (effective_stress- np.trace(effective_stress) / 3.0 * np.eye(3))

            von_mises_stress = np.sqrt(3.0 / 2.0 * np.sum(deviatoric_stress ** 2))

            # Интенсивность деформации.
            strain_tensor = 0.5 * (particle.F.T @ particle.F - np.eye(3))

            strain_intensity = np.sqrt(2.0 / 3.0 * np.sum(strain_tensor ** 2))

            stresses.append(von_mises_stress)
            strains.append(strain_intensity)

        return (np.mean(strains), np.mean(stresses) / 1e6)

    # ========================================================
    # ОСНОВНОЙ РАСЧЁТ
    # ========================================================

    def run_solve(self, steps=2000):
        """Запускает расчёт деформирования бикристалла."""

        print(f"Количество частиц: {len(self.particles)}")

        # Шаг по времени выбирается из условия устойчивости.
        dt = (0.25 * self.spacing/ np.sqrt(C11_FERRITE / RHO))

        damping = 3.0 / dt

        # Скорость перемещения верхней границы.
        loading_velocity = (0.25 / (steps * dt))

        strain_history = []
        stress_history = []

        start_time = time.time()

        for step in range(steps):

            # На первом шаге показываем начальную конфигурацию.
            if step == 0:
                self.visualize_deformed_state()

            # 1. Градиент деформации.
            self.update_deformation_gradients()

            # 2. Напряжения и пластическая деформация.
            self.update_stress_and_plasticity(dt)

            # 3. Перидинамические силы и разрушение связей.
            self.update_bonds_and_forces()

            # 4. Динамическая релаксация и граничные условия.
            self.update_positions(dt,damping,loading_velocity)

            # 5. Макроскопическая кривая деформирования.
            strain, stress = (self.calculate_macroscopic_response())

            strain_history.append(strain)
            stress_history.append(stress)

            if step % 1000 == 0:
                # Статистика НДС
                nds_statistics = self.calculate_nds_statistics()
                print("\n--- Статистика НДС ---")

                for phase_name, stats in nds_statistics.items():

                    print(
                        f"{phase_name}: "
                        f"σ = {stats['mean_stress'] / 1e6:.2f} МПа, "
                        f"СКО(σ) = {stats['std_stress'] / 1e6:.2f} МПа, "
                        f"CV(σ) = {stats['cv_stress']:.2f} %, "
                        f"ε = {stats['mean_strain']:.6f}, "
                        f"CV(ε) = {stats['cv_strain']:.2f} %")
            # Периодически выводим состояние расчёта.
            if step % 100 == 0:
                broken_percentage = (sum(self.broken_bonds.values()) / len(self.broken_bonds) * 100)

                print(
                    f"Шаг {step}/{steps} | "
                    f"Напряжение: {stress:.2f} МПа | "
                    f"Разрушено связей: "
                    f"{broken_percentage:.1f}%"
                )

        elapsed_time = time.time() - start_time

        print(
            f"Расчёт завершён за {elapsed_time:.2f} сек."
        )

        return strain_history, stress_history

    # ========================================================
    # ВИЗУАЛИЗАЦИЯ
    # ========================================================

    def visualize_deformed_state(self):
        """Показывает исходную и текущую конфигурации бикристалла."""

        figure = plt.figure(figsize = (14, 6))

        # --------------------------------------------------------
        # Повреждение каждой частицы
        # --------------------------------------------------------

        damage = np.array([self.get_particle_damage(particle) for particle in self.particles])

        # --------------------------------------------------------
        # Разделяем частицы по фазам
        # --------------------------------------------------------

        ferrite_particles = [
            p for p in self.particles
            if p.phase_id == Particle.FERRITE
        ]

        austenite_particles = [
            p for p in self.particles
            if p.phase_id == Particle.AUSTENITE
        ]

        ferrite_ref = np.array([
            p.x_ref for p in ferrite_particles
        ])

        austenite_ref = np.array([
            p.x_ref for p in austenite_particles
        ])

        ferrite_curr = np.array([
            p.x_curr for p in ferrite_particles
        ])

        austenite_curr = np.array([
            p.x_curr for p in austenite_particles
        ])

        ferrite_damage = np.array([
            damage[p.index] for p in ferrite_particles
        ])

        austenite_damage = np.array([
            damage[p.index] for p in austenite_particles
        ])

        # --------------------------------------------------------
        # Границы координат
        # --------------------------------------------------------

        all_points = np.vstack((
            ferrite_ref,
            austenite_ref,
            ferrite_curr,
            austenite_curr
        ))

        margin = 0.5 * self.spacing

        x_limits = [
            all_points[:, 0].min() - margin,
            all_points[:, 0].max() + margin
        ]

        y_limits = [
            all_points[:, 1].min() - margin,
            all_points[:, 1].max() + margin
        ]

        z_limits = [
            all_points[:, 2].min() - margin,
            all_points[:, 2].max() + margin
        ]

        # --------------------------------------------------------
        # Исходная конфигурация
        # --------------------------------------------------------

        ax_initial = figure.add_subplot(
            121,
            projection="3d"
        )

        if len(ferrite_ref) > 0:
            ax_initial.scatter(
                ferrite_ref[:, 0],
                ferrite_ref[:, 1],
                ferrite_ref[:, 2],
                c="steelblue",
                s=120,
                edgecolors="k",
                alpha=0.9,
                label="Ferrite"
            )

        if len(austenite_ref) > 0:
            ax_initial.scatter(
                austenite_ref[:, 0],
                austenite_ref[:, 1],
                austenite_ref[:, 2],
                c="orange",
                s=120,
                edgecolors="k",
                alpha=0.9,
                label="Austenite"
            )

        ax_initial.set_title(
            "Исходное состояние (t = 0)"
        )

        ax_initial.set_xlim(x_limits)
        ax_initial.set_ylim(y_limits)
        ax_initial.set_zlim(z_limits)

        ax_initial.set_box_aspect([1, 1, 1])
        ax_initial.legend()

        # --------------------------------------------------------
        # Деформированная конфигурация
        # --------------------------------------------------------

        ax_deformed = figure.add_subplot(
            122,
            projection="3d"
        )

        scatter_ferrite = None

        if len(ferrite_curr) > 0:
            scatter_ferrite = ax_deformed.scatter(
                ferrite_curr[:, 0],
                ferrite_curr[:, 1],
                ferrite_curr[:, 2],
                c=ferrite_damage,
                cmap="coolwarm",
                vmin=0.0,
                vmax=1.0,
                s=120,
                edgecolors="k",
                alpha=0.9
            )

        if len(austenite_curr) > 0:
            ax_deformed.scatter(
                austenite_curr[:, 0],
                austenite_curr[:, 1],
                austenite_curr[:, 2],
                c=austenite_damage,
                cmap="Wistia",
                vmin=0.0,
                vmax=1.0,
                s=120,
                edgecolors="k",
                alpha=0.9
            )

        # Цветовая шкала показывает степень повреждения.
        if scatter_ferrite is not None:
            colorbar = plt.colorbar(
                scatter_ferrite,
                ax=ax_deformed,
                pad=0.1,
                shrink=0.6
            )

            colorbar.set_label(
                "Степень разрушения связей D",
                rotation=240,
                labelpad=15
            )

        ax_deformed.set_title(
            "Деформированное состояние"
        )

        ax_deformed.set_xlim(x_limits)
        ax_deformed.set_ylim(y_limits)
        ax_deformed.set_zlim(z_limits)

        ax_deformed.set_box_aspect([1, 1, 1])

        plt.tight_layout()
        plt.show()


# ============================================================
# ЗАПУСК
# ============================================================

if __name__ == "__main__":

    model = PeridynamicBicrystal(
        n_ferrite_x=3,
        n_austenite_x=3,
        n_y=6,
        n_z=6,
        spacing=1.0,
        horizon_factor=2
    )

    strain, stress = model.run_solve(
        steps=25000
    )

    # Кривая деформирования бикристалла.
    plt.figure(figsize = (6, 3.5))

    plt.plot(
        strain,
        stress,
        "-",
        linewidth=2
    )

    plt.xlabel("Интенсивность деформации")
    plt.ylabel("Интенсивность напряжения, МПа")
    plt.title("Кривая деформирования бикристалла")

    plt.grid(
        True,
        linestyle="--"
    )

    plt.show()

    # Конечная конфигурация и карта повреждений.
    model.visualize_deformed_state()

# if __name__ == "__main__":
#
#     # 1. Задаем набор размеров ячейки для исследования (n_y и n_z)
#     grid_sizes =  [8, 10, 12, 14, 16]  # Начинаем с 8, чтобы не гонять мелкие  # Можете расширить, если железо позволяет
#     steady_stresses = []
#     collected_results = {}
#
#     for size in grid_sizes:
#         print(f"\n==================================================")
#         print(f"ИССЛЕДОВАНИЕ RVE: Запуск для сетки n_y = n_z = {size}")
#         print(f"==================================================")
#
#         model = PeridynamicBicrystal(
#             n_ferrite_x=size / 2.0,
#             n_austenite_x=size / 2.0,
#             n_y=size,
#             n_z=size,
#             spacing=1.0,
#             horizon_factor=2
#         )
#
#         # Для быстрого теста сходимости можно поставить меньше шагов (например, 300-500)
#         strain, stress = model.run_solve(steps=2000)
#
#         collected_results[size] = (strain, stress)
#
#         # Берём среднее напряжение на последних шагах как установившееся значение
#         final_stress = np.mean(stress[-20:]) if len(stress) >= 20 else stress[-1]
#         steady_stresses.append(final_stress)
#
#     # 2. Построение графиков кривых деформирования для разных размеров
#     plt.figure(figsize=(10, 5))
#     for size, (strain, stress) in collected_results.items():
#         plt.plot(strain, stress, label=f"Размер {size}x{size}", linewidth=2)
#
#     plt.xlabel("Интенсивность деформации")
#     plt.ylabel("Интенсивность напряжения, МПа")
#     plt.title("Сравнение макрокривых для разных размеров ячейки (RVE Study)")
#     plt.grid(True, linestyle="--")
#     plt.legend()
#     plt.show()
#
#     # 3. График сходимости (размер vs установившееся напряжение)
#     plt.figure(figsize=(8, 4.5))
#     plt.plot(grid_sizes, steady_stresses, marker='o', linestyle='-', color='b', linewidth=2, markersize=8)
#     plt.xlabel("Размер ячейки по осям Y и Z (количество частиц)", fontsize=12)
#     plt.ylabel("Установившееся напряжение, МПа", fontsize=12)
#     plt.title("График сходимости для определения репрезентативного объема (RVE)", fontsize=14)
#     plt.grid(True, linestyle="--")
#     plt.show()
#
#     # 4. Автоматический поиск момента, когда НДС перестает меняться
#     tolerance = 0.03  # Допустимое относительное отклонение (3%)
#     rve_found = False
#     optimal_size = grid_sizes[-1]
#
#     print("\n" + "=" * 50)
#     print("АНАЛИЗ РЕПРЕЗЕНТАТИВНОГО ОБЪЕМА (RVE):")
#     print("=" * 50)
#
#     for i in range(1, len(grid_sizes)):
#         prev_stress = steady_stresses[i - 1]
#         curr_stress = steady_stresses[i]
#         rel_change = abs(curr_stress - prev_stress) / prev_stress
#
#         print(
#             f"Переход от {grid_sizes[i - 1]}x{grid_sizes[i - 1]} к {grid_sizes[i]}x{grid_sizes[i]}: изменение напряжений = {rel_change * 100:.2f}%")
#
#         if rel_change < tolerance and not rve_found:
#             optimal_size = grid_sizes[i]
#             rve_found = True
#
#     if rve_found:
#         print(f"\n[ИТОГ] График НДС перестал существенно меняться (изменение менее {tolerance * 100}%).")
#         print(f"Следовательно, минимальный репрезентативный объем (RVE) составляет: n_y = n_z = {optimal_size}.")
#     else:
#         print(
#             "\n[ИТОГ] В заданном диапазоне сходимость не достигнута. Попробуйте добавить более крупный размер в grid_sizes.")
