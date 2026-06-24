import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import KDTree
from numba import njit
import time

# ============================================================
# 1. ПАРАМЕТРЫ ФАЗ ДУПЛЕКСНОЙ СТАЛИ
# ============================================================
rho = 7800.0  # Плотность стали, кг/м^3

# --- ФЕРРИТ (ОЦК) ---
C11_f, C12_f, C44_f = 230e9, 135e9, 115e9
tau_c_f = 150e6  # Начальное сопротивление сдвигу (Па)
b_bcc = np.array([
    [1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1], [1, 1, 1], [1, 1, -1],
    [1, -1, 1], [-1, 1, 1], [1, 1, 1], [1, 1, -1], [-1, 1, 1], [1, -1, 1]
], dtype=np.float64)
n_bcc = np.array([
    [1, -1, 0], [1, -1, 0], [1, 1, 0], [1, 1, 0], [1, 0, -1], [1, 0, 1],
    [1, 0, 1], [1, 0, -1], [0, 1, -1], [0, 1, 1], [0, 1, 1], [0, 1, -1]
], dtype=np.float64)

# --- АУСТЕНИТ (ГЦК) ---
C11_a, C12_a, C44_a = 198e9, 125e9, 122e9
tau_c_a = 100e6
b_fcc = np.array([
    [-1, 1, 0], [1, 0, -1], [0, -1, 1], [1, 0, 1], [-1, -1, 0], [0, 1, -1],
    [-1, 0, 1], [0, -1, -1], [1, 1, 0], [1, -1, 0], [-1, 0, -1], [0, 1, 1]
], dtype=np.float64)
n_fcc = np.array([
    [1, 1, 1], [1, 1, 1], [1, 1, 1], [-1, 1, 1], [-1, 1, 1], [-1, 1, 1],
    [1, -1, 1], [1, -1, 1], [1, -1, 1], [-1, -1, 1], [-1, -1, 1], [-1, -1, 1]
], dtype=np.float64)

for i in range(12):
    b_bcc[i] /= np.linalg.norm(b_bcc[i])
    n_bcc[i] /= np.linalg.norm(n_bcc[i])
    b_fcc[i] /= np.linalg.norm(b_fcc[i])
    n_fcc[i] /= np.linalg.norm(n_fcc[i])

gamma_0 = 1e-3
n_exponent = 20.0

def build_elastic_tensor(c11, c12, c44):
    C = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            if i == j:
                C[i, i, i, i] = c11
                for k in range(3):
                    if k != i: C[i, i, k, k] = c12
            else:
                C[i, j, i, j] = c44
    return C

C_ferrite_base = build_elastic_tensor(C11_f, C12_f, C44_f)
C_austenite_base = build_elastic_tensor(C11_a, C12_a, C44_a)

# ============================================================
# 2. NUMBA ОПТИМИЗАЦИЯ ФИЗИКИ
# ============================================================
@njit
def rotate_elastic_tensor(C, R):
    C_rot = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    for p in range(3):
                        for q in range(3):
                            for r in range(3):
                                for s in range(3):
                                    C_rot[i, j, k, l] += R[p, i] * R[q, j] * R[r, k] * R[s, l] * C[p, q, r, s]
    return C_rot

@njit
def compute_interparticle_forces_numba(stress_i, stress_j, K_inv_i, K_inv_j, xi, xi_norm, is_broken):
    if is_broken:
        return np.zeros(3)
    wij = np.exp(-(xi_norm) ** 2)
    t_ij = wij * (stress_i @ K_inv_i @ xi)
    t_ji = wij * (stress_j @ K_inv_j @ xi)
    return 0.5 * (t_ij + t_ji)

@njit
def compute_L_p_numba(stress, b_vec, n_vec, tau_c, gamma_0, n_exp):
    L_p = np.zeros((3, 3))
    for k in range(12):
        S = np.outer(b_vec[k], n_vec[k])
        tau = np.sum(stress * S)
        if abs(tau) > tau_c:
            d_gamma = gamma_0 * (abs(tau) / tau_c) ** n_exp * np.sign(tau)
            L_p += d_gamma * S
    return L_p

# ============================================================
# 3. СТРУКТУРА ДАННЫХ ЧАСТИЦЫ БИКРИСТАЛЛА
# ============================================================
class Particle:
    def __init__(self, idx, x_ref, phase_id, angle_deg):
        self.idx = idx
        self.x_ref = np.array(x_ref, dtype=np.float64)
        self.x_curr = self.x_ref.copy()
        self.phase_id = phase_id  # 0 = Ferrite (BCC), 1 = Austenite (FCC)

        self.u_curr = np.zeros(3)
        self.u_prev = np.zeros(3)
        self.force = np.zeros(3)

        self.F = np.eye(3)
        self.F_p = np.eye(3)
        self.K_tensor = np.zeros((3, 3))
        self.K_inv = np.zeros((3, 3))
        self.stress = np.zeros((3, 3))

        theta = np.radians(angle_deg)
        self.R = np.array([
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1]
        ])

        if phase_id == 0:
            self.b_rot = (self.R @ b_bcc.T).T
            self.n_rot = (self.R @ n_bcc.T).T
            self.C_rot = rotate_elastic_tensor(C_ferrite_base, self.R)
            self.tau_c = tau_c_f
        else:
            self.b_rot = (self.R @ b_fcc.T).T
            self.n_rot = (self.R @ n_fcc.T).T
            self.C_rot = rotate_elastic_tensor(C_austenite_base, self.R)
            self.tau_c = tau_c_a

# ============================================================
# 4. МОДЕЛЬ СБОРОК И ПЕРИДИНАМИЧЕСКИХ СВЯЗЕЙ
# ============================================================
class PeridynamicBicrystal:
    def __init__(self, n_ferrite_x=3, n_austenite_x=3, n_y=4, n_z=4, spacing=1.0, horizon_factor=2):
        self.spacing = spacing
        self.h3 = spacing ** 3
        self.horizon = horizon_factor * spacing + 0.01
        self.z_max_bound = (n_z - 1) * spacing

        self.particles = []
        total_nx = n_ferrite_x + n_austenite_x
        ix, iy, iz = np.meshgrid(np.arange(total_nx), np.arange(n_y), np.arange(n_z), indexing='ij')

        points = np.column_stack((ix.ravel() * spacing, iy.ravel() * spacing, iz.ravel() * spacing))
        ix_flat = ix.ravel()

        for idx, point in enumerate(points):
            phase_id = 0 if ix_flat[idx] < n_ferrite_x else 1
            angle = -10.0 if phase_id == 0 else 15.0
            self.particles.append(Particle(idx, point, phase_id, angle))

        tree = KDTree(points)
        self.neighbors = {}
        for p in self.particles:
            indices = tree.query_ball_point(p.x_ref, self.horizon)
            indices.remove(p.idx)
            self.neighbors[p.idx] = indices

        for p in self.particles:
            K_i = np.zeros((3, 3))
            for j in self.neighbors[p.idx]:
                xi = self.particles[j].x_ref - p.x_ref
                wij = np.exp(-(np.linalg.norm(xi)) ** 2)
                K_i += wij * np.outer(xi, xi) * self.h3
            p.K_tensor = K_i
            p.K_inv = np.linalg.inv(K_i)

        # Критерии разрушения связей (сделаем поменьше для демонстрации)
        self.s0_ferrite = 0.04
        self.s0_austenite = 0.06
        self.s0_interphase = 0.005

        self.broken_bonds = {}
        for p in self.particles:
            for j in self.neighbors[p.idx]:
                if p.idx < j:
                    self.broken_bonds[(p.idx, j)] = False

    def run_solve(self, steps=2000):
        dt = (0.25 * self.spacing) / np.sqrt(230e9 / rho)
        damping_c = 3.0 / dt

        eps_history, sig_history = [], []
        start_t = time.time()

        # Скорость растяжения для корректных ГУ
        vel_z = 0.15 / (steps * dt)

        for step in range(steps):
            # 1. Расчет градиентов деформации F (Используем p.K_inv!)
            for p in self.particles:
                F_i = np.zeros((3, 3))
                for j in self.neighbors[p.idx]:
                    dy = self.particles[j].x_curr - p.x_curr
                    xi = self.particles[j].x_ref - p.x_ref
                    wij = np.exp(-(np.linalg.norm(xi)) ** 2)
                    F_i += wij * np.outer(dy, xi) * self.h3
                p.F = F_i @ p.K_inv

            # 2. Кристаллическая пластика и напряжения
            for p in self.particles:
                try:
                    F_p_inv = np.linalg.inv(p.F_p)
                except np.linalg.LinAlgError:
                    p.F_p = np.eye(3)
                    F_p_inv = np.eye(3)

                F_e = p.F @ F_p_inv
                E_e = 0.5 * (F_e.T @ F_e - np.eye(3))

                S = np.zeros((3, 3))
                for i in range(3):
                    for j in range(3):
                        for k in range(3):
                            for l in range(3):
                                S[i, j] += p.C_rot[i, j, k, l] * E_e[k, l]
                p.stress = F_e @ S

                L_p = compute_L_p_numba(p.stress, p.b_rot, p.n_rot, p.tau_c, gamma_0, n_exponent)

                dF_p = L_p * dt
                max_df = np.max(np.abs(dF_p))
                if max_df > 0.05:
                    dF_p = dF_p * (0.05 / max_df)

                p.F_p = (np.eye(3) + dF_p) @ p.F_p

            # 3. Нелокальные силы + Разрушение
            force_states = {}
            for p in self.particles:
                for j in self.neighbors[p.idx]:
                    if p.idx < j:
                        p_j = self.particles[j]
                        xi = p_j.x_ref - p.x_ref
                        xi_norm = np.linalg.norm(xi)

                        y_i = p.x_curr
                        y_j = p_j.x_curr
                        eta = (y_j - y_i) - xi
                        current_length = np.linalg.norm(xi + eta)
                        stretch = (current_length - xi_norm) / xi_norm

                        if not self.broken_bonds[(p.idx, j)]:
                            if p.phase_id == p_j.phase_id:
                                s0 = self.s0_ferrite if p.phase_id == 0 else self.s0_austenite
                            else:
                                s0 = self.s0_interphase

                            if stretch > s0:
                                self.broken_bonds[(p.idx, j)] = True

                        is_broken = self.broken_bonds[(p.idx, j)]
                        f_bond = compute_interparticle_forces_numba(
                            p.stress, p_j.stress, p.K_inv, p_j.K_inv, xi, xi_norm, is_broken
                        )
                        force_states[(p.idx, j)] = f_bond
                        force_states[(j, p.idx)] = -f_bond

            for p in self.particles:
                p.force = np.zeros(3)
                for j in self.neighbors[p.idx]:
                    p.force += force_states[(p.idx, j)] * self.h3

            # 4. Динамическая релаксация (ADRS) с инкрементальными ГУ
            for p in self.particles:
                if p.x_ref[2] <= 0.0:
                    p.u_curr = np.zeros(3)
                elif p.x_ref[2] >= self.z_max_bound:
                    # Приращение перемещения через скорость деформирования
                    p.u_curr[2] += vel_z * dt
                else:
                    u_next = (2.0 * p.u_curr - p.u_prev + (dt ** 2 / rho) * p.force + 0.5 * damping_c * dt * p.u_prev) / (1.0 + 0.5 * damping_c * dt)
                    p.u_prev = p.u_curr.copy()
                    p.u_curr = u_next

                p.x_curr = p.x_ref + p.u_curr

            # Сбор макро-статистики с учетом фактора повреждения (деградации)
            sig_vm, eps_vm = [], []
            for p in self.particles:
                # Считаем, сколько соседей этой конкретной частицы мертвы
                total_bonds = len(self.neighbors[p.idx])
                broken_count = 0
                for j in self.neighbors[p.idx]:
                    # Проверяем ключ в словаре в правильном порядке индексов
                    key = (p.idx, j) if p.idx < j else (j, p.idx)
                    if self.broken_bonds[key]:
                        broken_count += 1

                # Локальный параметр повреждения (от 0 до 1)
                D = broken_count / total_bonds if total_bonds > 0 else 0.0

                # Корректируем тензор напряжений частицы для макро-отклика
                damaged_stress = p.stress * (1.0 - D)

                dev = damaged_stress - np.trace(damaged_stress) / 3.0 * np.eye(3)
                sig_vm.append(np.sqrt(3.0 / 2.0 * np.sum(dev ** 2)))

                E_t = 0.5 * (p.F.T @ p.F - np.eye(3))
                eps_vm.append(np.sqrt(2.0 / 3.0 * np.sum(E_t ** 2)))

            sig_history.append(np.mean(sig_vm) / 1e6)
            eps_history.append(np.mean(eps_vm))

            if step % 100 == 0:
                # Считаем процент лопнувших связей
                broken_percentage = (sum(self.broken_bonds.values()) / len(self.broken_bonds)) * 100
                print(f"Шаг {step}/{steps} | Напряжение: {sig_history[-1]:.2f} МПа | Разрушено связей: {broken_percentage:.1f}%")

        print(f"Физика рассчитана за {time.time() - start_t:.2f} сек.")
        return eps_history, sig_history

    def visualize_deformed_state(self):
        fig = plt.figure(figsize=(12, 6))
        f_ref = np.array([p.x_ref for p in self.particles if p.phase_id == 0])
        a_ref = np.array([p.x_ref for p in self.particles if p.phase_id == 1])
        f_curr = np.array([p.x_curr for p in self.particles if p.phase_id == 0])
        a_curr = np.array([p.x_curr for p in self.particles if p.phase_id == 1])

        all_points = np.vstack((f_ref, a_ref, f_curr, a_curr))
        margin = self.spacing * 0.5
        x_bounds = [all_points[:, 0].min() - margin, all_points[:, 0].max() + margin]
        y_bounds = [all_points[:, 1].min() - margin, all_points[:, 1].max() + margin]
        z_bounds = [all_points[:, 2].min() - margin, all_points[:, 2].max() + margin]

        ax1 = fig.add_subplot(121, projection='3d')
        if len(f_ref) > 0:
            ax1.scatter(f_ref[:, 0], f_ref[:, 1], f_ref[:, 2], c='steelblue', s=120, edgecolors='k', alpha=0.9, label='Ferrite (α)')
        if len(a_ref) > 0:
            ax1.scatter(a_ref[:, 0], a_ref[:, 1], a_ref[:, 2], c='orange', s=120, edgecolors='k', alpha=0.9, label='Austenite (γ)')
        ax1.set_title("Исходное состояние (t = 0)")
        ax1.set_xlim(x_bounds); ax1.set_ylim(y_bounds); ax1.set_zlim(z_bounds); ax1.set_box_aspect([1, 1, 1])

        ax2 = fig.add_subplot(122, projection='3d')
        if len(f_curr) > 0:
            ax2.scatter(f_curr[:, 0], f_curr[:, 1], f_curr[:, 2], c='steelblue', s=120, edgecolors='k', alpha=0.9, label='Ferrite (α) Deformed')
        if len(a_curr) > 0:
            ax2.scatter(a_curr[:, 0], a_curr[:, 1], a_curr[:, 2], c='orange', s=120, edgecolors='k', alpha=0.9, label='Austenite (γ) Deformed')
        ax2.set_title("Конечное деформированное положение")
        ax2.set_xlim(x_bounds); ax2.set_ylim(y_bounds); ax2.set_zlim(z_bounds); ax2.set_box_aspect([1, 1, 1])

        plt.tight_layout()
        plt.show()

if __name__ == '__main__':
    model = PeridynamicBicrystal(n_ferrite_x=6, n_austenite_x=6, n_y=6, n_z=6, spacing=1.0, horizon_factor=2)
    eps, sig = model.run_solve(steps=5000)

    plt.figure(figsize=(6, 3.5))
    plt.plot(eps, sig, '-', linewidth=2)
    plt.xlabel('Интенсивность макродеформации $\epsilon_{vM}$')
    plt.ylabel('Напряжение $\sigma_{vM}$, МПа')
    plt.title('Кривая деформирования бикристалла')
    plt.grid(True, linestyle='--')
    plt.show()

    model.visualize_deformed_state()