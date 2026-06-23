import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# Определяем вершины верхней грани усеченной пирамиды
vertices = np.array([
    [1, 1, 1],
    [-1, 1, 1],
    [-1, -1, 1],
    [1, -1, 1]
])

# Разбиваем грань на 4 треугольника
triangles = [
    [vertices[0], vertices[1], vertices[2]],
    [vertices[0], vertices[2], vertices[3]]
]

# Вектор освещения и наблюдателя
light_dir = np.array([-2, -1, 2])
view_dir = np.array([2, 1, 2])

# Параметры материала
kd = 0.15  # Диффузный коэффициент
ks = 0.8   # Зеркальный коэффициент
n = 5      # Коэффициент блеска


def normalize(vector):
    return vector / np.linalg.norm(vector)

def reflect(I, N):
    return I - 2 * np.dot(I, N) * N

def calculate_intensity(normal, light_dir, view_dir, kd, ks, n):
    diffuse = max(np.dot(normal, light_dir), 0)
    reflect_dir = reflect(-light_dir, normal)
    specular = max(np.dot(reflect_dir, view_dir), 0) ** n
    return kd * diffuse + ks * specular

def full_shading(triangles, light_dir, view_dir, kd, ks, n):
    intensities = []
    for triangle in triangles:
        # Нормаль к треугольнику
        v1, v2, v3 = triangle
        normal = normalize(np.cross(v2 - v1, v3 - v1))
        intensity = calculate_intensity(normal, light_dir, view_dir, kd, ks, n)
        intensities.append(intensity)
    return intensities

def flat_shading(triangles, light_dir, view_dir, kd, ks, n):
    intensities = []
    for triangle in triangles:
        # Центр тяжести треугольника
        centroid = np.mean(triangle, axis=0)
        normal = normalize(np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0]))
        intensity = calculate_intensity(normal, light_dir, view_dir, kd, ks, n)
        intensities.append(intensity)
    return intensities


def gouraud_shading(triangles, light_dir, view_dir, kd, ks, n):
    intensities = []
    for triangle in triangles:
        # Интенсивности в вершинах
        vertex_intensities = []
        for vertex in triangle:
            normal = normalize(vertex)  # Предполагаем, что нормаль в вершине известна
            intensity = calculate_intensity(normal, light_dir, view_dir, kd, ks, n)
            vertex_intensities.append(intensity)
        intensities.append(np.mean(vertex_intensities))
    return intensities



def phong_shading(triangles, light_dir, view_dir, kd, ks, n):
    intensities = []
    for triangle in triangles:
        # Нормали в вершинах
        normals = [normalize(vertex) for vertex in triangle]
        # Интерполяция нормалей и расчет интенсивности
        intensity = np.mean([calculate_intensity(normal, light_dir, view_dir, kd, ks, n) for normal in normals])
        intensities.append(intensity)
    return intensities


def plot_triangles(triangles, intensities):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    max_intensity = max(intensities)
    if max_intensity > 0:
        intensities = [i / max_intensity for i in intensities]  # Нормализация интенсивностей
    for triangle, intensity in zip(triangles, intensities):
        poly = Poly3DCollection([triangle], alpha=0.8)
        poly.set_color([intensity, intensity, intensity])
        ax.add_collection3d(poly)
    ax.set_xlim([-1, 1])
    ax.set_ylim([-1, 1])
    ax.set_zlim([0, 2])
    plt.show()

# Пример использования
intensities = full_shading(triangles, light_dir, view_dir, kd, ks, n)
plot_triangles(triangles, intensities)
