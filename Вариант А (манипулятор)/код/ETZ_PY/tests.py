# import math

# def solve_ik(y, z, L1=150.0, L2=150.0, elbow_up=False):
#     """
#     Полный аналог функции solveIK из main.cpp.
#     Возвращает кортеж (theta0_deg, theta1_deg) или (None, None), если точка недостижима.
#     """
#     r2 = y * y + z * z
#     rr = math.sqrt(r2)

#     # Защита как в C++ коде (L1 + L2 - 0.1)
#     if rr > L1 + L2 - 0.1:
#         return None, None
#     if rr < abs(L1 - L2) + 0.1:
#         return None, None

#     # Теорема косинусов
#     c1 = (r2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)
#     c1 = max(-1.0, min(1.0, c1))  # constrain
    
#     t1 = math.acos(c1)
#     if not elbow_up:
#         t1 = -t1  # В коде по умолчанию elbow_up = false

#     # Расчет первого угла
#     t0 = math.atan2(z, y) - math.atan2(L2 * math.sin(t1), L1 + L2 * math.cos(t1))

#     # Перевод в градусы
#     theta0_deg = math.degrees(t0)
#     theta1_deg = math.degrees(t1)

#     return theta0_deg, theta1_deg

# def forward_kinematics(theta0_deg, theta1_deg, L1=150.0, L2=150.0):
#     """
#     Проверка (Forward Kinematics). Считает Y и Z по заданным углам.
#     """
#     t0 = math.radians(theta0_deg)
#     t1 = math.radians(theta1_deg)
#     y = L1 * math.cos(t0) + L2 * math.cos(t0 + t1)
#     z = L1 * math.sin(t0) + L2 * math.sin(t0 + t1)
#     return y, z

# def print_result(y, z, t0, t1):
#     if t0 is None:
#         print(f"Точка (Y={y:.3f}, Z={z:.3f}) -> НЕДОСТИЖИМА (вне радиуса L1+L2)")
#     else:
#         # Для CAD обычно нужен положительный O1, поэтому выводим abs(t1)
#         print(f"Точка (Y={y:8.3f}, Z={z:8.3f}) | O0 (theta0) = {t0:9.4f}° | O1 (theta1) = {t1:9.4f}° (в CAD: {abs(t1):8.4f}°)")
        
#         # Самопроверка FK
#         fk_y, fk_z = forward_kinematics(t0, t1)
#         error = math.sqrt((fk_y - y)**2 + (fk_z - z)**2)
#         if error > 0.01:
#             print(f"   [ВНИМАНИЕ] Ошибка FK: {error:.4f} мм")

# if __name__ == "__main__":
#     print("=== Solver IK (L1=150, L2=150) ===")
#     print("Введи Y и Z через пробел (или 'q' для выхода):")
    
#     while True:
#         try:
#             line = input("\nY Z > ").strip()
#             if line.lower() == 'q':
#                 break
            
#             parts = line.split()
#             if len(parts) != 2:
#                 print("Ошибка: нужно два числа (Y и Z)")
#                 continue
                
#             y = float(parts[0])
#             z = float(parts[1])
            
#             t0, t1 = solve_ik(y, z)
#             print_result(y, z, t0, t1)
            
#         except ValueError:
#             print("Ошибка: введи числа!")
#         except KeyboardInterrupt:
#             break

#     # Пример генерации таблицы для SolidWorks
#     print("\n=== Таблица для CAD (Y=Z) ===")
#     test_points = [(200, 200), (100, 100), (100, 250), (150, 200), (200, 150), (250, 100), (150, 150)]
#     for y, z in test_points:
#         t0, t1 = solve_ik(y, z)
#         print_result(y, z, t0, t1)

