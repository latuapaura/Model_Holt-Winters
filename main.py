# Импорт библиотек
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.stats.stattools import durbin_watson
from scipy.stats import ttest_1samp, normaltest
from statsmodels.graphics.tsaplots import plot_acf
import scipy.stats as stats
import warnings

warnings.filterwarnings('ignore')   # Отключение предупреждений

# Установка стиля графиков
plt.style.use('default')

# 1. Загрузка и подготовка данных
try:
    file_path = 'dataset2.xlsx'
    df = pd.read_excel(file_path, sheet_name='Лист1')
    print("Данные загружены из Excel файла")
    # Извлекаем временной ряд (значения y), теперь первая строка с данными ('y'), столбцы 1–20 (20 кварталов)
    ts_values = df.iloc[2, 1:21].values.astype(float)  # Исправлено: срез до 21-го столбца (индекс 20 не включается)

except Exception as e:
    print(f"Ошибка загрузки из Excel: {e}")
    print("Используем встроенные данные...")
    # Встроенные данные за 2020–2024 (20 значений)
    ts_values = np.array([
        89.4, 92.8, 106.4, 112.4,   # 2020
        89.7, 103.4, 102.6, 113.3,  # 2021
        100.7, 106.3, 98.6, 99.8,   # 2022
        104.3, 99.5, 106.2, 106.4,  # 2023
        105.6, 106.4, 105.1, 103.8  # 2024
    ])

# Создаем DataFrame с временным рядом
quarters = []
for i in range(20):  # ← Теперь 20 кварталов
    year = 2020 + i // 4
    quarter = (i % 4) + 1
    quarters.append(f'{year}-Q{quarter}')

time_series = pd.DataFrame({
    'quarter': quarters,
    'value': ts_values
})

print("\nВременной ряд (Индекс промышленного производства 2020-2024):")
print(time_series)

# 2. Визуализация исходного временного ряда
plt.figure(figsize=(14, 6))
plt.plot(time_series['quarter'], time_series['value'], marker='o', label='Исходный ряд', color='blue', linewidth=2)
plt.title('Индекс промышленного производства (2020–2024)', fontsize=14)
plt.xlabel('Квартал')
plt.ylabel('Индекс промышленного производства')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 3. Построение и обучение модели Хольта-Уинтерса
print("---------ПОСТРОЕНИЕ МОДЕЛИ ХОЛЬТА-УИНТЕРСА---------")

# Параметры модели
seasonal_periods = 4  # Квартальные данные

# Инициализация и обучение модели
model = ExponentialSmoothing(
    endog=time_series['value'].values,
    trend='add',
    seasonal='mul',  # Мультипликативная сезонность
    seasonal_periods=seasonal_periods
)

# Обучение модели
fitted_model = model.fit()

# Вывод параметров модели
print("Параметры обученной модели Хольта-Уинтерса:")
print(f"α (smoothing_level): {fitted_model.params['smoothing_level']:.10f}")
print(f"β (smoothing_trend): {fitted_model.params['smoothing_trend']:.10f}")
print(f"γ (smoothing_seasonal): {fitted_model.params['smoothing_seasonal']:.40f}")
print(f"Сезонный период: {seasonal_periods}")

# 4. Прогнозирование на 2 года вперед (8 кварталов)
forecast_steps = 8  # 2 года × 4 квартала = 8 периодов
forecast = fitted_model.forecast(steps=forecast_steps)

# Создаем индексы для прогноза на 2025-2026 годы
forecast_quarters = []
for i in range(forecast_steps):
    year = 2025 + i // 4
    quarter = (i % 4) + 1
    forecast_quarters.append(f'{year}-Q{quarter}')

forecast_series = pd.Series(forecast, index=forecast_quarters)

print(f"\nПрогноз на 2 года вперед (2025-2026):")
for quarter, value in zip(forecast_quarters, forecast):
    print(f"  {quarter}: {value:.2f}")

# 5. Визуализация результатов с прогнозом на 2 года
plt.figure(figsize=(16, 8))

# Исходный ряд
plt.plot(time_series['quarter'], time_series['value'],
         marker='o', label='Фактические значения', color='blue', linewidth=2)

# Подобранные значения модели
fitted_values = fitted_model.fittedvalues
plt.plot(time_series['quarter'], fitted_values,
         marker='s', label='Подобранные значения', color='green', linestyle='--', alpha=0.8)

# Прогноз
plt.plot(forecast_quarters, forecast_series,
         marker='D', label='Прогноз', color='red', linestyle='-.', linewidth=2)

# Разделительная линия между историей и прогнозом
last_historical_quarter = time_series['quarter'].iloc[-1]
plt.axvline(x=last_historical_quarter, color='gray', linestyle=':', alpha=0.7, label='Начало прогноза')

plt.title('Модель Хольта-Уинтерса: Прогноз индекса промышленного производства на 2025-2026 годы', fontsize=14)
plt.xlabel('Квартал')
plt.ylabel('Индекс промышленного производства')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 6. Проверка адекватности модели
print("---------ПРОВЕРКА АДЕКВАТНОСТИ МОДЕЛИ---------")

# Вычисляем остатки (убираем первые NaN значения)
residuals = time_series['value'] - fitted_values
residuals_clean = residuals.dropna()

print("Анализ остатков модели:")
print(f"Количество наблюдений для анализа: {len(residuals_clean)}")
print(f"Среднее остатков: {np.mean(residuals_clean):.6f}")
print(f"Стандартное отклонение остатков: {np.std(residuals_clean, ddof=1):.4f}")
print(f"Минимальный остаток: {np.min(residuals_clean):.4f}")
print(f"Максимальный остаток: {np.max(residuals_clean):.4f}")

# 7. Визуализация диагностики остатков
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# График остатков по времени
axes[0, 0].plot(time_series['quarter'][-len(residuals_clean):], residuals_clean,
                marker='o', color='purple', linewidth=2)
axes[0, 0].axhline(y=0, color='red', linestyle='--', alpha=0.7, linewidth=2)
axes[0, 0].set_title('Остатки модели по времени', fontsize=12)
axes[0, 0].set_xlabel('Квартал')
axes[0, 0].set_ylabel('Остаток')
axes[0, 0].grid(True, alpha=0.3)
axes[0, 0].tick_params(axis='x', rotation=45)

# Улучшенная гистограмма остатков с нормальным распределением
n, bins, patches = axes[0, 1].hist(residuals_clean, bins=8, alpha=0.7, color='lightblue',
                                   edgecolor='black', density=True, label='Остатки')
axes[0, 1].axvline(x=0, color='red', linestyle='--', alpha=0.7, linewidth=2, label='Нулевая линия')

# Добавляем кривую нормального распределения
mu, sigma = np.mean(residuals_clean), np.std(residuals_clean)
x = np.linspace(mu - 3 * sigma, mu + 3 * sigma, 100)
axes[0, 1].plot(x, stats.norm.pdf(x, mu, sigma), 'r-', linewidth=2,
                label=f'N({mu:.2f}, {sigma:.2f}²)')

axes[0, 1].set_title('Гистограмма распределения остатков', fontsize=12)
axes[0, 1].set_xlabel('Остаток')
axes[0, 1].set_ylabel('Плотность вероятности')
axes[0, 1].grid(True, alpha=0.3)
axes[0, 1].legend()

# Q-Q plot для проверки нормальности (исправленная версия)
stats.probplot(residuals_clean, dist="norm", plot=axes[1, 0])
axes[1, 0].set_title('Q-Q график для проверки нормальности', fontsize=12)
axes[1, 0].grid(True, alpha=0.3)

# Автокорреляция остатков
plot_acf(residuals_clean, ax=axes[1, 1], lags=min(8, len(residuals_clean) // 2))
axes[1, 1].set_title('Автокорреляционная функция остатков', fontsize=12)
axes[1, 1].set_ylim([-1, 1])
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# 8. Отдельная улучшенная гистограмма остатков
plt.figure(figsize=(10, 6))
n, bins, patches = plt.hist(residuals_clean, bins=8, alpha=0.7, color='skyblue',
                            edgecolor='navy', linewidth=1.2, density=True)

# Добавляем нормальное распределение
x = np.linspace(np.min(residuals_clean), np.max(residuals_clean), 100)
plt.plot(x, stats.norm.pdf(x, mu, sigma), 'r-', linewidth=2,
         label=f'Нормальное распределение\n(μ={mu:.3f}, σ={sigma:.3f})')

plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Нулевая линия')
plt.axvline(x=mu, color='orange', linestyle='-', linewidth=2, alpha=0.7, label=f'Среднее ({mu:.3f})')

plt.title('Гистограмма распределения остатков модели', fontsize=14)
plt.xlabel('Остатки (разность между фактическими и прогнозными значениями)')
plt.ylabel('Плотность вероятности')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 9. Статистические тесты адекватности
print("\nСТАТИСТИЧЕСКИЕ ТЕСТЫ АДЕКВАТНОСТИ:")
# Тест 1: Дарбина-Уотсона на автокорреляцию
dw_stat = durbin_watson(residuals_clean)
print(f"\n1. Тест Дарбина-Уотсона:")
print(f"   Статистика DW: {dw_stat:.4f}")

if 1.5 <= dw_stat <= 2.5:
    print("Автокорреляция отсутствует")
    dw_result = "Пройден"
else:
    print("Присутствует автокорреляция")
    dw_result = "Не пройден"

# Тест 2: Нормальность распределения остатков
k2_stat, p_value_norm = normaltest(residuals_clean)
print(f"\n2. Тест на нормальность распределения (эксцесс, асимметрия):")
print(f"   Статистика: {k2_stat:.4f}")
print(f"   p-value: {p_value_norm:.4f}")

if p_value_norm > 0.05:
    print("Распределение соответствует нормальному")
    norm_result = "Пройден"
else:
    print("Распределение не соответствует нормальному")
    norm_result = "Не пройден"

# Тест 3: Равенство средней ошибки нулю
t_stat, p_value_mean = ttest_1samp(residuals_clean, popmean=0)
print(f"\n3. Тест на равенство средней ошибки нулю:")
print(f"   t-статистика: {t_stat:.4f}")
print(f"   p-value: {p_value_mean:.4f}")

if p_value_mean > 0.05:
    print("Средняя ошибка равна нулю")
    mean_result = "Пройден"
else:
    print("Средняя ошибка не равна нулю")
    mean_result = "Не пройден"

# Тест 4: Случайность остатков (поворотные точки)
def turning_points_test(residuals):
    n = len(residuals)
    turns = 0
    for i in range(1, n - 1):
        if (residuals.iloc[i] > residuals.iloc[i - 1] and residuals.iloc[i] > residuals.iloc[i + 1]) or \
                (residuals.iloc[i] < residuals.iloc[i - 1] and residuals.iloc[i] < residuals.iloc[i + 1]):
            turns += 1

    expected_turns = 2 * (n - 2) / 3
    var_turns = (16 * n - 29) / 90
    z_score = (turns - expected_turns) / np.sqrt(var_turns)
    return turns, expected_turns, z_score


turns, expected_turns, z_score = turning_points_test(residuals_clean)
print(f"\n4. Тест на случайность (поворотные точки):")
print(f"   Наблюдаемое число поворотных точек: {turns}")
print(f"   Ожидаемое число поворотных точек: {expected_turns:.2f}")
print(f"   Z-статистика: {z_score:.4f}")

if abs(z_score) < 1.96:
    print("Остатки случайны")
    random_result = "Пройден"
else:
    print("Остатки не случайны")
    random_result = "Не пройден"

# 10. Итоговая оценка адекватности
print("---------ИТОГОВАЯ ОЦЕНКА АДЕКВАТНОСТИ МОДЕЛИ---------")

test_results = [dw_result, norm_result, mean_result, random_result]
passed_tests = test_results.count("Пройден")
total_tests = len(test_results)

print(f"\nРезультаты тестов адекватности:")
print(f"Пройдено тестов: {passed_tests} из {total_tests}")

print(f"\nДетализация:")
print(f"1. Тест Дарбина-Уотсона (автокорреляция): {dw_result}")
print(f"2. Тест на нормальность распределения: {norm_result}")
print(f"3. Тест на нулевую среднюю ошибку: {mean_result}")
print(f"4. Тест на случайность остатков: {random_result}")

if passed_tests >= 3:
    print("\nМОДЕЛЬ СЧИТАЕТСЯ АДЕКВАТНОЙ")
    print("Рекомендация: модель можно использовать для прогнозирования")
elif passed_tests >= 2:
    print("\nМОДЕЛЬ УСЛОВНО АДЕКВАТНА")
    print("Рекомендация: использовать с осторожностью, учитывая ограничения")
else:
    print("\nМОДЕЛЬ НЕАДЕКВАТНА")
    print("Рекомендация: рассмотреть другие методы прогнозирования")

# 11. Дополнительные метрики качества
print("---------ДОПОЛНИТЕЛЬНЫЕ МЕТРИКИ КАЧЕСТВА МОДЕЛИ---------")

# Средняя абсолютная ошибка (MAE)
mae = np.mean(np.abs(residuals_clean))
print(f"Средняя абсолютная ошибка (MAE): {mae:.4f}")

# Средняя абсолютная процентная ошибка (MAPE)
mape = np.mean(np.abs(residuals_clean / time_series['value'][-len(residuals_clean):])) * 100
print(f"Средняя абсолютная процентная ошибка (MAPE): {mape:.2f}%")

# Скорректированный R-квадрат
ss_res = np.sum(residuals_clean ** 2)
ss_tot = np.sum(
    (time_series['value'][-len(residuals_clean):] - np.mean(time_series['value'][-len(residuals_clean):])) ** 2)
r_squared = 1 - (ss_res / ss_tot)
print(f"R-квадрат: {r_squared:.4f}")

print(f"\nКраткий прогноз на 2025-2026:")
print("2025 год:")
for i in range(4):
    print(f"  Q{i + 1}: {forecast[i]:.2f}")
print("2026 год:")
for i in range(4, 8):
    print(f"  Q{i - 3}: {forecast[i]:.2f}")

print("АНАЛИЗ ЗАВЕРШЕН")

