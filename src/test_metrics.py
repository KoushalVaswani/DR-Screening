import numpy as np
from src.metrics import to_grades, qwk, per_class_recall

# 1) Rounding thresholds
raw = [-5.0, 0.4, 0.5, 1.49, 1.5, 2.6, 3.5, 4.9]
grades = to_grades(raw)
print("Grades:", grades.tolist())
assert grades.tolist() == [0, 0, 1, 1, 2, 3, 4, 4]

# 2) Perfect predictions
y_true = np.array([0, 1, 2, 3, 4, 2, 1, 0])
print("Perfect QWK:", qwk(y_true, y_true))
print("Perfect recall:", per_class_recall(y_true, y_true))

# 3) Always predicting 0 (a useless model)
zeros = np.zeros_like(y_true)
print("All-zero QWK:", qwk(y_true, zeros))
print("All-zero recall:", per_class_recall(y_true, zeros))

# 4) Off-by-one mistakes should hurt less than big mistakes
near = np.clip(y_true + 1, 0, 4)
far = np.array([4, 4, 0, 0, 0, 0, 4, 4])
print("Off-by-one QWK:", round(qwk(y_true, near), 3))
print("Big-mistake QWK:", round(qwk(y_true, far), 3))
assert qwk(y_true, near) > qwk(y_true, far)

print("\nOK: metrics work")