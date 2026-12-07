# ================================
# 1. IMPORTS
# ================================
import pandas as pd
import numpy as np
import pickle

# ================================
# 2. INPUT DATA
# ================================
df = pd.read_csv('weatherAUS.csv')
df = df.dropna(subset=[
    'RainToday', 'Humidity9am', 'Humidity3pm',
    'Pressure9am', 'Pressure3pm', 'MaxTemp', 'MinTemp',
    'RainTomorrow', 'Cloud9am', 'Cloud3pm',
    'WindSpeed9am', 'WindSpeed3pm'
])
df['RainTomorrow'] = df['RainTomorrow'].map({'Yes': 1, 'No': 0})
df['RainToday']    = df['RainToday'].map({'Yes': 1, 'No': 0})

# ================================
# 3. DATASET
# ================================
x = df[[
    'Humidity9am', 'Humidity3pm',
    'Pressure9am', 'Pressure3pm',
    'MaxTemp',     'MinTemp',
    'Cloud9am',    'Cloud3pm',
    'WindSpeed9am','WindSpeed3pm',
    'RainToday'
]].values
y = df['RainTomorrow'].values.astype(float)

# normalize
x_min = x.min(axis=0)
x_max = x.max(axis=0)
x     = (x - x_min) / (x_max - x_min)

# ================================
# 4. ACTIVATION FUNCTION
# ================================
def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))

# ================================
# 5. INITIALIZE
# ================================
m          = np.zeros(x.shape[1])
b          = 0
lr         = 0.1
epochs     = 10000
loss_history = []

# ================================
# 6. REPEAT TRAINING (the loop)
# ================================
for i in range(epochs):

    # ----------------------------
    # 7. FORWARD PASS
    # ----------------------------
    z = np.dot(x, m) + b

    # ----------------------------
    # 8. PREDICTION
    # ----------------------------
    y_pred = sigmoid(z)#--- This gives exactly zero(0.00000000000) and exactly one(1.0000000).
                       #--- To prevent this problem New prediction variable is created(Y_pred_safe) and np.clip performed.

    # ----------------------------
    # 9. COMPUTE LOSS
    # ----------------------------
    eps         = 1e-15
    y_pred_safe = np.clip(y_pred, eps, 1 - eps)#--minimum allowed value = 0.000000000000001   (not 0)
                                               #--maximum allowed value = 0.999999999999999   (not 1)
    Loss        = -np.mean(
        y * np.log(y_pred_safe) +
        (1 - y) * np.log(1 - y_pred_safe)
    )

    # ----------------------------
    # 10. BACKPROPAGATION +
    #     COMPUTE GRADIENTS
    # ----------------------------
    New_m = 1/len(x) * np.dot(x.T, (y_pred - y))
    New_b = 1/len(x) * np.sum(y_pred - y)

    # ----------------------------
    # 11. UPDATE WEIGHTS
    # ----------------------------
    m = m - (lr * New_m)
    b = b - (lr * New_b)

    loss_history.append(Loss)

    if i % 1000 == 0:
        print(f"Epoch {i} | Loss: {Loss:.4f}")

# ================================
# ACCURACY
# ================================
y_pred_final = sigmoid(np.dot(x, m) + b)
predictions  = (y_pred_final >= 0.5).astype(int)
accuracy     = np.mean(predictions == y) * 100
print(f"\nAccuracy: {accuracy:.2f}%")

# ================================
# SAVE MODEL
# ================================
model_data = {
    'm':     m,
    'b':     b,
    'x_min': x_min,
    'x_max': x_max
}
with open('model.pkl', 'wb') as f:
    pickle.dump(model_data, f)

print("Model saved to model.pkl ✅")