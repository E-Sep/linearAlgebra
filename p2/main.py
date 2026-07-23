import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

def main():
    # reading data csv
    df = pd.read_csv("dataset.csv", header=None)
    data = df.to_numpy(dtype=float)

    # Separate the feature matrix (A) and the target vector (b)
    A = data[:, :-1]
    b = data[:, -1]

    # data normalizing
    scaler = StandardScaler()
    A_scaled = scaler.fit_transform(A)

    # Least Squares
    # x = (A^T * A)^(-1) * A^T * b  
    x_ls = np.linalg.pinv(A_scaled) @ b
    b_pred_ls = A_scaled @ x_ls

    mse_ls = mean_squared_error(b, b_pred_ls)
    r2_ls = r2_score(b, b_pred_ls)

    # Linear Regression
    reg = LinearRegression(fit_intercept=False)
    reg.fit(A_scaled, b)
    x_reg = reg.coef_
    b_pred_reg = reg.predict(A_scaled)

    mse_reg = mean_squared_error(b, b_pred_reg)
    r2_reg = r2_score(b, b_pred_reg)

    # output print
    print("=" * 55)
    print("   Comparison Results of Least Squares and Linear Regression")
    print("=" * 55)
    
    print("\n[1] Coefficient vector x obtained:")
    print(" - Least Squares:")
    print("  ", np.round(x_ls, 6))
    print(" - Linear Regression:")
    print("  ", np.round(x_reg, 6))

    print("\n[2] Performance evaluation and errors:")
    print(f" - Least Squares -> MSE: {mse_ls:.6e} | R2 Score: {r2_ls:.6f}")
    print(f" - Linear Regression   -> MSE: {mse_reg:.6e} | R2 Score: {r2_reg:.6f}")

    diff = np.max(np.abs(x_ls - x_reg))
    print(f"\n[3] Maximum coefficient difference between the two methods: {diff:.2e}")
    print("=" * 55)

if __name__ == "__main__":
    main()