import numpy as np

scaler = np.load('scaler_params.npz')
mean = scaler['mean']
scale = scaler['scale']

print("// For scaler_mean:")
print("const float scaler_mean[39] = {")
for i in range(0, 39, 5):
    print("    ", end="")
    for j in range(5):
        if i + j < 39:
            print(f"{mean[i+j]:.6f}f, ", end="")
    print()
print("};")

print("\n// For scaler_scale:")
print("const float scaler_scale[39] = {")
for i in range(0, 39, 5):
    print("    ", end="")
    for j in range(5):
        if i + j < 39:
            print(f"{scale[i+j]:.6f}f, ", end="")
    print()
print("};")
