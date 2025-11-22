import sympy as sp
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

# -----------------------------
# Functions
# -----------------------------
x, y = sp.symbols('x y')
z_form = sp.sin(5 * x) * sp.cos(5 * y) / 5

dz_dx_function = sp.lambdify((x, y), sp.diff(z_form, x), 'numpy')
dz_dy_function = sp.lambdify((x, y), sp.diff(z_form, y), 'numpy')
z_function = sp.lambdify((x, y), z_form, 'numpy')

learning_rate = 0.01

# -----------------------------
# Meshgrid
# -----------------------------
x_range = np.arange(-1, 1, 0.05)
y_range = np.arange(-1, 1, 0.05)
X, Y = np.meshgrid(x_range, y_range)
Z = z_function(X, Y)

# -----------------------------
# Figure Layout
# -----------------------------
plt.ion()
fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(111, projection='3d')
plt.subplots_adjust(bottom=0.25)

ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.9)

# Initial ball position
start_x = -1.4
start_y = 0.6
start_z = z_function(start_x, start_y)

ball = ax.scatter(start_x, start_y, start_z, color='magenta', s=50)

# -----------------------------
# Gradient Descent Function
# -----------------------------
def run_descent(sx, sy):
    x_pos = sx
    y_pos = sy
    z_pos = z_function(x_pos, y_pos)

    # Reset ball
    ball._offsets3d = ([x_pos], [y_pos], [z_pos])
    plt.pause(0.05)

    # Run GD
    for step in range(80):
        dz_dx = dz_dx_function(x_pos, y_pos)
        dz_dy = dz_dy_function(x_pos, y_pos)

        x_pos -= learning_rate * dz_dx
        y_pos -= learning_rate * dz_dy
        z_pos = z_function(x_pos, y_pos)

        ball._offsets3d = ([x_pos], [y_pos], [z_pos])
        plt.pause(0.03)


# -----------------------------
# SLIDERS
# -----------------------------
slider_ax_x = plt.axes([0.15, 0.12, 0.7, 0.03], facecolor="#eeeeee")
slider_ax_y = plt.axes([0.15, 0.07, 0.7, 0.03], facecolor="#eeeeee")

slider_x = Slider(slider_ax_x, "Start X", -1, 1, valinit=start_x)
slider_y = Slider(slider_ax_y, "Start Y", -1, 1, valinit=start_y)

# When slider moves → restart gradient descent
def update(val):
    sx = slider_x.val
    sy = slider_y.val
    run_descent(sx, sy)

slider_x.on_changed(update)
slider_y.on_changed(update)

# Initial run
run_descent(start_x, start_y)

plt.ioff()
plt.show()
