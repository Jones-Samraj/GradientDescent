import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from matplotlib.widgets import Slider

# -----------------------------------------------------------
# Math setup
# -----------------------------------------------------------
x = sp.Symbol('x')
y_expr = x**2
y_deriv_expr = sp.diff(y_expr, x)

y_function = sp.lambdify(x, y_expr, 'numpy')
y_derivative = sp.lambdify(x, y_deriv_expr, 'numpy')

learning_rate = 0.01
starting_x = 8

x_range = np.linspace(-10, 10, 400)
y_range = y_function(x_range)

# -----------------------------------------------------------
# Plot UI Setup
# -----------------------------------------------------------
plt.ion()
fig, ax = plt.subplots(figsize=(10, 6))
plt.subplots_adjust(bottom=0.28)

fig.patch.set_facecolor("#f7f7f7")
ax.set_facecolor("#ffffff")

ax.grid(True, linestyle="--", linewidth=0.4, color="#aaaaaa", alpha=0.5)

ax.set_title("Gradient Descent on  y = x²", fontsize=16, fontweight="bold")
ax.set_xlabel("x-axis", fontsize=12)
ax.set_ylabel("y-axis", fontsize=12)

ax.plot(x_range, y_range, color="#0077cc", linewidth=2.5, label="Function: y = x²")

start_y = y_function(starting_x)
point, = ax.plot([starting_x], [start_y], 'o', markersize=10,
                 color="#cc0000", label="Current Position")

descent_line, = ax.plot([], [], color="#9900cc", linewidth=2.5, label="Descent Step")

coord_text = ax.text(starting_x, start_y + 1,
                     f"({starting_x:.2f}, {start_y:.2f})",
                     color="black", fontsize=11,
                     ha='center',
                     bbox=dict(facecolor="white", edgecolor="gray", boxstyle="round"))

ax.legend(frameon=True, facecolor="white")

# -----------------------------------------------------------
# Slider UI
# -----------------------------------------------------------
ax_slider = plt.axes([0.15, 0.12, 0.7, 0.04], facecolor="#eeeeee")
slider = Slider(ax_slider, 'Starting X', -10, 10, valinit=8,
                color="#44bb44", valstep=0.1)

# -----------------------------------------------------------
# Gradient Descent Function (called each time slider moves)
# -----------------------------------------------------------
def run_descent(start_x):
    x_val = start_x
    y_val = y_function(x_val)

    # Reset text, point
    point.set_data([x_val], [y_val])
    coord_text.set_position((x_val, y_val + 1))
    coord_text.set_text(f"({x_val:.2f}, {y_val:.2f})")
    descent_line.set_data([], [])

    fig.canvas.draw_idle()
    plt.pause(0.1)

    # Gradient descent loop
    for step in range(400):
        new_x = x_val - learning_rate * y_derivative(x_val)
        new_y = y_function(new_x)

        if abs(new_x - x_val) < 1e-3:
            break

        descent_line.set_data([x_val, new_x], [y_val, new_y])
        point.set_data([new_x], [new_y])
        coord_text.set_position((new_x, new_y + 1))
        coord_text.set_text(f"({new_x:.2f}, {new_y:.2f})")

        fig.canvas.draw_idle()
        plt.pause(0.03)

        x_val, y_val = new_x, new_y

# -----------------------------------------------------------
# Slider Event
# -----------------------------------------------------------
def update(val):
    run_descent(slider.val)

slider.on_changed(update)

# Initial Run
run_descent(starting_x)

plt.ioff()
plt.show()
