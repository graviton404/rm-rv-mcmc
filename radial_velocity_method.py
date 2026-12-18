"""Radial velocity curve of a binary orbit, and how it changes with each
orbital parameter.

Kepler's equation is solved with Newton-Raphson; the RV curve is
v_r = V_Z + K [cos(omega + f) + e cos(omega)].
"""

import numpy as np
import matplotlib.pyplot as plt

AU_PER_DAY_IN_KM_PER_S = 149597870.7 / 86400.0  # 1 AU/day = 1731.46 km/s

# Finding eccentric anomaly using newton-raphson method
def newtonRaphson(M, e, error = 1e-6, max_iter=100):
    E = M
    for _ in range(max_iter):
        delta = (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
        E -= delta
        if abs(delta) <= error:
            break
    return E

# Finding true anomaly f
def true_anomaly(E, e):
  return 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))

#Finding radial velocity
def radial_velocity(t,T,m1,m2,a,I,e,omega,VZ):
  n = 2 * np.pi / T  # Mean motion (rad/day)
  K = (m2/ (m1 + m2)) * (n * a) *(np.sin(I))/ np.sqrt(1 - e**2)  # in AU/day (a in AU, T in days)
  K = K * AU_PER_DAY_IN_KM_PER_S  # in km/s, the unit of VZ
  M = n * t  # Mean anomaly
  E = np.array([newtonRaphson(Mi,e) for Mi in M]) # solve Kepler's equation
  f = true_anomaly(E, e)  # True anomaly
  return VZ + K * (np.cos(omega + f) + e * np.cos(omega))

#Plotting radial velocity w.r.t time
def radial_velocity_curve():
  vr = radial_velocity(**fixed_params) #calculate radial velocity
  VZ = fixed_params["VZ"]  # Barycenter velocity
  plt.figure(figsize=(10, 6))
  plt.plot(t, vr, label="Radial Velocity")
  plt.axhline(VZ, color="gray", linestyle="--", label="Barycenter Velocity")
  plt.xlabel("Time (days)")
  plt.ylabel("Radial Velocity (km/s)")
  plt.title("Radial Velocity Curve")
  plt.legend()
  plt.grid()

#Plotting the effect of different parameters
def plot_effect_of_parameters(param_values, param_name, fixed_params, transform=lambda x: x):
  print(f"\nFixed Parameter values for varying {param_name}:")
  for key, value in fixed_params.items():
    if key != param_name and key!= 't':
      if key == 'I'or key == 'omega':
        print(f"{key}: {np.rad2deg(value)}")
      else:
        print(f"{key}: {value}")
  plt.figure(figsize =(10,6))
  for value in param_values:
    if param_name == 'm2':
      params = fixed_params.copy()
      params[param_name] = transform(value)
      vr = radial_velocity(**params)
      plt.plot(t, vr, label=f"q = {value} (m2 = {params[param_name]} Msun)")
    else:
      params = fixed_params.copy()
      params[param_name] = transform(value)
      vr = radial_velocity(**params)
      plt.plot(t, vr, label=f"{param_name} = {value}")
  plt.xlabel("Time (days)")
  plt.ylabel("Radial Velocity (km/s)")
  if param_name == 'm2':
    plt.title(f"Effect of mass ratio (q=m2/m1) on Radial Velocity Curve")
  else:
    plt.title(f"Effect of {param_name} on Radial Velocity Curve")
  plt.legend()
  plt.grid()


# Fixed parameters
t = np.linspace(5 * 359.51, 3998.1, 2000)  # days, increasing (about 6 orbital periods)
fixed_params = {
    "t": t,
    "T": 359.51,
    "m1": 1.43,
    "m2": 1.00,
    "a": 0.993,
    "I": np.radians(90),
    "e": 0.847,
    "omega": np.radians(52.2),
    "VZ": -68.540,
}

radial_velocity_curve()
plot_effect_of_parameters([0.0, 0.3, 0.6, 0.9], "e", fixed_params)
plot_effect_of_parameters([0.5, 1.0, 2.0, 3.0], "a", fixed_params)
plot_effect_of_parameters([0,45,90,135],"omega", {**fixed_params, "e":0.2}, transform=np.radians)
plot_effect_of_parameters([10, 30, 60, 90], "I", {**fixed_params, "T": 365, "e": 0.6, "a": 3, "omega": np.radians(135)}, transform=np.radians)
plot_effect_of_parameters([0.1, 0.3, 0.6, 1.0, 2.0, 5.0], "m2", fixed_params, transform=lambda q: q * fixed_params["m1"])
plot_effect_of_parameters([100, 200, 365, 600], "T", fixed_params)
plot_effect_of_parameters([-68.6,-68.5,-68.4,-68.3], "VZ", fixed_params)

plt.show()
