import pyvista as pv
import numpy as np
from pyvista import examples
from math import radians, sin, cos, sqrt, atan2

# -- Input data --
india_coords = np.array([
    [78.9629, 20.5937],
    [77.2090, 28.6139],
    [72.8777, 19.0760],
    [80.2707, 13.0827],
    [88.3639, 22.5726],
])
india_names = ["India center", "New Delhi", "Mumbai", "Chennai", "Kolkata"]

pakistan_coords = np.array([
    [69.3451, 30.3753],
    [73.0479, 33.6844],
    [67.0011, 24.8607],
    [74.3587, 31.5204],
    [71.5805, 34.0150],
])
pakistan_names = ["Pakistan center", "Islamabad", "Karachi", "Lahore", "Peshawar"]

# -- Helper functions --
def lon_lat_to_xyz(lon, lat, radius=1.03):
    lat_rad = np.radians(lat)
    lon_rad = np.radians(lon)
    x = radius * np.cos(lat_rad) * np.cos(lon_rad)
    y = radius * np.cos(lat_rad) * np.sin(lon_rad)
    z = radius * np.sin(lat_rad)
    return -x, -y, z

def haversine_km(coord1, coord2):
    lon1, lat1 = coord1
    lon2, lat2 = coord2
    R = 6371.0
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    dlon, dlat = lon2 - lon1, lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    return R * 2 * atan2(sqrt(a), sqrt(1 - a))

def geodesic_curve_points(p_xyz, q_xyz, n=100, radius=1.035, lift=0.05):
    p = np.array(p_xyz) / np.linalg.norm(p_xyz)
    q = np.array(q_xyz) / np.linalg.norm(q_xyz)
    dot = np.clip(np.dot(p, q), -1.0, 1.0)
    theta = np.arccos(dot)
    if theta < 1e-9:
        return np.tile(p * radius, (n, 1))
    t = np.linspace(0.0, 1.0, n)
    sin_theta = np.sin(theta)
    points = (np.sin((1 - t) * theta)[:, None] / sin_theta) * p + \
             (np.sin(t * theta)[:, None] / sin_theta) * q

    # --- uplift curve ---
    lift_factor = 1 + lift * (1 - (2*t - 1)**2)
    points = points * (radius * lift_factor[:, None])

    return points

# -- Convert coordinates --
india_xyz = np.array([lon_lat_to_xyz(lon, lat) for lon, lat in india_coords])
pakistan_xyz = np.array([lon_lat_to_xyz(lon, lat) for lon, lat in pakistan_coords])

india_city_xyz = india_xyz[1:]
india_city_names = india_names[1:]
india_city_ll = india_coords[1:]

pak_city_xyz = pakistan_xyz[1:]
pak_city_names = pakistan_names[1:]
pak_city_ll = pakistan_coords[1:]

# -- PyVista plot --
plotter = pv.Plotter(window_size=(800, 600))

# Background stars
stars_path = examples.planets.download_stars_sky_background(load=False)
plotter.add_background_image(stars_path)

# Earth mesh + texture
mesh = examples.planets.load_earth()
texture = examples.load_globe_texture()
earth_actor = plotter.add_mesh(mesh, texture=texture)
texture_visible = True

# -- Toggle texture only --
def toggle_texture(state):
    global texture_visible
    texture_visible = state
    if state:
        earth_actor.texture = texture
        earth_actor.mapper.scalar_visibility = True
    else:
        earth_actor.texture = None
        earth_actor.mapper.scalar_visibility = False
        earth_actor.prop.color = (0.5, 0.5, 0.5)  # grey globe
    plotter.render()

# Styled toggle button
plotter.add_checkbox_button_widget(
    callback=toggle_texture,
    value=True,
    position=(10, 10),
    size=40,
    border_size=3,
    color_on="black",         # Inside when ON
    color_off="grey",         # Inside when OFF
    background_color="white"  # Surrounding area
)

# Add city markers
plotter.add_mesh(pv.PolyData(india_city_xyz), color='green', point_size=15, render_points_as_spheres=True)
plotter.add_mesh(pv.PolyData(pak_city_xyz), color='red', point_size=15, render_points_as_spheres=True)

# Add city labels
plotter.add_point_labels(india_city_xyz, india_city_names, text_color='green', font_size=12)
plotter.add_point_labels(pak_city_xyz, pak_city_names, text_color='red', font_size=12)

# Add curved distance lines + labels
for p_ll, p_xyz in zip(pak_city_ll, pak_city_xyz):
    for i_ll, i_xyz in zip(india_city_ll, india_city_xyz):
        curve_pts = geodesic_curve_points(p_xyz, i_xyz, n=100, lift=0.05)
        plotter.add_mesh(pv.lines_from_points(curve_pts), color="yellow", line_width=2)
        dist = haversine_km(p_ll, i_ll)
        mid = curve_pts[len(curve_pts)//2]
        plotter.add_point_labels([mid], [f"{dist:.1f} km"], font_size=10, text_color='white')

plotter.show_axes()
plotter.camera_position = [(3, 3, 1), (0, 0, 0), (0, 0, 1)]

plotter.show()
