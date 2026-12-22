import sys
import carla

client = carla.Client("127.0.0.1", 2000)
client.set_timeout(30.0)
print("server", client.get_server_version(), "client", client.get_client_version())
world = client.get_world()
print("map", world.get_map().name)
print("available_maps", client.get_available_maps())
print("actors", len(world.get_actors()))
print("spawn_points", len(world.get_map().get_spawn_points()))
settings = world.get_settings()
print("settings", settings.synchronous_mode, settings.fixed_delta_seconds, settings.no_rendering_mode)
lib = world.get_blueprint_library()
vehicles = sorted(bp.id for bp in lib.filter("vehicle.*"))
cams = sorted(bp.id for bp in lib.filter("sensor.camera.*"))
print("vehicle_blueprints", len(vehicles), vehicles[:16])
print("camera_blueprints", cams[:30])
for name in ("sensor.camera.rgb", "sensor.camera.depth", "sensor.camera.semantic_segmentation"):
    bp = lib.find(name)
    print(name, "has post_process_profile", bp.has_attribute("post_process_profile"))
