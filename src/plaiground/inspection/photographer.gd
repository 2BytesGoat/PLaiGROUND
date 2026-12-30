extends Node

## Stops the game every few ticks of a run and takes a clean picture with a camera and a view of its own.
## The window is minimised, so nothing jumps around on the screen, and it draws by hand: a window that is
## hidden behind another one gets drawn very slowly. photos.py adds this to a throwaway copy of the game.

const SEES := Vector2i(640, 352)  ## how much of the level is in a picture, in the game's pixels
const LARGER := 4

var _last := -1
var _busy := false
var _every := int(OS.get_environment("PHOTO_EVERY"))
var _folder := OS.get_environment("PHOTO_FOLDER")
var _view := SubViewport.new()
var _camera := Camera2D.new()


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	# After everything else, so that the dragon's animation has had its share of this frame.
	process_priority = 1000
	Settings.crt_enabled = false
	var window := get_viewport()
	_view.size = SEES * LARGER
	_view.size_2d_override = SEES
	_view.size_2d_override_stretch = true
	_view.render_target_update_mode = SubViewport.UPDATE_DISABLED
	_view.canvas_item_default_texture_filter = window.canvas_item_default_texture_filter
	_view.snap_2d_transforms_to_pixel = window.snap_2d_transforms_to_pixel
	_view.snap_2d_vertices_to_pixel = window.snap_2d_vertices_to_pixel
	_camera.physics_interpolation_mode = Node.PHYSICS_INTERPOLATION_MODE_OFF
	_view.add_child(_camera)
	add_child(_view)
	get_window().mode = Window.MODE_MINIMIZED


func _process(_delta: float) -> void:
	var main := get_tree().current_scene
	if _busy or main == null or not main.has_node("Players"):
		return
	var player: Node2D = main.get_node("Players").get_child(0) if main.get_node("Players").get_child_count() else null
	if player == null or not "run_tick" in player:
		return
	if player.is_done or player.is_dead:
		print("PHOTOS_DONE finished=%s tick=%d" % [player.is_done, player.run_tick])
		get_tree().quit()
	elif player.started_walking and player.run_tick != _last and player.run_tick % _every == 0:
		_last = player.run_tick
		_take(main, player)


func _take(main: Node, player: Node2D) -> void:
	_busy = true
	get_tree().paused = true
	_view.world_2d = main.get_viewport().world_2d
	main.reset_physics_interpolation()
	_camera.make_current()
	_camera.global_position = (player.global_position / 16.0).floor() * 16.0
	_camera.force_update_scroll()
	await get_tree().process_frame
	_view.render_target_update_mode = SubViewport.UPDATE_ONCE
	RenderingServer.force_draw(false)
	var level: Node2D = main.get_node("Level")
	var to_picture := _view.get_final_transform() * _view.canvas_transform * level.get_global_transform()
	var corner := to_picture * Vector2.ZERO
	var tile := (to_picture * Vector2(16, 0)).x - corner.x
	_view.get_texture().get_image().save_png("%s/%05d.png" % [_folder, _last])
	var place := level.to_local(player.global_position)
	print("PHOTO tick=%d x=%.3f y=%.3f facing=%d left=%.3f top=%.3f tile=%.3f frame=%d" % [
		_last, place.x, place.y, player.facing_direction, corner.x, corner.y, tile,
		player.get_node("Flippable/Sprite").frame])
	get_tree().paused = false
	_busy = false
