extends Node

## Stops the game every few ticks of a run and takes a clean picture with its own camera.
## photos.py adds it to a throwaway copy of the game, and reads what it prints.

var _last := -1
var _busy := false
var _every := int(OS.get_environment("PHOTO_EVERY"))
var _folder := OS.get_environment("PHOTO_FOLDER")


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	# After everything else, so that the dragon's animation has had its share of this frame.
	process_priority = 1000
	Settings.crt_enabled = false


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
	for layer in main.get_children():
		if layer is CanvasLayer:
			layer.visible = false
	# The game's own camera does not move while the game is paused.
	var camera := Camera2D.new()
	camera.physics_interpolation_mode = Node.PHYSICS_INTERPOLATION_MODE_OFF
	camera.process_mode = Node.PROCESS_MODE_ALWAYS
	add_child(camera)
	camera.global_position = (player.global_position / 16.0).floor() * 16.0
	main.reset_physics_interpolation()
	camera.make_current()
	camera.force_update_scroll()
	await get_tree().process_frame
	await get_tree().process_frame
	await RenderingServer.frame_post_draw
	var level: Node2D = main.get_node("Level")
	var to_picture := get_viewport().get_final_transform() * level.get_global_transform_with_canvas()
	var corner := to_picture * Vector2.ZERO
	var tile := (to_picture * Vector2(16, 0)).x - corner.x
	get_viewport().get_texture().get_image().save_png("%s/%05d.png" % [_folder, _last])
	var place := level.to_local(player.global_position)
	print("PHOTO tick=%d x=%.3f y=%.3f facing=%d left=%.3f top=%.3f tile=%.3f frame=%d" % [
		_last, place.x, place.y, player.facing_direction, corner.x, corner.y, tile,
		player.get_node("Flippable/Sprite").frame])
	main.get_node("Camera2D").make_current()
	camera.queue_free()
	get_tree().paused = false
	_busy = false
