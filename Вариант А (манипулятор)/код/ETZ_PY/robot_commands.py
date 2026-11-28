SHARED_FUNCTIONS = {}


def add_function(func):
    SHARED_FUNCTIONS[func.__name__] = func
    return func


def send_robot_command(app, command):
    return app.send_and_wait(command)


def move(app, x, y, z, feed=None):
    command = f"MOVE {x} {y} {z}"
    if feed is not None:
        command += f" {feed}"
    return send_robot_command(app, command)


def link(app, angle0, angle1):
    return send_robot_command(app, f"LINK {angle0} {angle1}")


def axis0(app, angle):
    return send_robot_command(app, f"AXIS0 {angle}")


def axis1(app, angle):
    return send_robot_command(app, f"AXIS1 {angle}")


def movex(app, x, feed=None):
    command = f"MOVEX {x}"
    if feed is not None:
        command += f" {feed}"
    return send_robot_command(app, command)


def grab(app):
    return send_robot_command(app, "GRAB")


def release(app):
    return send_robot_command(app, "RELEASE")


def toggle(app):
    return send_robot_command(app, "TOGGLE")


def calib(app):
    return send_robot_command(app, "HOME")


def led_on(app):
    return send_robot_command(app, "LED_ON")


def led_off(app):
    return send_robot_command(app, "LED_OFF")


def magnet(app):
    return send_robot_command(app, "MAGNET")


def stop_magnet(app):
    return send_robot_command(app, "STOPMAGNET")


@add_function
def photo(app):
    if not calib(app):
        return False
    if not link(app, 110, -90):
        return False
    for i in range(1, 20):
        link(app, 110, -90 + i * 2)
        if len(app.last_marker_ids) == 2:
            link(app, 110, -90 + i * 2 + 1)
            break
    for i in range(1, 200):
        movex(app, i * 2)
        if len(app.last_marker_ids) == 3:
            movex(app, i * 2 + 30)
            break


@add_function
def home(app):
    if not calib(app):
        return False
    return link(app, 112, -160)
