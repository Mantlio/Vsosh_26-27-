import dearpygui.dearpygui as dpg

from gui import App

def main():
    dpg.create_context()
    app = None

    try:
        app = App()
        app.build()

        dpg.create_viewport(
            title="ArUco Line Tracker — Robot Control",
            width=1740,
            height=930,
            resizable=True,
        )
        dpg.setup_dearpygui()
        dpg.show_viewport()
        dpg.set_primary_window("main", True)

        while dpg.is_dearpygui_running():
            app.tick()

            while not app.serial_queue.empty():
                message = app.serial_queue.get()
                app.add_serial_output(message)

            dpg.render_dearpygui_frame()

            if app.serial_autoscroll_pending and dpg.does_item_exist("serial_output"):
                try:
                    dpg.set_y_scroll(
                        "serial_output",
                        dpg.get_y_scroll_max("serial_output"),
                    )
                    app.serial_autoscroll_pending = False
                except Exception:
                    pass

    finally:
        if app is not None:
            try:
                app.stop()
            except Exception:
                pass
            try:
                app.disconnect_serial()
            except Exception:
                pass

        dpg.destroy_context()


if __name__ == "__main__":
    main()
