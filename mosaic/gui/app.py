"""Entry point: `mosaic` (or `python -m mosaic.gui.app`)."""
import argparse
import logging
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mosaic", description="Astro imaging for the QHY5III178")
    ap.add_argument("--sim", action="store_true", help="start with the simulated camera selected")
    ap.add_argument("--sky", action="store_true",
                    help="with --sim: the simulated camera sees the catalogue sky at the simulated mount")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(asctime)s %(message)s")

    from PyQt6 import QtWidgets
    from .mainwindow import Context, MainWindow

    app = QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName("mosaic")
    app.setOrganizationName("mosaic")
    ctx = Context(app)
    win = MainWindow(ctx)
    if a.sim:
        win.camera_panel.sim.setChecked(True)
        if a.sky:
            win.camera_panel.sim_source.setCurrentIndex(1)
            win.mount_panel.port.setCurrentText("Simulated mount")
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
