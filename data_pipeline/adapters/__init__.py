"""Importing this package registers every adapter. Add a new layout by adding a module here
(or, for a table in a known layout, a TableSpec in land_vehicle.py or a new TableAdapter)."""
from . import cardiffnav, eth, inavwhu, land_vehicle, ppc, quadrotor, remote_control_car, rig, shikmona, urbannav  # noqa: F401
