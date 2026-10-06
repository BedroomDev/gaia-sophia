"""Output devices (sphere, projection) and their manager."""

from gaia.devices.base import ProjectionDevice, SphereDevice
from gaia.devices.manager import DeviceManager

__all__ = ["DeviceManager", "ProjectionDevice", "SphereDevice"]
