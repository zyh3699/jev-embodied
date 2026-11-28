"""Process-local SAPIEN 3 device affinity; no installed/upstream files edited."""
import os
import re


def pci_identity(value):
    numbers = re.findall(r"[0-9a-fA-F]+", value.removeprefix("pci:"))
    if len(numbers) not in (3, 4):
        raise ValueError("Unexpected PCI bus identifier: " + value)
    return tuple(int(n, 16) for n in (numbers if len(numbers) == 4 else numbers + ["0"]))


def configure_render_device():
    alias = os.environ.get("ROBOTWIN_RENDER_DEVICE")
    if not alias:
        return None
    if alias != "cuda:0":
        raise ValueError("A lane must expose exactly one CUDA device and use logical cuda:0")
    import sapien
    import sapien.core
    import sapien.wrapper.scene as scene_module
    import sapien.wrapper.renderer as renderer_module
    device = sapien.Device(alias)
    expected = os.environ.get("ROBOTWIN_EXPECTED_PCI_BUS_ID")
    if device.cuda_id != 0 or not device.can_render() or (expected and pci_identity(device.pci_string) != pci_identity(expected)):
        raise ValueError(f"SAPIEN renderer device mismatch: {device}; expected PCI {expected}")
    original_scene_init = scene_module.Scene.__init__

    def scene_init(self, systems=None):
        if systems is None:
            systems = [sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem(device)]
        original_scene_init(self, systems=systems)

    class PinnedRenderer(renderer_module.SapienRenderer):
        def __init__(self, **kwargs):
            # SAPIEN 3's legacy wrapper silently ignores **args. Call its
            # documented native constructor to preserve explicit GPU selection.
            renderer_module._SapienRenderer.__init__(self, device=device)

    scene_module.Scene.__init__ = scene_init
    sapien.SapienRenderer = PinnedRenderer
    sapien.core.SapienRenderer = PinnedRenderer
    return {"device": str(device), "pci_bus_id": device.pci_string, "cuda_id": device.cuda_id,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
