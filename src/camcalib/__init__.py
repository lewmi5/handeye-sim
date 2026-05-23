from camcalib.board_randomizer import BoardRandomizer
from camcalib.camera_randomizer import CameraRandomizer
from camcalib.robot import RobotController
from camcalib.scene_randomizer import SceneRandomizer
from camcalib.types import BoardConfig, BoardPose, CameraConfig, CameraPose, SpatialBounds

__all__ = [
    "BoardConfig",
    "BoardPose",
    "BoardRandomizer",
    "CameraConfig",
    "CameraPose",
    "CameraRandomizer",
    "RobotController",
    "SceneRandomizer",
    "SpatialBounds",
]


def hello() -> str:
    return "Hello from camcalib!"
