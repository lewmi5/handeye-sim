from handeye_sim.board_randomizer import BoardRandomizer
from handeye_sim.camera_randomizer import CameraRandomizer
from handeye_sim.robot import RobotController
from handeye_sim.scene_randomizer import SceneRandomizer
from handeye_sim.types import BoardConfig, BoardPose, CameraConfig, CameraPose, SpatialBounds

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
    return "Hello from handeye_sim!"
