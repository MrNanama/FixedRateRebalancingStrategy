from typing import Optional

from pydantic_settings import SettingsConfigDict

from rdagent.components.coder.CoSTEER.config import CoSTEERSettings
from rdagent.utils.env import Env, QlibCondaConf, QlibCondaEnv, QTDockerEnv


class ModelCoSTEERSettings(CoSTEERSettings):
    model_config = SettingsConfigDict(env_prefix="MODEL_CoSTEER_")

    env_type: str = "conda"  # or "docker"
    """Environment to run model code in coder and runner: 'conda' for local conda env, 'docker' for Docker container"""


def get_model_env(
    conf_type: Optional[str] = None,
    extra_volumes: dict = {},
    running_timeout_period: Optional[int] = None,
    enable_cache: Optional[bool] = None,
) -> Env:
    conf = ModelCoSTEERSettings()
    if conf.env_type == "docker":
        env = QTDockerEnv()
    elif conf.env_type == "conda":
        env = QlibCondaEnv(conf=QlibCondaConf())
    else:
        raise ValueError(f"Unknown env type: {conf.env_type}")

    if extra_volumes:  # don't wipe the configured volumes (e.g. QLIB_DOCKER_EXTRA_VOLUMES) with an empty default
        env.conf.extra_volumes = extra_volumes.copy()
    if running_timeout_period is not None:  # avoid mutating the shared default conf with a 600s cap
        env.conf.running_timeout_period = running_timeout_period
    if enable_cache is not None:
        env.conf.enable_cache = enable_cache
    env.prepare()
    return env


MODEL_COSTEER_SETTINGS = ModelCoSTEERSettings()
