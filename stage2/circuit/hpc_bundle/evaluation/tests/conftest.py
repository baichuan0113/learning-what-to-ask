import pytest

from evaluation.tests.helpers import BUNDLE, CONFIG_PATH, EVAL_DIR  # noqa: F401  (also sets sys.path)


@pytest.fixture(scope="session")
def cfg():
    import yaml
    with open(CONFIG_PATH) as f:
        c = yaml.safe_load(f)
    c["_config_path"] = CONFIG_PATH
    return c


@pytest.fixture(scope="session")
def episodes(cfg):
    import os
    from interactive_environment import load_official_episodes
    return load_official_episodes(os.path.join(BUNDLE, cfg["official_manifest"]))


@pytest.fixture(scope="session")
def prompts(cfg):
    import os
    from interactive_environment import prompt_info
    return prompt_info(os.path.join(BUNDLE, cfg["prompt_dir"]))
