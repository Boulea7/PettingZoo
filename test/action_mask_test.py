import pytest

from pettingzoo import make
from pettingzoo.test import seed_test
from pettingzoo.test.example_envs import (
    generated_agents_env_action_mask_info_v0,
    generated_agents_env_action_mask_obs_v0,
)
from pettingzoo.utils.env import AECEnv


@pytest.mark.parametrize(
    "env_constructor",
    [
        generated_agents_env_action_mask_info_v0.env,
        generated_agents_env_action_mask_obs_v0.env,
    ],
)
def test_action_mask(env_constructor: type[AECEnv]):
    """Test that environments function deterministically in cases where action mask is in observation, or in info."""
    seed_test(env_constructor)

    # Step through the environment according to example code given in AEC documentation (following action mask)
    env = env_constructor()
    env.reset(seed=42)
    for agent in env.agent_iter():
        observation, reward, termination, truncation, info = env.last()

        if termination or truncation:
            action = None
        else:
            # invalid action masking is optional and environment-dependent
            if "action_mask" in info:
                mask = info["action_mask"]
            elif isinstance(observation, dict) and "action_mask" in observation:
                mask = observation["action_mask"]
            else:
                mask = None
            action = env.action_space(agent).sample(mask)
        env.step(action)
    env.close()


@pytest.mark.parametrize(
    ("env_id", "winning_moves", "rejected_action"),
    [
        ("classic/connect_four", [0, 1, 0, 1, 0, 1, 0], 0),
        ("classic/tictactoe", [0, 3, 1, 4, 2], 5),
    ],
)
def test_terminal_action_mask(env_id, winning_moves, rejected_action):
    env = make("aec", env_id)
    try:
        env.reset(seed=42)
        for move in winning_moves:
            observation, _, terminated, truncated, _ = env.last()
            assert not (terminated or truncated)
            assert observation["action_mask"][move] == 1
            env.step(move)

        with pytest.raises(ValueError, match="the only valid action is None"):
            env.step(rejected_action)

        terminal_rewards = []
        for agent in env.agent_iter():
            observation, reward, terminated, truncated, _ = env.last()
            assert terminated and not truncated
            assert not observation["action_mask"].any()
            assert env.observation_space(agent).contains(observation)
            terminal_rewards.append(reward)
            env.step(None)

        assert terminal_rewards == [-1, 1]
        assert not env.agents
        for agent in env.possible_agents:
            assert not env.observe(agent)["action_mask"].any()

        env.reset(seed=42)
        observation, _, _, _, _ = env.last()
        assert observation["action_mask"].all()
    finally:
        env.close()
