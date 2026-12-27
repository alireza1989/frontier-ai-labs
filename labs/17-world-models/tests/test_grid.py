"""MiniGrid tasks, the grid world model's loss and the imagined environment."""

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.cpu


def test_vecgrid_counts_every_real_step_and_resets_finished_episodes(gridworld):
    env = gridworld.VecGrid("empty", n=4, seed=0)
    n_actions = len(gridworld.TASKS["empty"].actions)
    for _ in range(200):  # more than one episode's worth of random steps for some copies
        env.step(torch.randint(n_actions, (4,)))
    assert env.steps == 4 * 200
    assert env.obs.shape == (4, 48, 48, 3)
    assert len(env.finished) > 0


def test_evaluate_is_repeatable_and_does_not_need_training(gridworld):
    def act(obs):  # always move forward
        return torch.full((len(obs),), 2)

    a = gridworld.evaluate(act, "empty", n_episodes=8, seed=123)
    b = gridworld.evaluate(act, "empty", n_episodes=8, seed=123)
    assert a == b
    assert 0.0 <= a["success"] <= 1.0


def test_goal_reward_is_one_minus_point_nine_times_the_time_used(gridworld):
    # Walk forward and turn when needed with a scripted policy; any success must pay
    # between 0.1 and 1.
    env = gridworld.make_env("empty")
    rewards = []
    for seed in range(10):
        obs, _ = env.reset(seed=seed)
        for t in range(144):
            a = gridworld.TASKS["empty"].actions[2 if t % 5 else 1]
            obs, r, terminated, truncated, _ = env.step(a)
            if terminated or truncated:
                rewards.append(r)
                break
    assert all(r == 0 or 0.1 <= r <= 1 for r in rewards)


def test_world_model_loss_ignores_steps_outside_the_episode(gridmodel):
    torch.manual_seed(0)
    model = gridmodel.GridWorldModel("empty")
    B, K, D = 3, 4, gridmodel.LATENT
    z, z_next = torch.randn(B, K, D), torch.randn(B, K, D)
    action = torch.randint(3, (B, K))
    reward, term, t = torch.rand(B, K), torch.zeros(B, K), torch.arange(K).repeat(B, 1)
    valid = torch.tensor([[1.0, 1, 0, 0]] * B)
    loss, parts = model.__class__ and gridmodel.world_model_loss(
        model, z, z_next, action, reward, term, t, valid
    )
    # Garbage in the padded steps must not change the loss.
    z_next2, reward2 = z_next.clone(), reward.clone()
    z_next2[:, 2:], reward2[:, 2:] = 99.0, 99.0
    loss2, _ = gridmodel.world_model_loss(model, z, z_next2, action, reward2, term, t, valid)
    assert loss.item() == pytest.approx(loss2.item(), rel=1e-5)
    assert set(parts) == {"latent", "reward", "done"}


def test_world_model_loss_trains_the_heads_to_predict(gridmodel):
    torch.manual_seed(0)
    model = gridmodel.GridWorldModel("empty")
    B, K, D = 64, 2, gridmodel.LATENT
    z = torch.randn(B, K, D).tanh()
    action = torch.randint(3, (B, K))
    # A rule to learn: action 2 moves the latent by +0.1 in every dimension, and pays 1 at the end.
    z_next = (z + 0.1 * (action == 2)[..., None].float()).clamp(-1, 1)
    reward = (action == 2).float()
    term = (action == 2).float()
    t = torch.zeros(B, K, dtype=torch.long)
    valid = torch.ones(B, K)
    opt = torch.optim.Adam(
        [p for n, p in model.named_parameters() if not n.startswith("ae.")], lr=3e-3
    )
    first = None
    for _ in range(300):
        loss, parts = gridmodel.world_model_loss(model, z, z_next, action, reward, term, t, valid)
        first = first or loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.2 * first


def test_dream_env_resets_when_done_and_counts_imagined_steps(gridmodel):
    torch.manual_seed(0)
    model = gridmodel.GridWorldModel("empty")
    for p in model.parameters():
        p.requires_grad_(False)
    starts = torch.zeros(5, gridmodel.LATENT)
    env = gridmodel.DreamEnv(model, starts, n=6)
    seen_reset = False
    for _ in range(model.max_steps + 2):
        z, r, done = env.step(torch.zeros(6, dtype=torch.long))
        assert z.shape == (6, gridmodel.LATENT) and z.abs().max() <= 1.0
        seen_reset |= bool(done.any())
    assert seen_reset  # the time limit ends every imagined game
    assert env.steps == 6 * (model.max_steps + 2)


def test_buffer_rows_line_up_frame_before_and_after(gridmodel, gridworld):
    frames = np.arange(4 * 2).reshape(4, 2).astype(np.uint8)[..., None, None, None] * np.ones(
        (1, 1, 1, 1, 3), np.uint8
    )
    ep = gridworld.Episode(
        frames[:, 0], np.array([0, 1, 2]), np.array([0, 0, 0.5], np.float32), True
    )
    buf = gridmodel.Buffer()
    buf.add(ep)
    buf.add(ep)
    arr = buf.arrays()
    assert buf.steps == 6 and len(arr["action"]) == 6
    assert (arr["obs"][1] == ep.frames[1]).all() and (arr["next_obs"][1] == ep.frames[2]).all()
    assert arr["term"].tolist() == [0, 0, 1, 0, 0, 1]
    assert arr["t"].tolist() == [0, 1, 2, 0, 1, 2]
    assert arr["ep"].tolist() == [0, 0, 0, 1, 1, 1]
