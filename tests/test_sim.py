import numpy as np
import pytest

from handoff.sim.env import ZONES, SO101Env
from handoff.sim.expert import ScriptedExpert, rollout_expert
from handoff.sim.kinematics import EEController
from handoff.sim.scene import OBJECTS, SEEN_OBJECTS, UNSEEN_OBJECTS, SceneParams, build_model


@pytest.fixture(scope="module")
def bowl_env():
    return SO101Env("place_in_bowl")


@pytest.fixture(scope="module")
def tube_env():
    return SO101Env("tube_in_rack")


def test_scenes_compile():
    for task in ("place_in_bowl", "tube_in_rack"):
        model = build_model(SceneParams(task=task))
        assert model.nu == 6
    with pytest.raises(ValueError):
        build_model(SceneParams(task="juggle"))
    assert len(SEEN_OBJECTS) == 5 and len(UNSEEN_OBJECTS) == 3


def test_ee_roundtrip(bowl_env):
    """Joint targets of an end-effector action reproduce that action through forward kinematics."""
    ctrl = EEController(bowl_env.model, pitch=1.1)
    bowl_env.reset(seed=0)
    ctrl.reset(bowl_env.joints_deg())
    rng = np.random.default_rng(0)
    for _ in range(20):
        ee = np.array(
            [
                rng.uniform(0.2, 0.3),
                rng.uniform(-0.15, 0.12),
                rng.uniform(0.02, 0.12),
                rng.uniform(-0.6, 0.6),
                rng.uniform(0, 1),
            ]
        )
        joints, ok = ctrl.to_joints(ee)
        assert ok
        back = ctrl.ee_state(joints)
        assert np.allclose(back[:3], ee[:3], atol=1e-3)
        assert abs(back[3] - ee[3]) < 0.02 and abs(back[4] - ee[4]) < 1e-5


def test_unreachable_target_is_flagged(bowl_env):
    ctrl = EEController(bowl_env.model, pitch=1.1)
    bowl_env.reset(seed=0)
    ctrl.reset(bowl_env.joints_deg())
    _, ok = ctrl.to_joints([0.8, 0.0, 0.05, 0.0, 0.5])
    assert not ok and ctrl.last_error > 0.1
    _, ok = ctrl.to_joints([0.25, 0.0, 0.05, 0.0, 0.5])  # the bad target must not poison the next solve
    assert ok


def test_reset_is_deterministic_and_respects_zone(bowl_env):
    a = bowl_env.reset(seed=3, zone=2, obj="cap")
    b = bowl_env.reset(seed=3, zone=2, obj="cap")
    assert np.allclose(a["env"], b["env"]) and np.allclose(a["joints"], b["joints"])
    x0, x1, y0, y1 = ZONES[2]
    assert x0 <= a["env"][0] <= x1 and y0 <= a["env"][1] <= y1
    assert a["ee"].shape == (5,) and a["env"].shape == (6,)


@pytest.mark.parametrize("obj", [o.name for o in OBJECTS])
def test_expert_places_every_object(bowl_env, obj):
    expert = ScriptedExpert(bowl_env, np.random.default_rng(1))
    _, actions, info = rollout_expert(bowl_env, expert, seed=11, zone=1, obj=obj)
    assert info["success"], info
    assert info["stages"] == {"grasp": True, "transport": True, "release": True}
    assert len(actions) < 400


def test_expert_inserts_tube(tube_env):
    expert = ScriptedExpert(tube_env, np.random.default_rng(1))
    _, _, info = rollout_expert(tube_env, expert, seed=5, zone=3)
    assert info["success"] and info["events"] == []


def test_doing_nothing_times_out(bowl_env):
    obs = bowl_env.reset(seed=0)
    info = bowl_env.info(False, False)
    while not info["done"]:
        obs, info = bowl_env.step(obs["joints"])
    assert not info["success"] and info["failure_step"] == "grasp"
    assert [e for _, e in info["events"]] == ["timeout"]


def test_drop_is_labelled(bowl_env):
    """Open the gripper in mid-air during the transport: the episode must record a drop."""
    expert = ScriptedExpert(bowl_env, np.random.default_rng(0), noise=0.0)
    bowl_env.reset(seed=2, zone=0, obj="cube")
    expert.reset()
    info = bowl_env.info(False, False)
    while not info["stages"]["grasp"]:
        _, info = bowl_env.step_ee(expert.act())
    ee = bowl_env.observe()["ee"].copy()
    ee[4] = 0.8
    for _ in range(60):
        _, info = bowl_env.step_ee(ee)
    assert "drop" in [e for _, e in info["events"]]


def test_expert_recovers_from_a_drop(bowl_env):
    expert = ScriptedExpert(bowl_env, np.random.default_rng(0))
    bowl_env.reset(seed=4, zone=3, obj="cylinder")
    expert.reset()
    info = bowl_env.info(False, False)
    while not info["stages"]["grasp"]:
        _, info = bowl_env.step_ee(expert.act())
    ee = bowl_env.observe()["ee"].copy()
    ee[4] = 0.8
    for _ in range(40):
        bowl_env.step_ee(ee)
    expert.reset()  # this is what a takeover does: plan again from the current state
    while not info["done"]:
        _, info = bowl_env.step_ee(expert.act())
    assert info["success"]


def test_rendering():
    pytest.importorskip("OpenGL")
    try:
        env = SO101Env(render_images=True, cameras=("front", "front2", "wrist"))
        obs = env.reset(seed=0)
    except Exception as exc:  # no GL backend on this machine
        pytest.skip(f"offscreen rendering unavailable: {exc}")
    for cam in ("front", "front2", "wrist"):
        img = obs["images"][cam]
        assert img.shape == (96, 96, 3) and img.std() > 5
    env.close()


def test_scripted_operator_gives_up_on_an_unreachable_object():
    from handoff.sim.operator import ScriptedOperator

    env = SO101Env()
    obs = env.reset(seed=0, zone=0, obj="cube", obj_xy=(0.60, 0.0))  # far outside the workspace
    operator = ScriptedOperator(env, np.random.default_rng(0), blend_steps=0, give_up_steps=10)
    operator.reset()
    operator.begin(obs)
    assert operator.abandoned  # seen at a glance: nothing to take over for
    operator.abandoned = False  # ... and if the person tries anyway
    actions = []
    for _ in range(400):
        joints, action = operator.command(obs)
        actions.append(action)
        obs, _ = env.step(joints)
        if operator.abandoned:
            break
    assert operator.abandoned
    # every recorded action is a pose the arm can actually take
    assert (
        np.linalg.norm(np.stack(actions)[:, :2], axis=1).max() < 0.48
    )  # the arm reaches about 0.46 m; the object is at 0.60
