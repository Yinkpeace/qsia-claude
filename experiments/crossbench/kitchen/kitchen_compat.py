"""Runtime fix for gymnasium-robotics 1.4.2 under MuJoCo >= 3.17: `np.int32 in (mjtJoint,...)` is False there,
so get_joint_qpos/qvel assert. Compare joint types as ints instead. Patches every loaded module that holds the names."""
import sys
import mujoco
import gymnasium_robotics.utils.mujoco_utils as mu

_FREE, _BALL = int(mujoco.mjtJoint.mjJNT_FREE), int(mujoco.mjtJoint.mjJNT_BALL)
_HINGE, _SLIDE = int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)


def _span(model, name, adr_field, free_dim, ball_dim):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    assert jid != -1, f"Joint with name '{name}' is not part of the model!"
    jt = int(model.jnt_type[jid])
    if jt == _FREE:
        n = free_dim
    elif jt == _BALL:
        n = ball_dim
    else:
        assert jt in (_HINGE, _SLIDE), jt
        n = 1
    start = int(getattr(model, adr_field)[jid])
    return start, start + n


def get_joint_qpos(model, data, name):
    a, b = _span(model, name, 'jnt_qposadr', 7, 4)
    return data.qpos[a:b].copy()


def get_joint_qvel(model, data, name):
    a, b = _span(model, name, 'jnt_dofadr', 6, 3)
    return data.qvel[a:b].copy()


def apply():
    for mod in list(sys.modules.values()):
        if mod is not None and getattr(mod, '__name__', '').startswith('gymnasium_robotics'):
            for fname, fn in (('get_joint_qpos', get_joint_qpos), ('get_joint_qvel', get_joint_qvel)):
                if getattr(mod, fname, None) is not None:
                    setattr(mod, fname, fn)


apply()
