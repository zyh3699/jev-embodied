from types import SimpleNamespace
import unittest

from embodied_jev.robotwin_worker import audit_physics_state


class Body:
    name = "body"
    def get_pose(self): return SimpleNamespace(p=[0.,0.,0.], q=[1.,0.,0.,0.])
    def get_velocity(self): return [0.,0.,0.]
    def get_angular_velocity(self): return [0.,0.,0.]
    def get_qpos(self): return [0.]*14
    def get_qvel(self): return [0.]*14


class AuditWorkerTests(unittest.TestCase):
    def test_available_actor_and_joint_velocities_are_read_only_evidence(self):
        body = Body()
        env = SimpleNamespace(scene=SimpleNamespace(get_all_actors=lambda: [body], get_all_articulations=lambda: [body]),
                              take_action_cnt=10, step_lim=100, eval_success=False)
        value = audit_physics_state(env, {"python": "a"*64})
        self.assertTrue(value["complete"])
        self.assertEqual(value["actors"]["body#0"]["linear_velocity"], [0.]*3)
        self.assertEqual(value["articulations"]["body#0"]["qvel"], [0.]*14)
        self.assertNotIn("observation", value)

    def test_unavailable_bindings_do_not_fabricate_a_state(self):
        value = audit_physics_state(SimpleNamespace(scene=object()), {})
        self.assertFalse(value["complete"])
        self.assertTrue(value["errors"])


if __name__ == "__main__":
    unittest.main()
