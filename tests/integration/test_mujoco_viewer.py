"""MuJoCo display layer tests. Run in .mujoco_venv without a display."""

import unittest

import numpy as np

try:
    import mujoco as mj
except ImportError:
    mj = None


@unittest.skipIf(mj is None, "Requires .mujoco_venv")
class TestMuJoCoViewer(unittest.TestCase):
    def setUp(self):
        self.model = mj.MjModel.from_xml_string(
            """<mujoco>
              <asset><mesh name="piece" vertex="0 0 0 1 0 0 0 1 0 0 0 1"/></asset>
              <worldbody>
                <geom name="ground_plane" type="plane" size="0 0 .1"/>
                <body name="room">
                  <geom group="3" type="box" size="1 1 1"/>
                </body>
                <body name="cabinet">
                  <geom type="mesh" mesh="piece" contype="0" conaffinity="0"/>
                  <geom name="hull_a" group="3" type="mesh" mesh="piece"/>
                  <body name="drawer">
                    <geom name="hull_b" group="3" type="mesh" mesh="piece"/>
                  </body>
                </body>
              </worldbody>
            </mujoco>"""
        )

    def test_selecting_view_is_exclusive_and_repeatable(self):
        from scenesmith.sim_export.viewer import prepare_model, select_view

        model = self.model
        contacts = model.geom_contype.copy()
        prepare_model(model, None)
        np.testing.assert_array_equal(model.geom_group, [5, 4, 2, 3, 3])
        np.testing.assert_array_equal(model.geom_contype, contacts)
        self.assertFalse(np.array_equal(model.geom_rgba[3], model.geom_rgba[4]))
        opt = mj.MjvOption()
        for key in [3, 3, 2, 2, 4, 3]:
            select_view(opt, key)
            np.testing.assert_array_equal(np.flatnonzero(opt.geomgroup), [key])

    def test_filter_includes_child_links(self):
        from scenesmith.sim_export.viewer import prepare_model

        prepare_model(self.model, "Cabinet")
        np.testing.assert_array_equal(self.model.geom_group, [0, 0, 2, 3, 3])
        with self.assertRaisesRegex(ValueError, "No body"):
            prepare_model(self.model, "missing")
