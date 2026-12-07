"""Tests for motor curves and propulsion/mass aggregation."""

import unittest

ENG = """; standard RASP .eng example
TEST 50.8 100 0,3 10 20 Example Manufacturer
0.0 0.0
0.5 10.0
1.0 0.0
"""


class TestEngLoader(unittest.TestCase):
    def test_header_units_curve_and_mass(self):
        from ss_aero_lib import load_eng_string

        engine = load_eng_string(ENG)
        self.assertEqual(engine.name, "TEST")
        self.assertEqual(engine.delays, "0,3")
        self.assertEqual(engine.manufacturer, "Example Manufacturer")
        self.assertAlmostEqual(engine.diameter_m, 0.0508)
        self.assertAlmostEqual(engine.length_m, 0.1)
        self.assertAlmostEqual(engine.propellant_mass_kg, 0.01)
        self.assertAlmostEqual(engine.dry_mass_kg, 0.01)
        self.assertAlmostEqual(engine.thrust_at(0.25), 5.0)
        self.assertAlmostEqual(engine.total_impulse_n_s, 5.0)
        self.assertAlmostEqual(engine.propellant_mass_at(0.5), 0.005)
        self.assertEqual(engine.propellant_mass_at(1.0), 0.0)
        self.assertEqual(engine.thrust_at(1.1), 0.0)

    def test_invalid_engine_data_is_rejected(self):
        from ss_aero_lib import load_eng_string

        with self.assertRaisesRegex(ValueError, "positive total impulse"):
            load_eng_string(
                "TANK 10 10 0 5 10 Vendor\n0 0\n1 0\n")
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            load_eng_string(
                "BAD 10 10 0 1 2 Vendor\n0 1\n0 2\n")
        with self.assertRaisesRegex(ValueError, "propellant mass"):
            load_eng_string(
                "BAD 10 10 0 3 2 Vendor\n0 1\n1 1\n")


class TestPropulsionSystem(unittest.TestCase):
    def test_cluster_thrust_and_ignition_offsets(self):
        from ss_aero_lib import EngineDefinition, MotorInstance, PropulsionSystem, ThrustPoint

        engine = EngineDefinition(
            name="test", diameter_m=0.05, length_m=0.1,
            propellant_mass_kg=0.01, total_mass_kg=0.02,
            thrust_curve=(ThrustPoint(0.0, 0.0),
                          ThrustPoint(1.0, 10.0),
                          ThrustPoint(2.0, 0.0)))
        system = PropulsionSystem([
            MotorInstance(engine, x_m=1.0),
            MotorInstance(engine, x_m=1.0, ignition_s=0.5),
        ])
        state = system.state_at(1.0)
        self.assertAlmostEqual(state.thrust_n, 15.0)
        self.assertAlmostEqual(state.mass_kg, 0.03375)
        self.assertAlmostEqual(state.cg_x_m or 0.0, 1.0)

    def test_mass_only_tank_changes_mass_and_cg_without_thrust(self):
        from ss_aero_lib import MassComponent, PropellantPoint, PropulsionSystem

        tank = MassComponent(
            dry_mass_kg=0.05, x_m=2.0,
            propellant_curve=(PropellantPoint(0.0, 0.2),
                              PropellantPoint(2.0, 0.0)))
        airframe = MassComponent(dry_mass_kg=0.1, x_m=0.5)
        system = PropulsionSystem(mass_components=[tank, airframe])
        full = system.state_at(0.0)
        empty = system.state_at(2.0)
        self.assertEqual(full.thrust_n, 0.0)
        self.assertAlmostEqual(full.mass_kg, 0.35)
        self.assertAlmostEqual(full.cg_x_m or 0.0, 0.55 / 0.35)
        self.assertAlmostEqual(empty.mass_kg, 0.15)
        self.assertAlmostEqual(empty.cg_x_m or 0.0, 1.0)

    def test_empty_vehicle_has_no_center_of_gravity(self):
        from ss_aero_lib import PropulsionSystem

        state = PropulsionSystem().state_at(0.0)
        self.assertEqual(state.mass_kg, 0.0)
        self.assertIsNone(state.cg_x_m)

    def test_invalid_time_is_rejected(self):
        from ss_aero_lib import PropulsionSystem

        with self.assertRaisesRegex(ValueError, "time_s"):
            PropulsionSystem().state_at(-1.0)
