"""Clean quasi-static plant for the 2010--2015 third-generation Prius.

The model contains vehicle/component physics and actuator saturation only.

Canonical input for one time step
---------------------------------
* vehicle speed at the beginning of the step;
* constant acceleration during the step;
* commanded engine speed and engine torque;
* battery SOC and step duration.

MG1 torque and speed are imposed by the P410 power-split device.  MG2 supplies
the remaining wheel torque algebraically.  Physical component and battery
limits may clip the commands; any unmet wheel or electrical demand is reported.

Model boundary
--------------
This is a backward-looking, quasi-static plant.  Temperature, road grade,
component ageing, shaft inertia, engine start transients, mechanical gear loss,
and detailed boost-converter loss are outside its boundary.  Mechanical gears
and the boost converter are ideal.  Component efficiency maps are used only to
calculate losses; they never select an operating point.

Primary public sources
----------------------
* Toyota third-generation Prius UK launch pack (2009).
* ORNL/TM-2010/253, Evaluation of the 2010 Toyota Prius HSD System.
* INL/EXT-13-28025, 2010 Toyota Prius VIN 0462 Battery Test Results.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import numpy as np


MODEL_VERSION = "PRIUS_GEN3_P410_PLANT_V2_CLEAN"
MODEL_ARCHITECTURE = "PRIUS_GEN3_P410_POWER_SPLIT"


@dataclass(frozen=True)
class _EngineState:
    on: bool
    speed_rad_s: float
    torque_nm: float
    power_w: float
    fuel_g_s: float
    efficiency: float
    mg1_speed_rad_s: float
    mg1_torque_nm: float
    mg1_mechanical_power_w: float
    ring_torque_nm: float
    ring_mechanical_power_w: float
    speed_command_limited: bool
    torque_command_limited: bool
    protection_spin: bool
    kinematic_infeasible: bool


class PriusGen3Plant:
    """Pure quasi-static P410 plant.

    Sign convention
    ---------------
    * Forward wheel torque and power are positive.
    * Machine mechanical/DC power is positive for motoring and negative for
      generating.
    * Battery power/current is positive on discharge and negative on charge.
    * Friction-brake wheel power is zero or negative.
    """

    def __init__(self, payload_mass_kg: float = 0.0):
        if not np.isfinite(payload_mass_kg) or payload_mass_kg < 0.0:
            raise ValueError("payload_mass_kg must be finite and non-negative")

        # Vehicle.  Frontal area and rolling resistance are declared modelling
        # assumptions; no rotating-mass multiplier or accessory load is added.
        self.curb_mass_kg = 1380.0
        self.payload_mass_kg = float(payload_mass_kg)
        self.mass_kg = self.curb_mass_kg + self.payload_mass_kg
        self.wheel_radius_m = 0.317
        self.drag_coefficient = 0.25
        self.frontal_area_m2 = 2.16
        self.rolling_resistance_coefficient = 0.0080
        self.air_density_kg_m3 = 1.225
        self.gravity_m_s2 = 9.80665
        self.vehicle_max_speed_m_s = 180.0 / 3.6

        # P410: MG1=sun, engine=carrier, output=ring.
        self.sun_teeth = 30.0
        self.ring_teeth = 78.0
        self.psd_ratio = self.ring_teeth / self.sun_teeth
        self.final_drive_ratio = (77.0 / 24.0) * (55.0 / 54.0)
        self.mg2_reduction_ratio = 58.0 / 22.0
        # 2ZR-FXE engine.
        self.engine_power_max_w = 73_000.0
        self.engine_lhv_j_g = 42_600.0
        self.engine_speed_axis_rpm = np.array(
            [1000, 1250, 1500, 1750, 2000, 2250, 2500, 2750,
             3000, 3500, 4000, 4500, 5000, 5200], dtype=float
        )
        # Public data do not provide a separately verifiable stable-combustion
        # threshold.  The engine-on lower bound is therefore exactly the first
        # efficiency-map speed node: no operation below the valid map domain.
        self.engine_speed_min_rpm = float(self.engine_speed_axis_rpm[0])
        self.engine_speed_max_rpm = float(self.engine_speed_axis_rpm[-1])
        self.engine_speed_min_rad_s = self._rpm_to_rad_s(self.engine_speed_min_rpm)
        self.engine_speed_max_rad_s = self._rpm_to_rad_s(self.engine_speed_max_rpm)
        self.engine_max_torque_nm = np.array(
            [105, 115, 125, 132, 136, 138, 140, 141,
             142, 142, 142, 140, 136, 134], dtype=float
        )
        self.engine_torque_axis_nm = np.array(
            [10, 20, 30, 40, 50, 60, 70, 80,
             90, 100, 110, 120, 130, 140], dtype=float
        )
        # Static brake-thermal-efficiency characteristic used only to convert
        # engine shaft power into fuel flow.  It never selects an operating
        # point.  Public calibration is unavailable, so this surface is an
        # explicit model assumption and should be replaced for calibrated work.
        self.engine_efficiency_map = np.array([
            [0.1965, 0.2600, 0.2914, 0.3107, 0.3225, 0.3314, 0.3380, 0.3435, 0.3463, 0.3449, 0.3449, 0.3449, 0.3449, 0.3449],
            [0.1908, 0.2576, 0.2924, 0.3130, 0.3263, 0.3367, 0.3449, 0.3507, 0.3551, 0.3566, 0.3551, 0.3551, 0.3551, 0.3551],
            [0.1853, 0.2553, 0.2924, 0.3153, 0.3301, 0.3421, 0.3507, 0.3566, 0.3627, 0.3658, 0.3674, 0.3658, 0.3658, 0.3658],
            [0.1813, 0.2530, 0.2914, 0.3153, 0.3314, 0.3435, 0.3521, 0.3596, 0.3658, 0.3690, 0.3723, 0.3723, 0.3706, 0.3706],
            [0.1794, 0.2523, 0.2924, 0.3165, 0.3340, 0.3463, 0.3566, 0.3627, 0.3690, 0.3739, 0.3790, 0.3790, 0.3773, 0.3773],
            [0.1787, 0.2523, 0.2924, 0.3177, 0.3353, 0.3478, 0.3581, 0.3658, 0.3723, 0.3773, 0.3807, 0.3824, 0.3807, 0.3807],
            [0.1779, 0.2523, 0.2934, 0.3189, 0.3367, 0.3507, 0.3596, 0.3674, 0.3739, 0.3790, 0.3841, 0.3859, 0.3859, 0.3841],
            [0.1772, 0.2515, 0.2924, 0.3177, 0.3353, 0.3492, 0.3596, 0.3674, 0.3739, 0.3790, 0.3824, 0.3841, 0.3841, 0.3824],
            [0.1761, 0.2500, 0.2914, 0.3165, 0.3353, 0.3478, 0.3581, 0.3658, 0.3723, 0.3773, 0.3824, 0.3841, 0.3841, 0.3824],
            [0.1750, 0.2478, 0.2884, 0.3130, 0.3314, 0.3435, 0.3536, 0.3611, 0.3674, 0.3723, 0.3773, 0.3790, 0.3790, 0.3773],
            [0.1732, 0.2442, 0.2836, 0.3073, 0.3250, 0.3367, 0.3463, 0.3536, 0.3596, 0.3643, 0.3690, 0.3706, 0.3706, 0.3690],
            [0.1718, 0.2401, 0.2771, 0.2997, 0.3153, 0.3275, 0.3353, 0.3421, 0.3478, 0.3521, 0.3566, 0.3581, 0.3581, 0.3566],
            [0.1711, 0.2361, 0.2709, 0.2914, 0.3062, 0.3165, 0.3250, 0.3301, 0.3353, 0.3394, 0.3435, 0.3435, 0.3421, 0.3421],
            [0.1711, 0.2347, 0.2683, 0.2884, 0.3029, 0.3130, 0.3201, 0.3263, 0.3314, 0.3353, 0.3380, 0.3380, 0.3367, 0.3367],
        ], dtype=float)

        # MG2 and combined machine/inverter efficiency map.
        self.mg2_power_max_w = 60_000.0
        self.mg2_torque_max_nm = 207.0
        self.mg2_speed_max_rad_s = self._rpm_to_rad_s(13_500.0)
        self.mg2_speed_axis_rpm = np.array(
            [0, 1000, 2000, 3000, 4500, 6000, 8000, 10000, 12000, 13500],
            dtype=float,
        )
        self.mg2_torque_axis_nm = np.array(
            [0, 25, 50, 75, 100, 125, 150, 175, 207], dtype=float
        )
        self.mg2_efficiency = np.array([
            [0.700, 0.700, 0.700, 0.700, 0.700, 0.700, 0.700, 0.700, 0.700],
            [0.700, 0.864, 0.891, 0.903, 0.908, 0.908, 0.907, 0.905, 0.900],
            [0.700, 0.890, 0.917, 0.929, 0.934, 0.934, 0.933, 0.931, 0.926],
            [0.700, 0.902, 0.930, 0.942, 0.946, 0.947, 0.945, 0.943, 0.939],
            [0.700, 0.909, 0.937, 0.949, 0.953, 0.954, 0.952, 0.950, 0.946],
            [0.700, 0.910, 0.938, 0.950, 0.954, 0.955, 0.954, 0.951, 0.947],
            [0.700, 0.908, 0.936, 0.948, 0.953, 0.953, 0.952, 0.949, 0.945],
            [0.700, 0.905, 0.933, 0.945, 0.949, 0.950, 0.949, 0.946, 0.942],
            [0.700, 0.901, 0.929, 0.941, 0.945, 0.946, 0.944, 0.942, 0.938],
            [0.700, 0.897, 0.925, 0.937, 0.941, 0.942, 0.941, 0.938, 0.934],
        ], dtype=float)

        # MG1: 42 kW is published; torque/speed and efficiency remain declared
        # model assumptions because public numeric calibration is unavailable.
        self.mg1_power_max_w = 42_000.0
        self.mg1_torque_max_nm = 50.0
        self.mg1_speed_max_rad_s = self._rpm_to_rad_s(10_000.0)
        self.mg1_speed_axis_rpm = np.array(
            [0, 1000, 2000, 3000, 4000, 6000, 8000, 10000], dtype=float
        )
        self.mg1_torque_axis_nm = np.array([0, 10, 20, 30, 40, 50], dtype=float)
        self.mg1_efficiency = np.array([
            [0.680, 0.680, 0.680, 0.680, 0.680, 0.680],
            [0.680, 0.853, 0.880, 0.889, 0.890, 0.886],
            [0.680, 0.877, 0.904, 0.913, 0.914, 0.910],
            [0.680, 0.887, 0.914, 0.923, 0.924, 0.920],
            [0.680, 0.891, 0.918, 0.927, 0.928, 0.924],
            [0.680, 0.889, 0.916, 0.926, 0.926, 0.922],
            [0.680, 0.883, 0.910, 0.919, 0.920, 0.916],
            [0.680, 0.874, 0.901, 0.911, 0.911, 0.907],
        ], dtype=float)

        # 168-cell NiMH battery.  The 10 s limits match the quasi-static model
        # scope.  Figure 1 in the INL report is a C/1 loaded-voltage curve, not
        # an OCV curve; OCV is reconstructed with V_oc=V_load+I_C1*R_discharge.
        self.battery_voltage_nominal_v = 201.6
        self.battery_capacity_rated_ah = 6.5
        self.battery_capacity_c = self.battery_capacity_rated_ah * 3600.0
        self.battery_capacity_measured_ah = 6.24
        self.battery_power_discharge_limit_w = 20_200.0
        self.battery_power_charge_limit_w = 16_700.0
        self.battery_voltage_min_v = 168.0
        self.battery_voltage_max_v = 250.32
        self.battery_soc_axis = np.linspace(0.0, 1.0, 11)
        self.battery_c1_loaded_voltage_v = np.array(
            [190.0, 204.0, 209.0, 213.5, 215.0, 216.0,
             217.0, 218.0, 219.0, 222.0, 233.0], dtype=float
        )
        self.battery_r_discharge_ohm = np.array(
            [0.58, 0.50, 0.46, 0.445, 0.435, 0.425,
             0.420, 0.415, 0.410, 0.410, 0.410], dtype=float
        )
        self.battery_r_charge_ohm = np.array(
            [0.59, 0.51, 0.48, 0.455, 0.445, 0.440,
             0.435, 0.430, 0.405, 0.425, 0.430], dtype=float
        )
        self.battery_ocv_v = (
            self.battery_c1_loaded_voltage_v
            + self.battery_capacity_measured_ah * self.battery_r_discharge_ohm
        )

    @staticmethod
    def _rpm_to_rad_s(rpm: float) -> float:
        return float(rpm) * 2.0 * math.pi / 60.0

    @staticmethod
    def _rad_s_to_rpm(rad_s: float) -> float:
        return float(rad_s) * 60.0 / (2.0 * math.pi)

    @staticmethod
    def _validate_finite(**values: float) -> None:
        for name, value in values.items():
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite")

    @staticmethod
    def _interp2(
        x_axis: np.ndarray,
        y_axis: np.ndarray,
        table: np.ndarray,
        x: float,
        y: float,
    ) -> float:
        x = float(np.clip(x, x_axis[0], x_axis[-1]))
        y = float(np.clip(y, y_axis[0], y_axis[-1]))
        ix1 = min(max(int(np.searchsorted(x_axis, x, side="right")), 1), len(x_axis) - 1)
        iy1 = min(max(int(np.searchsorted(y_axis, y, side="right")), 1), len(y_axis) - 1)
        ix0, iy0 = ix1 - 1, iy1 - 1
        x0, x1 = float(x_axis[ix0]), float(x_axis[ix1])
        y0, y1 = float(y_axis[iy0]), float(y_axis[iy1])
        wx = (x - x0) / (x1 - x0) if x1 != x0 else 0.0
        wy = (y - y0) / (y1 - y0) if y1 != y0 else 0.0
        return float(
            (1.0 - wx) * (1.0 - wy) * table[ix0, iy0]
            + (1.0 - wx) * wy * table[ix0, iy1]
            + wx * (1.0 - wy) * table[ix1, iy0]
            + wx * wy * table[ix1, iy1]
        )

    @staticmethod
    def _machine_dc_power(mechanical_power_w: float, efficiency: float) -> float:
        p = float(mechanical_power_w)
        eta = float(np.clip(efficiency, 1e-6, 1.0))
        return float(p / eta if p >= 0.0 else p * eta)

    def road_load_force(self, speed_m_s: float, acceleration_m_s2: float) -> float:
        """Forward road-load force on a level road."""
        v = float(speed_m_s)
        a = float(acceleration_m_s2)
        self._validate_finite(speed_m_s=v, acceleration_m_s2=a)
        if v < 0.0:
            raise ValueError("reverse motion is outside this plant boundary")
        drag = 0.5 * self.air_density_kg_m3 * self.frontal_area_m2 * self.drag_coefficient * v * v
        rolling = (
            self.mass_kg * self.gravity_m_s2 * self.rolling_resistance_coefficient
            if v > 1e-9 or a > 1e-9
            else 0.0
        )
        inertial = self.mass_kg * a
        return float(inertial + rolling + drag)

    def psd_mg1_speed(self, engine_speed_rad_s: float, ring_speed_rad_s: float) -> float:
        return float(
            ((self.sun_teeth + self.ring_teeth) * engine_speed_rad_s
             - self.ring_teeth * ring_speed_rad_s) / self.sun_teeth
        )

    def _engine_max_torque(self, speed_rad_s: float) -> float:
        return float(np.interp(
            self._rad_s_to_rpm(speed_rad_s),
            self.engine_speed_axis_rpm,
            self.engine_max_torque_nm,
        ))

    def _engine_efficiency(self, speed_rad_s: float, torque_nm: float) -> float:
        rpm = self._rad_s_to_rpm(speed_rad_s)
        torque = max(float(torque_nm), 0.0)
        return self._interp2(
            self.engine_speed_axis_rpm,
            self.engine_torque_axis_nm,
            self.engine_efficiency_map,
            rpm,
            max(torque, self.engine_torque_axis_nm[0]),
        )

    def _mg1_torque_limit(self, speed_rad_s: float) -> float:
        speed = abs(float(speed_rad_s))
        if speed > self.mg1_speed_max_rad_s + 1e-9:
            return 0.0
        if speed < 1e-9:
            return self.mg1_torque_max_nm
        return float(min(self.mg1_torque_max_nm, self.mg1_power_max_w / speed))

    def _mg2_torque_limit(self, speed_rad_s: float) -> float:
        speed = abs(float(speed_rad_s))
        if speed > self.mg2_speed_max_rad_s + 1e-9:
            return 0.0
        if speed < 1e-9:
            return self.mg2_torque_max_nm
        return float(min(self.mg2_torque_max_nm, self.mg2_power_max_w / speed))

    def _mg1_efficiency(self, speed_rad_s: float, torque_nm: float) -> float:
        return self._interp2(
            self.mg1_speed_axis_rpm,
            self.mg1_torque_axis_nm,
            self.mg1_efficiency,
            abs(self._rad_s_to_rpm(speed_rad_s)),
            abs(torque_nm),
        )

    def _mg2_efficiency(self, speed_rad_s: float, torque_nm: float) -> float:
        return self._interp2(
            self.mg2_speed_axis_rpm,
            self.mg2_torque_axis_nm,
            self.mg2_efficiency,
            abs(self._rad_s_to_rpm(speed_rad_s)),
            abs(torque_nm),
        )

    def _engine_speed_interval(self, ring_speed_rad_s: float) -> tuple[float, float]:
        low = (
            self.ring_teeth * ring_speed_rad_s
            - self.sun_teeth * self.mg1_speed_max_rad_s
        ) / (self.sun_teeth + self.ring_teeth)
        high = (
            self.ring_teeth * ring_speed_rad_s
            + self.sun_teeth * self.mg1_speed_max_rad_s
        ) / (self.sun_teeth + self.ring_teeth)
        return (
            max(low, self.engine_speed_min_rad_s),
            min(high, self.engine_speed_max_rad_s),
        )

    def _engine_off_state(self, ring_speed_rad_s: float) -> _EngineState:
        required_spin = max(
            (
                self.ring_teeth * ring_speed_rad_s
                - self.sun_teeth * self.mg1_speed_max_rad_s
            ) / (self.sun_teeth + self.ring_teeth),
            0.0,
        )
        engine_speed = min(required_spin, self.engine_speed_max_rad_s)
        mg1_speed = self.psd_mg1_speed(engine_speed, ring_speed_rad_s)
        infeasible = abs(mg1_speed) > self.mg1_speed_max_rad_s + 1e-7
        return _EngineState(
            on=False,
            speed_rad_s=float(engine_speed),
            torque_nm=0.0,
            power_w=0.0,
            fuel_g_s=0.0,
            efficiency=0.0,
            mg1_speed_rad_s=float(mg1_speed),
            mg1_torque_nm=0.0,
            mg1_mechanical_power_w=0.0,
            ring_torque_nm=0.0,
            ring_mechanical_power_w=0.0,
            speed_command_limited=False,
            torque_command_limited=False,
            protection_spin=required_spin > 1e-9,
            kinematic_infeasible=infeasible,
        )

    def _engine_from_command(
        self,
        speed_command_rpm: float,
        torque_command_nm: float,
        ring_speed_rad_s: float,
    ) -> _EngineState:
        speed_command_rpm = float(speed_command_rpm)
        torque_command_nm = float(torque_command_nm)
        self._validate_finite(
            engine_speed_command_rpm=speed_command_rpm,
            engine_torque_command_nm=torque_command_nm,
        )
        if speed_command_rpm < 0.0 or torque_command_nm < 0.0:
            raise ValueError("engine speed and torque commands must be non-negative")
        if torque_command_nm <= 1e-12:
            return self._engine_off_state(ring_speed_rad_s)
        if speed_command_rpm <= 0.0:
            raise ValueError("positive engine torque requires a positive speed command")

        low, high = self._engine_speed_interval(ring_speed_rad_s)
        if high < low:
            off = self._engine_off_state(ring_speed_rad_s)
            return _EngineState(
                **{**off.__dict__, "torque_command_limited": True, "kinematic_infeasible": True}
            )

        requested_speed = self._rpm_to_rad_s(speed_command_rpm)
        engine_speed = float(np.clip(requested_speed, low, high))
        mg1_speed = self.psd_mg1_speed(engine_speed, ring_speed_rad_s)
        torque_cap = min(
            self._engine_max_torque(engine_speed),
            self.engine_power_max_w / engine_speed,
            self._mg1_torque_limit(mg1_speed) * (1.0 + self.psd_ratio),
        )
        engine_torque = float(np.clip(torque_command_nm, 0.0, max(torque_cap, 0.0)))
        engine_power = engine_speed * engine_torque
        mg1_torque = -engine_torque / (1.0 + self.psd_ratio)
        ring_torque = engine_torque * self.psd_ratio / (1.0 + self.psd_ratio)
        mg1_power = mg1_torque * mg1_speed
        ring_power = ring_torque * ring_speed_rad_s

        if engine_power > 1e-9:
            efficiency = self._engine_efficiency(engine_speed, engine_torque)
            fuel_g_s = engine_power / (efficiency * self.engine_lhv_j_g)
        else:
            fuel_g_s = efficiency = 0.0

        return _EngineState(
            on=engine_power > 1e-9,
            speed_rad_s=float(engine_speed),
            torque_nm=float(engine_torque),
            power_w=float(engine_power),
            fuel_g_s=float(fuel_g_s),
            efficiency=float(efficiency),
            mg1_speed_rad_s=float(mg1_speed),
            mg1_torque_nm=float(mg1_torque),
            mg1_mechanical_power_w=float(mg1_power),
            ring_torque_nm=float(ring_torque),
            ring_mechanical_power_w=float(ring_power),
            speed_command_limited=abs(engine_speed - requested_speed) > 1e-8,
            torque_command_limited=engine_torque < torque_command_nm - 1e-8,
            protection_spin=False,
            kinematic_infeasible=False,
        )

    def _battery_parameters(self, soc: float, charging: bool) -> tuple[float, float]:
        soc = float(np.clip(soc, 0.0, 1.0))
        ocv = float(np.interp(soc, self.battery_soc_axis, self.battery_ocv_v))
        resistance_axis = (
            self.battery_r_charge_ohm if charging else self.battery_r_discharge_ohm
        )
        resistance = float(np.interp(soc, self.battery_soc_axis, resistance_axis))
        return ocv, resistance

    @staticmethod
    def _current_for_power(power_w: float, ocv_v: float, resistance_ohm: float) -> float:
        discriminant = ocv_v * ocv_v - 4.0 * resistance_ohm * float(power_w)
        if discriminant < -1e-8:
            raise ValueError("battery power exceeds the real-current region")
        discriminant = max(discriminant, 0.0)
        denominator = ocv_v + math.sqrt(discriminant)
        return float(2.0 * power_w / denominator) if denominator > 1e-12 else 0.0

    def _battery_power_bounds(self, soc: float, dt: float) -> tuple[float, float]:
        ocv_d, r_d = self._battery_parameters(soc, charging=False)
        discharge_current = min(
            soc * self.battery_capacity_c / dt,
            max((ocv_d - self.battery_voltage_min_v) / r_d, 0.0),
            ocv_d / (2.0 * r_d),
        )
        discharge_power = min(
            max((ocv_d - discharge_current * r_d) * discharge_current, 0.0),
            self.battery_power_discharge_limit_w,
        )

        ocv_c, r_c = self._battery_parameters(soc, charging=True)
        charge_current = min(
            (1.0 - soc) * self.battery_capacity_c / dt,
            max((self.battery_voltage_max_v - ocv_c) / r_c, 0.0),
        )
        charge_power = min(
            (ocv_c + charge_current * r_c) * charge_current,
            self.battery_power_charge_limit_w,
        )
        return -float(charge_power), float(discharge_power)

    def _battery_from_power(
        self,
        power_w: float,
        soc: float,
    ) -> tuple[float, float, float, float]:
        ocv, resistance = self._battery_parameters(soc, charging=power_w < 0.0)
        current = self._current_for_power(power_w, ocv, resistance)
        terminal_voltage = ocv - current * resistance
        return float(current), float(terminal_voltage), ocv, resistance

    def _mg2_state(self, speed_rad_s: float, torque_nm: float) -> Dict[str, float]:
        torque_cap = self._mg2_torque_limit(speed_rad_s)
        torque = float(np.clip(torque_nm, -torque_cap, torque_cap))
        mechanical_power = torque * speed_rad_s
        efficiency = self._mg2_efficiency(speed_rad_s, torque)
        return {
            "speed_rad_s": float(speed_rad_s),
            "torque_nm": torque,
            "mechanical_power_w": float(mechanical_power),
            "dc_power_w": self._machine_dc_power(mechanical_power, efficiency),
            "efficiency": efficiency,
            "torque_cap_nm": torque_cap,
        }

    def _wheel_torque_from_mg2(self, mg2_torque_nm: float) -> float:
        ratio = self.final_drive_ratio * self.mg2_reduction_ratio
        return float(mg2_torque_nm * ratio)

    def _mg2_torque_for_wheel(self, wheel_torque_nm: float) -> float:
        ratio = self.final_drive_ratio * self.mg2_reduction_ratio
        return float(wheel_torque_nm / ratio)

    def _choose_mg2_with_battery_limit(
        self,
        speed_rad_s: float,
        requested_torque_nm: float,
        fixed_dc_power_w: float,
        battery_charge_min_w: float,
        battery_discharge_max_w: float,
    ) -> tuple[Dict[str, float], float, bool, bool]:
        torque_cap = self._mg2_torque_limit(speed_rad_s)
        machine_torque = float(np.clip(requested_torque_nm, -torque_cap, torque_cap))

        def battery_power(torque_nm: float) -> float:
            return fixed_dc_power_w + self._mg2_state(speed_rad_s, torque_nm)["dc_power_w"]

        low_torque, high_torque = -torque_cap, torque_cap
        low_power = battery_power(low_torque)
        high_power = battery_power(high_torque)

        feasible_low = low_torque
        if low_power < battery_charge_min_w:
            left, right = low_torque, high_torque
            for _ in range(28):
                middle = 0.5 * (left + right)
                if battery_power(middle) < battery_charge_min_w:
                    left = middle
                else:
                    right = middle
            feasible_low = right

        feasible_high = high_torque
        if high_power > battery_discharge_max_w:
            left, right = low_torque, high_torque
            for _ in range(28):
                middle = 0.5 * (left + right)
                if battery_power(middle) > battery_discharge_max_w:
                    right = middle
                else:
                    left = middle
            feasible_high = left

        electrically_feasible_range = feasible_low <= feasible_high
        if abs(high_power - low_power) <= 1e-12:
            actual_torque = machine_torque
        elif electrically_feasible_range:
            actual_torque = float(np.clip(machine_torque, feasible_low, feasible_high))
        elif low_power > battery_discharge_max_w:
            actual_torque = low_torque
        else:
            actual_torque = high_torque

        state = self._mg2_state(speed_rad_s, actual_torque)
        net_battery_power = fixed_dc_power_w + state["dc_power_w"]
        battery_limited = abs(actual_torque - machine_torque) > 1e-7
        machine_limited = abs(machine_torque - requested_torque_nm) > 1e-7
        return state, float(net_battery_power), battery_limited, machine_limited

    def step(
        self,
        car_speed_m_s: float,
        acceleration_m_s2: float,
        engine_speed_command_rpm: float,
        engine_torque_command_nm: float,
        soc: float,
        dt: float,
    ) -> Dict[str, object]:
        """Execute one plant step and return physical flows and consumptions.

        Speed is the value at the beginning of the interval and acceleration is
        assumed constant.  Power is evaluated at the interval midpoint, which
        prevents a launch interval from incorrectly producing finite torque at
        zero traction energy.  A zero engine-torque command requests engine-off
        operation; the accompanying engine-speed command is then ignored.
        """
        self._validate_finite(
            car_speed_m_s=car_speed_m_s,
            acceleration_m_s2=acceleration_m_s2,
            engine_speed_command_rpm=engine_speed_command_rpm,
            engine_torque_command_nm=engine_torque_command_nm,
            soc=soc,
            dt=dt,
        )
        v0 = float(car_speed_m_s)
        a = float(acceleration_m_s2)
        dt = float(dt)
        soc = float(soc)
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        if dt > 10.0:
            raise ValueError("dt must not exceed the battery limit duration of 10 s")
        if not 0.0 <= soc <= 1.0:
            raise ValueError("soc must be in [0, 1]")
        if v0 < 0.0:
            raise ValueError("reverse motion is outside this plant boundary")
        v1 = v0 + a * dt
        if v1 < -1e-9:
            raise ValueError("the step would cross below zero vehicle speed")
        v1 = max(v1, 0.0)
        if max(v0, v1) > self.vehicle_max_speed_m_s + 1e-9:
            raise ValueError("vehicle speed exceeds the published maximum")
        v_eval = 0.5 * (v0 + v1)

        wheel_speed = v_eval / self.wheel_radius_m
        wheel_torque_request = (
            self.road_load_force(v_eval, a) * self.wheel_radius_m
        )
        wheel_power_request = wheel_torque_request * wheel_speed
        ring_speed = wheel_speed * self.final_drive_ratio
        mg2_speed = wheel_speed * self.final_drive_ratio * self.mg2_reduction_ratio
        charge_min, discharge_max = self._battery_power_bounds(soc, dt)

        def assemble(engine: _EngineState) -> Dict[str, object]:
            mg1_eta = (
                self._mg1_efficiency(engine.mg1_speed_rad_s, engine.mg1_torque_nm)
                if engine.on else 0.0
            )
            mg1_dc = (
                self._machine_dc_power(engine.mg1_mechanical_power_w, mg1_eta)
                if engine.on else 0.0
            )
            engine_wheel_torque = engine.ring_torque_nm * self.final_drive_ratio
            residual_wheel_torque = wheel_torque_request - engine_wheel_torque
            mg2_torque_request = self._mg2_torque_for_wheel(residual_wheel_torque)
            fixed_dc = mg1_dc
            mg2, battery_request, battery_limited, mg2_limited = (
                self._choose_mg2_with_battery_limit(
                    mg2_speed,
                    mg2_torque_request,
                    fixed_dc,
                    charge_min,
                    discharge_max,
                )
            )
            return {
                "engine": engine,
                "mg1_efficiency": mg1_eta,
                "mg1_dc_power_w": mg1_dc,
                "engine_wheel_torque_nm": engine_wheel_torque,
                "mg2_torque_request_nm": mg2_torque_request,
                "mg2": mg2,
                "battery_power_request_w": battery_request,
                "battery_limited": battery_limited,
                "mg2_machine_limited": mg2_limited,
            }

        initial_engine = self._engine_from_command(
            engine_speed_command_rpm,
            engine_torque_command_nm,
            ring_speed,
        )
        # Preserve flags from the original command; subsequent torque trials
        # use the clipped speed and must not erase the initial limit flags.
        engine = initial_engine
        flow = assemble(engine)

        # If no MG2 torque can make a positive engine command electrically
        # feasible, reduce only engine torque at the commanded/clipped speed.
        # This is actuator saturation, not operating-point selection.
        battery_request = float(flow["battery_power_request_w"])
        if (
            engine.on
            and (battery_request < charge_min - 1e-7
                 or battery_request > discharge_max + 1e-7)
        ):
            off_engine = self._engine_off_state(ring_speed)
            feasible_flow = assemble(off_engine)
            feasible_exists = (
                charge_min - 1e-7
                <= float(feasible_flow["battery_power_request_w"])
                <= discharge_max + 1e-7
            )
            low, high = 0.0, engine.torque_nm
            for _ in range(28):
                middle = 0.5 * (low + high)
                candidate_engine = self._engine_from_command(
                    self._rad_s_to_rpm(engine.speed_rad_s),
                    middle,
                    ring_speed,
                )
                candidate_flow = assemble(candidate_engine)
                candidate_power = float(candidate_flow["battery_power_request_w"])
                if charge_min - 1e-7 <= candidate_power <= discharge_max + 1e-7:
                    low = middle
                    feasible_flow = candidate_flow
                    feasible_exists = True
                else:
                    high = middle
            if feasible_exists:
                flow = feasible_flow

        engine = flow["engine"]
        mg2 = flow["mg2"]
        assert isinstance(engine, _EngineState)
        assert isinstance(mg2, dict)

        battery_request = float(flow["battery_power_request_w"])
        battery_power = float(np.clip(battery_request, charge_min, discharge_max))
        battery_current, battery_voltage, battery_ocv, battery_resistance = (
            self._battery_from_power(battery_power, soc)
        )
        soc_new = float(np.clip(
            soc - battery_current * dt / self.battery_capacity_c,
            0.0,
            1.0,
        ))

        engine_wheel_torque = float(flow["engine_wheel_torque_nm"])
        mg2_wheel_torque = self._wheel_torque_from_mg2(float(mg2["torque_nm"]))
        supplied_wheel_torque = engine_wheel_torque + mg2_wheel_torque
        friction_brake_torque = min(wheel_torque_request - supplied_wheel_torque, 0.0)
        actual_wheel_torque = supplied_wheel_torque + friction_brake_torque
        traction_shortfall_torque = max(wheel_torque_request - actual_wheel_torque, 0.0)

        engine_wheel_power = engine_wheel_torque * wheel_speed
        mg2_wheel_power = mg2_wheel_torque * wheel_speed
        friction_brake_power = friction_brake_torque * wheel_speed
        actual_wheel_power = engine_wheel_power + mg2_wheel_power + friction_brake_power
        wheel_power_error = wheel_power_request - actual_wheel_power
        traction_shortfall_power = max(wheel_power_error, 0.0)

        electrical_balance_error = battery_power - battery_request
        electrical_shortfall = max(battery_request - battery_power, 0.0)
        electrical_surplus = max(battery_power - battery_request, 0.0)
        tolerance = 1e-6 * max(abs(wheel_power_request), 1.0)
        traction_demand_met = bool(
            abs(wheel_power_error) <= tolerance
            and traction_shortfall_torque <= 1e-5
        )
        electrical_demand_met = bool(abs(electrical_balance_error) <= 1e-5)

        psd_identity_error = (
            engine.power_w
            + engine.mg1_mechanical_power_w
            - engine.ring_mechanical_power_w
        )

        return {
            "model_version": MODEL_VERSION,
            "dt_s": dt,
            "car_speed_start_m_s": v0,
            "car_speed_end_m_s": v1,
            "car_speed_eval_m_s": v_eval,
            "acceleration_m_s2": a,
            "wheel_power_request_w": float(wheel_power_request),
            "wheel_torque_request_nm": float(wheel_torque_request),
            "wheel_power_actual_w": float(actual_wheel_power),
            "wheel_power_error_w": float(wheel_power_error),
            "traction_shortfall_power_w": float(traction_shortfall_power),
            "friction_brake_power_w": float(friction_brake_power),
            "engine_on": engine.on,
            "engine_speed_command_rpm": float(engine_speed_command_rpm),
            "engine_torque_command_nm": float(engine_torque_command_nm),
            "engine_speed_rpm": self._rad_s_to_rpm(engine.speed_rad_s),
            "engine_torque_nm": engine.torque_nm,
            "engine_power_w": engine.power_w,
            "engine_wheel_power_w": float(engine_wheel_power),
            "engine_efficiency": engine.efficiency,
            "fuel_rate_g_s": engine.fuel_g_s,
            "fuel_g_step": engine.fuel_g_s * dt,
            "mg1_speed_rpm": self._rad_s_to_rpm(engine.mg1_speed_rad_s),
            "mg1_torque_nm": engine.mg1_torque_nm,
            "mg1_mechanical_power_w": engine.mg1_mechanical_power_w,
            "mg1_dc_power_w": float(flow["mg1_dc_power_w"]),
            "mg2_speed_rpm": self._rad_s_to_rpm(float(mg2["speed_rad_s"])),
            "mg2_torque_request_nm": float(flow["mg2_torque_request_nm"]),
            "mg2_torque_nm": float(mg2["torque_nm"]),
            "mg2_mechanical_power_w": float(mg2["mechanical_power_w"]),
            "mg2_dc_power_w": float(mg2["dc_power_w"]),
            "mg2_wheel_power_w": float(mg2_wheel_power),
            "battery_power_request_w": battery_request,
            "battery_power_w": battery_power,
            "battery_energy_wh_step": battery_power * dt / 3600.0,
            "electric_energy_consumed_wh_step": max(battery_power, 0.0) * dt / 3600.0,
            "electric_energy_recovered_wh_step": max(-battery_power, 0.0) * dt / 3600.0,
            "battery_current_a": battery_current,
            "battery_voltage_v": battery_voltage,
            "battery_ocv_v": battery_ocv,
            "battery_resistance_ohm": battery_resistance,
            "battery_loss_w": battery_current * battery_current * battery_resistance,
            "soc_prev": soc,
            "soc": soc_new,
            "soc_delta": soc_new - soc,
            "traction_demand_met": traction_demand_met,
            "electrical_demand_met": electrical_demand_met,
            "demand_met": bool(traction_demand_met and electrical_demand_met),
            "engine_speed_command_limited": bool(
                initial_engine.speed_command_limited or engine.speed_command_limited
            ),
            "engine_torque_command_limited": bool(
                initial_engine.torque_command_limited
                or engine.torque_command_limited
                or engine.torque_nm < float(engine_torque_command_nm) - 1e-7
            ),
            "mg2_machine_limited": bool(flow["mg2_machine_limited"]),
            "battery_limited": bool(
                flow["battery_limited"] or not electrical_demand_met
            ),
            "engine_protection_spin": engine.protection_spin,
            "kinematic_infeasible": bool(
                initial_engine.kinematic_infeasible or engine.kinematic_infeasible
            ),
            "electrical_power_unserved_w": float(electrical_shortfall),
            "electrical_surplus_unabsorbed_w": float(electrical_surplus),
            "psd_identity_error_w": float(psd_identity_error),
            "electrical_balance_error_w": float(electrical_balance_error),
        }


__all__ = ["MODEL_VERSION", "MODEL_ARCHITECTURE", "PriusGen3Plant"]
