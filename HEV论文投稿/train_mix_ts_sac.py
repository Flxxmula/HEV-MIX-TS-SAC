r"""Mix-TS-SAC 恢复版，依据 2026-11-30 英文修订稿第 4.4、5.1、5.2 节重建。

阶段 A：WLTC 可行性学习；阶段 B：先校准两圈 WLTC，再整圈混合四工况。
WLTC/CITY/MOUNTAIN/HIGHWAY 的目标交互步数份额为 40/40/10/10；
整圈概率正比于份额除以控制步数。NEDC/UDDS/HWFET/US06 仅测试。
总预算 540000 步，含 A 和校准；预算截断保留自举。五种子 0--4。
四训练工况联合选模，先可行性再 SOC 修正油耗；四工况采用用户确认的等权 0.25；
可通过 --selection-weights 明确设置，随运行配置保存。
标准 SAC，两个阶段均使用容量100000的均匀经验回放。
这是按论文重建的实现，不是找回的原文件，也不保证复现原论文数值。

python train_mix_ts_sac.py --check-data
python train_mix_ts_sac.py
python train_mix_ts_sac.py --resume --run-dir "本恢复版的实验目录"
Data defaults to the data directory beside this script; outputs default to results.
"""
from __future__ import annotations
import argparse
import hashlib
import copy
import csv
import importlib.util
import json
import math
import os
import platform
import random
import shutil
import sys
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
try:
    import torch
    from torch import nn
    from torch.distributions import Normal
except ImportError as exc:
    raise SystemExit("请安装与本机环境匹配的PyTorch，以及numpy、pandas、openpyxl。") from exc


@dataclass(frozen=True)
class CycleSpec:
    name: str
    path: Path
    header_row: int = 0        # 表头行号从0开始；无表头填-1，EPA官方TXT通常填1
    time_column: int = 0       # 列号从0开始
    speed_column: int = 1
    speed_unit: str = "km/h"  # km/h、mph、m/s；EPA原始文件通常为mph
    delimiter: str = "auto"   # 文本分隔符：auto、逗号、制表符或分号
    encoding: str = "auto"
    source: str = "public"    # 自采数据填self_collected
    prevalidated_1s: bool = False  # 本次已离线验收的自采1s文件直接读取
    sheet_name: Any = 0
    expected_duration_s: Optional[int] = None
    expected_distance_km: Optional[float] = None



@dataclass(frozen=True)
class SOCRewardCase:
    name: str
    label: str
    mode: str
    low: Optional[float] = None
    high: Optional[float] = None


# Paths are anchored to the repository, independently of the current working directory.
PROJECT_DIRECTORY = Path(__file__).resolve().parent
MODEL_DIRECTORY = PROJECT_DIRECTORY
OUTPUT_ROOT = PROJECT_DIRECTORY / "results"
DATA_DIRECTORY = PROJECT_DIRECTORY / "data"
SUITE_NAME = "Mix_TS_SAC_4Cycle_40_40_10_10_Recovered"
REPLAY_MODE = "uniform"
SELECTION_WEIGHT_PROVENANCE = "user_confirmed_equal_selection_weights_0.25_each"
SOC_REWARD_CASES = [
    SOCRewardCase("Mix_TS_SAC_4Cycle_40_40_10_10", "WLTC+CITY+MOUNTAIN+HIGHWAY混合40/40/10/10+四训练工况联合best+100K", "band", .58, .62),
]
CURRENT_CASE = SOC_REWARD_CASES[0]
EXPERIMENT = CURRENT_CASE.name
SOC_LOW, SOC_HIGH = CURRENT_CASE.low, CURRENT_CASE.high
IMPLEMENTATION_VERSION = "reconstructed_from_manuscript_20261130_four_cycle_v1"
SELECTION_RULE = "all_four_training_cycles_zero_irr_zero_unmet_full_trace_soc_band_then_min_weighted_corrected_fuel"
SELECTION_SOC_LOW, SELECTION_SOC_HIGH = .50, .70
SEEDS = [0, 1, 2, 3, 4]
TOP_K = 1  # 每种子仅导出一个联合综合油耗best。
TOTAL_EPISODES = 300  # WLTC等效圈数，实际按交互步数计预算
TRAIN_STEP_FRACTIONS = {"WLTC": .40, "CITY": .40, "MOUNTAIN": .10, "HIGHWAY": .10}
SELECTION_CYCLE_WEIGHTS = {name: .25 for name in TRAIN_STEP_FRACTIONS}
SOC_WEIGHT, IRR_WEIGHT = 128.0, 40.0
INITIAL_SOC = SOC_REFERENCE = .60
ACTOR_UPDATE_INTERVAL = 1  # 保持本项实验参考配置。
ALPHA_UPDATE_INTERVAL = 1  # 与Actor独立判定；B前2回合Critic校准期间仍冻结。
# 五个种子均从头训练A+B，不配置旧模型来源。
DEVICE = "auto"
SAVE_PLOTS = True
CPU_THREADS = 1
PAYLOAD_MASS_KG = 0.0
CONTROL_DT_S = 1.0
FUEL_DENSITY_KG_PER_L = .745
ENGINE_HIGH_EFFICIENCY_THRESHOLD = .35
COMBINED_FUEL_K_L_PER_KWH = .40
CONTINUOUS_WLTC_CYCLES = 3
HIDDEN_DIM = 256
GAMMA, TAU, LEARNING_RATE = .99, .005, 3e-4
INITIAL_ALPHA, TARGET_ENTROPY = .20, -2.0
BATCH_SIZE, REPLAY_CAPACITY = 256, 100_000  # 两阶段均100K；回放方式由REPLAY_MODE决定。
STAGE_B_REPLAY_CAPACITY = 100_000  # 四训练工况共享，A→B时清空。
RANDOM_EXPLORATION_STEPS = LEARNING_STARTS = 5_000
EVAL_INTERVAL = 5
DEADZONE = .10  # 后续固定阈值，训练/选模/测试统一。
def make_cycle_specs(data_directory: Path):
    # Published duration and distance (Table 3), not guessed from filenames.
    return (
        CycleSpec("WLTC", data_directory / "WLTC.xlsx", expected_duration_s=1800, expected_distance_km=23.262),
        [CycleSpec("CITY", data_directory / "city_1s.xlsx", source="self_collected", prevalidated_1s=True,
                   expected_duration_s=750, expected_distance_km=8.437),
         CycleSpec("MOUNTAIN", data_directory / "mountain_1s.xlsx", source="self_collected", prevalidated_1s=True,
                   expected_duration_s=1043, expected_distance_km=13.336),
         CycleSpec("HIGHWAY", data_directory / "HIGHWAY_372_1407_1s.csv", source="self_collected", prevalidated_1s=True,
                   expected_duration_s=1035, expected_distance_km=34.763),
         CycleSpec("NEDC", data_directory / "NEDC.xlsx", expected_duration_s=1180, expected_distance_km=11.028),
         CycleSpec("UDDS", data_directory / "udds.txt", header_row=1, speed_unit="mph",
                   expected_duration_s=1369, expected_distance_km=11.990),
         CycleSpec("HWFET", data_directory / "hwfet.txt", header_row=1, speed_unit="mph",
                   expected_duration_s=765, expected_distance_km=16.507),
         CycleSpec("US06", data_directory / "us06.txt", header_row=1, speed_unit="mph",
                   expected_duration_s=600, expected_distance_km=12.888)],
    )


TRAIN_CYCLE, OTHER_CYCLE_SPECS = make_cycle_specs(DATA_DIRECTORY)


@dataclass(frozen=True)
class CyclePoint:
    time_s: float
    speed_m_s: float


@dataclass
class CycleData:
    spec: CycleSpec
    points: List[CyclePoint]
    metadata: Dict[str, Any]


def json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(json_ready(value), ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def load_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


class StreamCSV:
    """梯度日志流式写入，避免把全部训练步骤常驻内存。"""
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = path.exists() and path.stat().st_size > 0
        self.handle = path.open("a", encoding="utf-8-sig", newline="")
        self.writer = None
        self.existing = existing

    def add(self, row: Dict[str, Any]) -> None:
        if self.writer is None:
            self.writer = csv.DictWriter(self.handle, fieldnames=list(row))
            if not self.existing:
                self.writer.writeheader()
        self.writer.writerow(row)

    def flush(self) -> None:
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()


def load_cycle(spec: CycleSpec) -> CycleData:
    """与R0相同的时间平移、1s线性插值、插值后负值置零；不平滑。"""
    path = spec.path
    if not path.is_absolute():
        raise ValueError(f"工况必须使用绝对路径：{path}")
    if not path.is_file():
        raise FileNotFoundError(f"未找到工况文件：{path}；请修改用户配置区的具体文件名。")
    if spec.header_row < -1 or min(spec.time_column, spec.speed_column) < 0:
        raise ValueError("表头行号最小为-1，数据列号必须非负。")
    if spec.time_column == spec.speed_column:
        raise ValueError("时间列与速度列不能相同。")
    unit = spec.speed_unit.lower().replace(" ", "")
    factors = {"km/h": 1/3.6, "kmh": 1/3.6, "kph": 1/3.6,
               "mph": 0.44704, "mi/h": 0.44704, "m/s": 1.0, "mps": 1.0}
    if unit not in factors:
        raise ValueError("速度单位仅支持km/h、mph、m/s。")
    required = max(spec.time_column, spec.speed_column) + 1
    encoding, delimiter = "Excel", "Excel"
    if path.suffix.lower() in {".xlsx", ".xls"}:
        import pandas as pd
        frame = pd.read_excel(path, sheet_name=spec.sheet_name,
                              header=None if spec.header_row < 0 else spec.header_row)
        records = [(i + spec.header_row + 2, row.tolist())
                   for i, (_, row) in enumerate(frame.iterrows()) if not row.isna().all()]
    else:
        for encoding in ([spec.encoding] if spec.encoding != "auto" else
                         ["utf-8-sig", "utf-8", "gb18030"]):
            try:
                content = path.read_text(encoding=encoding)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError(f"无法识别文件编码：{path}")
        lines = [line for line in content.splitlines() if line.strip()]
        start = 0 if spec.header_row < 0 else spec.header_row + 1
        data_lines = lines[start:]
        delimiter = spec.delimiter
        if delimiter == "auto":
            def score(separator: str) -> int:
                count = 0
                for line in data_lines[:30]:
                    try:
                        row = next(csv.reader([line], delimiter=separator))
                        if len(row) >= required:
                            float(row[spec.time_column]); float(row[spec.speed_column])
                            count += 1
                    except (ValueError, csv.Error):
                        pass
                return count
            delimiter = max(["\t", ",", ";"], key=score)
            if score(delimiter) == 0:
                raise ValueError("无法识别文本分隔符，请修改delimiter及表头配置。")
        records = [(i + start + 1, row) for i, row in enumerate(
            csv.reader(data_lines, delimiter=delimiter)) if row and any(c.strip() for c in row)]
    points = []
    for number, row in records:
        if len(row) < required:
            raise ValueError(f"{path.name}第{number}行列数不足。")
        try:
            t, raw_speed = float(row[spec.time_column]), float(row[spec.speed_column])
            # 与R0保持相同浮点运算顺序，1s原始数据逐点保持一致。
            v = raw_speed/3.6 if unit in {"km/h", "kmh", "kph"} else raw_speed*factors[unit]
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{path.name}第{number}行时间/车速无法转换为数值。") from exc
        if not math.isfinite(t) or not math.isfinite(v):
            raise ValueError(f"{path.name}第{number}行含NaN或无穷值。")
        points.append(CyclePoint(t, v))
    if len(points) < 2:
        raise ValueError("工况至少需要两个时间—车速采样点。")
    if any(right.time_s <= left.time_s for left, right in zip(points, points[1:])):
        raise ValueError("工况时间戳必须严格递增。")
    shifted = [CyclePoint(p.time_s - points[0].time_s, p.speed_m_s) for p in points]
    duration = shifted[-1].time_s
    intervals = int(round(duration))
    if intervals < 1 or not math.isclose(duration, intervals, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError("工况时长必须是完整的1s区间；不自动截断尾段或外推。")
    if spec.prevalidated_1s and any(
            not math.isclose(b.time_s-a.time_s, CONTROL_DT_S, rel_tol=0.0, abs_tol=1e-6)
            for a, b in zip(shifted, shifted[1:])):
        raise ValueError(f"{path.name} 声明为已处理1s数据，但时间间隔不是1s；请先核对源文件。")
    processed, left_index = [], 0
    for i in range(intervals + 1):
        t = float(i)
        while left_index < len(shifted) - 2 and shifted[left_index + 1].time_s < t:
            left_index += 1
        left, right = shifted[left_index:left_index + 2]
        if math.isclose(t, left.time_s, rel_tol=0.0, abs_tol=1e-9):
            v = left.speed_m_s
        elif math.isclose(t, right.time_s, rel_tol=0.0, abs_tol=1e-6):
            v = right.speed_m_s
        else:
            v = left.speed_m_s + (t - left.time_s)/(right.time_s - left.time_s) * (
                right.speed_m_s - left.speed_m_s)
        processed.append(CyclePoint(t, max(v, 0.0)))
    metadata = {**asdict(spec), "path": str(path.resolve()),
                "original_point_count": len(points), "original_start_time_s": points[0].time_s,
                "duration_s": duration, "processed_point_count": len(processed),
                "original_negative_speed_points": sum(p.speed_m_s < 0 for p in points),
                "control_dt_s": 1.0, "interpolation": "linear", "speed_smoothing": False,
                "negative_speed_handling": "clip_to_zero_after_interpolation",
                "detected_encoding": encoding, "detected_delimiter": delimiter}
    metadata["interpolation"] = "none_already_1s" if spec.prevalidated_1s else "linear"
    metadata["content_validation"] = "finite_strict_time_unit_duration_and_distance_checked"
    metadata["distance_km"] = sum(.5*(a.speed_m_s+b.speed_m_s)*CONTROL_DT_S
                                  for a, b in zip(processed, processed[1:])) / 1000.0
    metadata["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata["processed_sha256"] = hashlib.sha256(
        np.asarray([(p.time_s,p.speed_m_s) for p in processed], dtype="<f8").tobytes()).hexdigest()
    if spec.expected_duration_s is not None and not math.isclose(duration, spec.expected_duration_s, abs_tol=1e-6):
        raise ValueError(f"{path.name}: 时长{duration:g}s与论文{spec.expected_duration_s}s不符。")
    if spec.expected_distance_km is not None and abs(metadata["distance_km"]-spec.expected_distance_km) > .00051:
        raise ValueError(f"{path.name}: 里程{metadata['distance_km']:.6f}km与论文{spec.expected_distance_km:.3f}km不符。")
    return CycleData(spec, processed, metadata)


def normalize_state(raw: Sequence[float]) -> np.ndarray:
    v, power, soc = raw
    return np.array([2*np.clip(v/50.0, 0.0, 1.0)-1.0,
                     np.clip(power/100_000.0, -1.0, 1.0), 2*soc-1.0], dtype=np.float32)


def map_action(raw: Sequence[float]) -> Tuple[float, float]:
    u_n, u_t = (float(x) for x in raw)
    if not all(math.isfinite(x) and -1.000001 <= x <= 1.000001 for x in (u_n, u_t)):
        raise ValueError("Actor原始动作须为[-1,1]中的有限值。")
    if u_t <= DEADZONE:
        return 0.0, 0.0
    return 1000.0 + (u_n + 1.0)/2.0 * 4200.0, 10.0 + (u_t-0.10)/0.90 * 132.0


def reward_components(fuel_g: float, next_soc: float, done: bool, irr: bool) -> Dict[str, float]:
    del done  # 末步与普通时间步相同，不设置终端SOC惩罚。
    if not (math.isfinite(fuel_g) and fuel_g >= 0.0 and math.isfinite(next_soc)):
        raise ValueError("奖励输入必须为有限值，且单步燃油质量不得为负。")
    soc_penalty_value = soc_penalty_raw(next_soc)
    fuel_cost = fuel_g
    soc_cost = SOC_WEIGHT*soc_penalty_value
    irr_cost = IRR_WEIGHT*float(bool(irr))
    return {"fuel_reward": -fuel_cost,
            "soc_penalty_raw": soc_penalty_value,
            "soc_running_reward": -soc_cost,
            "soc_terminal_reward": 0.0,
            "soc_reward": -soc_cost,
            "irr_reward": -irr_cost,
            "reward": -fuel_cost-soc_cost-irr_cost}


class HEVEnvironment:
    def __init__(self, cycle: CycleData, initial_soc: float = INITIAL_SOC):
        self.cycle = cycle
        self.reset(initial_soc)

    def reset(self, initial_soc: float = INITIAL_SOC) -> np.ndarray:
        if not math.isfinite(initial_soc) or not 0.0 <= initial_soc <= 1.0:
            raise ValueError("初始SOC必须在[0,1]内且为有限值。")
        self.plant = PriusGen3Plant(payload_mass_kg=PAYLOAD_MASS_KG)
        self.index, self.soc = 0, float(initial_soc)
        return normalize_state(self.raw_state())

    def raw_state(self) -> np.ndarray:
        points = self.cycle.points
        if self.index >= len(points)-1:
            # terminal next state is masked by done, with no invented final interval.
            return np.array([points[-1].speed_m_s, 0.0, self.soc], dtype=np.float64)
        left, right = points[self.index:self.index+2]
        acceleration = (right.speed_m_s-left.speed_m_s)/CONTROL_DT_S
        midpoint = 0.5*(left.speed_m_s+right.speed_m_s)
        # Same arithmetic as the plant: torque request times wheel angular speed.
        torque = self.plant.road_load_force(midpoint, acceleration)*self.plant.wheel_radius_m
        power = torque*(midpoint/self.plant.wheel_radius_m)
        return np.array([left.speed_m_s, power, self.soc], dtype=np.float64)

    def step(self, action_raw: np.ndarray, reward_mode: str = "full") -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        state_raw = self.raw_state()
        state_norm = normalize_state(state_raw)
        left, right = self.cycle.points[self.index:self.index+2]
        request_n, request_t = map_action(action_raw)
        info = self.plant.step(car_speed_m_s=left.speed_m_s,
                              acceleration_m_s2=(right.speed_m_s-left.speed_m_s)/CONTROL_DT_S,
                              engine_speed_command_rpm=request_n,
                              engine_torque_command_nm=request_t, soc=self.soc, dt=CONTROL_DT_S)
        _assert_finite_output(info, self.index)
        if not math.isclose(float(state_raw[1]), info["wheel_power_request_w"],
                            rel_tol=1e-10, abs_tol=1e-6):
            raise RuntimeError("状态轮端需求功率与车机计算不一致。")
        self.index += 1
        self.soc = float(info["soc"])
        done = self.index == len(self.cycle.points)-1
        constraints = _constraint_record(info)
        components = reward_components(float(info["fuel_g_step"]), self.soc, done, constraints["irr"])
        if reward_mode == "stage_a":
            # Stage A learns only action feasibility. Keep the physical and
            # reward components in the row, but expose only -sigma_I*Irr to SAC.
            components["reward"] = components["irr_reward"]
        elif reward_mode != "full":
            raise ValueError(f"未知奖励模式：{reward_mode}")
        row = {"step_index": self.index-1, "time_start_s": left.time_s,
               "time_end_s": right.time_s, "done": done,
               "state_speed_m_s": float(state_raw[0]), "state_power_request_w": float(state_raw[1]),
               "state_soc": float(state_raw[2]),
               **{f"state_norm_{i}": float(x) for i, x in enumerate(state_norm)},
               "action_raw_n": float(action_raw[0]), "action_raw_t": float(action_raw[1]),
               "action_request_n_rpm": request_n, "action_request_t_nm": request_t,
               "action_exec_n_rpm": info["engine_speed_rpm"],
               "action_exec_t_nm": info["engine_torque_nm"],
               "fuel_l_step": info["fuel_g_step"]/(1000.0*FUEL_DENSITY_KG_PER_L),
               "fuel_rate_l_s": info["fuel_rate_g_s"]/(1000.0*FUEL_DENSITY_KG_PER_L),
               **components, **constraints, **info}
        return normalize_state(self.raw_state()), components["reward"], done, row


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(3, HIDDEN_DIM), nn.ReLU(),
                                      nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.ReLU())
        self.mean_head, self.log_std_head = nn.Linear(HIDDEN_DIM, 2), nn.Linear(HIDDEN_DIM, 2)

    def parameters_of_distribution(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden = self.backbone(state)
        return self.mean_head(hidden), self.log_std_head(hidden).clamp(-20.0, 2.0)

    def sample(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self.parameters_of_distribution(state)
        distribution = Normal(mean, log_std.exp())
        z = distribution.rsample()
        action = torch.tanh(z)
        log_probability = (distribution.log_prob(z)-torch.log(1-action.pow(2)+1e-6)).sum(
            dim=-1, keepdim=True)
        return action, log_probability

    def deterministic(self, state: torch.Tensor) -> torch.Tensor:
        mean, _ = self.parameters_of_distribution(state)
        return torch.tanh(mean)


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(5, HIDDEN_DIM), nn.ReLU(),
                                     nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.ReLU(), nn.Linear(HIDDEN_DIM, 1))

    def forward(self, state: torch.Tensor, action_raw: torch.Tensor) -> torch.Tensor:
        return self.network(torch.cat([state, action_raw], dim=-1))


class UniformReplay:
    REPLAY_TYPE = "uniform_with_replacement"
    FIELDS = {"state": 3, "action": 2, "reward": 1, "next_state": 3, "done": 1, "irr": 1}

    def __init__(self, capacity: int = REPLAY_CAPACITY):
        self.capacity, self.position, self.size = capacity, 0, 0
        self.arrays = {name: np.empty((capacity, width), dtype=np.float32) for name, width in self.FIELDS.items()}

    def add(self, state, action_raw, reward, next_state, done, irr):
        for name, value in zip(self.FIELDS, (state, action_raw, reward, next_state, float(done), float(irr))):
            self.arrays[name][self.position] = value
        self.position = (self.position+1) % self.capacity
        self.size = min(self.size+1, self.capacity)

    def sample(self, device):
        if self.size < BATCH_SIZE:
            raise RuntimeError("均匀回放样本不足。")
        indices = np.random.randint(0,self.size,size=BATCH_SIZE)
        return {name:torch.as_tensor(a[indices],dtype=torch.float32,device=device)
                for name,a in self.arrays.items()}

    def state_dict(self):
        return {"replay_type":self.REPLAY_TYPE,"capacity":self.capacity,"position":self.position,"size":self.size,
                "arrays":{name:a[:self.size].copy() for name,a in self.arrays.items()}}

    def load_state_dict(self, state):
        size, pos = int(state["size"]), int(state["position"])
        if (state.get("replay_type") != self.REPLAY_TYPE or state["capacity"] != self.capacity
                or not 0 <= size <= self.capacity or not 0 <= pos < self.capacity
                or (size < self.capacity and pos != size) or set(state["arrays"]) != set(self.FIELDS)):
            raise ValueError("均匀回放续训状态不一致。")
        for name,width in self.FIELDS.items():
            values = np.asarray(state["arrays"][name])
            if values.shape != (size,width) or not np.all(np.isfinite(values)):
                raise ValueError(f"回放字段损坏：{name}")
            self.arrays[name][:size] = values
        self.size, self.position = size, pos


def make_replay(capacity):
    return UniformReplay(capacity)


def replay_description():
    return UniformReplay.REPLAY_TYPE


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def rng_state() -> Dict[str, Any]:
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state: Dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if state["torch_cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu() for x in state["torch_cuda"]])


def atomic_torch_save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    # A Python file handle also supports Chinese paths on older PyTorch/Windows.
    with temporary.open("wb") as handle:
        torch.save(value, handle)
    os.replace(temporary, path)


def load_checkpoint(path: Path, device: torch.device) -> Dict[str, Any]:
    # 只载入本实验自身的训练、选模和评估检查点，兼容旧版PyTorch。
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # compatibility with older PyTorch without weights_only
        return torch.load(path, map_location=device)


class SAC:
    def __init__(self, device: torch.device):
        self.device = device
        self.actor = Actor().to(device)
        self.q1, self.q2 = Critic().to(device), Critic().to(device)
        self.target_q1, self.target_q2 = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        for parameter in list(self.target_q1.parameters())+list(self.target_q2.parameters()):
            parameter.requires_grad_(False)
        self.log_alpha = torch.tensor(math.log(INITIAL_ALPHA), dtype=torch.float32,
                                      device=device, requires_grad=True)
        adam = dict(lr=LEARNING_RATE, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), **adam)
        self.critic_optimizer = torch.optim.Adam(list(self.q1.parameters())+list(self.q2.parameters()), **adam)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], **adam)
        self.updates = 0
        self.policy_update_opportunities = 0
        self.actor_updates = 0
        self.alpha_updates = 0

    @torch.no_grad()
    def action(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        action = self.actor.deterministic(tensor) if deterministic else self.actor.sample(tensor)[0]
        return action.squeeze(0).cpu().numpy().copy()

    def reset_optimizers_for_stage_b(self) -> None:
        """Clear Adam moments, hard-copy target Critics, restart delay clock."""
        adam = dict(lr=LEARNING_RATE, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), **adam)
        self.critic_optimizer = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), **adam)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], **adam)
        with torch.no_grad():
            self.target_q1.load_state_dict(self.q1.state_dict())
            self.target_q2.load_state_dict(self.q2.state_dict())
        self.policy_update_opportunities = 0

    def update(self, replay: UniformReplay, critic_only: bool = False,
               actor_update_interval: int = 1, alpha_update_interval: int = 1) -> Dict[str, float]:
        if not isinstance(actor_update_interval, int) or actor_update_interval < 1:
            raise ValueError("Actor更新间隔必须为正整数。")
        if not isinstance(alpha_update_interval, int) or alpha_update_interval < 1:
            raise ValueError("α更新间隔必须为正整数。")
        batch = replay.sample(self.device)
        state, action = batch["state"], batch["action"]
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            next_action, next_logp = self.actor.sample(batch["next_state"])
            next_q = torch.minimum(self.target_q1(batch["next_state"], next_action),
                                   self.target_q2(batch["next_state"], next_action))
            target = batch["reward"]+GAMMA*(1-batch["done"])*(next_q-alpha*next_logp)
        q1, q2 = self.q1(state, action), self.q2(state, action)
        td1, td2 = target-q1, target-q2
        q1_loss, q2_loss = td1.pow(2).mean(), td2.pow(2).mean()
        self.critic_optimizer.zero_grad(set_to_none=True)
        (q1_loss+q2_loss).backward()
        self.critic_optimizer.step()
        # Critic-only recalibration freezes Actor and alpha and does not advance
        # the eligible-update clock. Actor and alpha have independent gates.
        if not critic_only:
            self.policy_update_opportunities += 1
        actor_updated = (not critic_only and
                         self.policy_update_opportunities % actor_update_interval == 0)
        alpha_updated = (not critic_only and
                         self.policy_update_opportunities % alpha_update_interval == 0)
        actor_loss_value, alpha_loss_value, entropy_value = 0.0, 0.0, 0.0
        logp = None
        if actor_updated:
            critic_parameters = list(self.q1.parameters())+list(self.q2.parameters())
            for parameter in critic_parameters:
                parameter.requires_grad_(False)
            sampled_action, logp = self.actor.sample(state)
            actor_loss = (alpha*logp-torch.minimum(self.q1(state, sampled_action),
                                                 self.q2(state, sampled_action))).mean()
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optimizer.step()
            for parameter in critic_parameters:
                parameter.requires_grad_(True)
            self.actor_updates += 1
            actor_loss_value = actor_loss.item()
        elif alpha_updated:
            # Use the current policy on this same sampled batch, with no Actor
            # graph. Do not reuse stale log_prob from a previous update.
            with torch.no_grad():
                _, logp = self.actor.sample(state)
        if alpha_updated:
            alpha_loss = -(self.log_alpha*(logp.detach()+TARGET_ENTROPY)).mean()
            self.alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_optimizer.step()
            self.alpha_updates += 1
            alpha_loss_value = alpha_loss.item()
        if logp is not None:
            entropy_value = -logp.mean().item()
        with torch.no_grad():
            for target_net, online_net in [(self.target_q1, self.q1), (self.target_q2, self.q2)]:
                for target_parameter, parameter in zip(target_net.parameters(), online_net.parameters()):
                    target_parameter.mul_(1-TAU).add_(parameter, alpha=TAU)
            td = (td1.abs()+td2.abs())/2
            stats = {"q1_loss": q1_loss.item(), "q2_loss": q2_loss.item(),
                     "actor_loss": actor_loss_value, "alpha_loss": alpha_loss_value,
                     "alpha": self.log_alpha.exp().item(), "policy_entropy": entropy_value,
                     "td_error_mean": td.mean().item(), "td_error_max": td.max().item(),
                     "actor_updated": actor_updated, "alpha_updated": alpha_updated,
                     "policy_entropy_sampled": logp is not None,
                     "actor_update_interval": actor_update_interval,
                     "alpha_update_interval": alpha_update_interval,
                     "policy_update_opportunities": self.policy_update_opportunities,
                     "actor_updates_total": self.actor_updates,
                     "alpha_updates_total": self.alpha_updates}
        if not all(math.isfinite(x) for x in stats.values()):
            raise RuntimeError("SAC更新出现非有限损失；保留已有日志，不伪造训练结果。")
        self.updates += 1
        return stats

    def state_dict(self) -> Dict[str, Any]:
        return {"actor": self.actor.state_dict(), "q1": self.q1.state_dict(), "q2": self.q2.state_dict(),
                "target_q1": self.target_q1.state_dict(), "target_q2": self.target_q2.state_dict(),
                "log_alpha": self.log_alpha.detach().clone(),
                "actor_optimizer": self.actor_optimizer.state_dict(),
                "critic_optimizer": self.critic_optimizer.state_dict(),
                "alpha_optimizer": self.alpha_optimizer.state_dict(), "updates": self.updates,
                "policy_update_opportunities": self.policy_update_opportunities,
                "actor_updates": self.actor_updates, "alpha_updates": self.alpha_updates}

    def load_state_dict(self, state: Dict[str, Any], optimizers: bool = True) -> None:
        for name in ["actor", "q1", "q2", "target_q1", "target_q2"]:
            getattr(self, name).load_state_dict(state[name])
        with torch.no_grad():
            self.log_alpha.copy_(state["log_alpha"].to(self.device))
        if optimizers:
            for name in ["actor_optimizer", "critic_optimizer", "alpha_optimizer"]:
                getattr(self, name).load_state_dict(state[name])
        self.updates = int(state["updates"])
        self.policy_update_opportunities = int(state.get("policy_update_opportunities", 0))
        # Old source checkpoints are from A or its pre-B entry, where every
        # optimizer update trained Actor and alpha. No old B learning is reused.
        self.actor_updates = int(state.get("actor_updates", self.updates))
        self.alpha_updates = int(state.get("alpha_updates", self.updates))


def _constraint_record(result: Dict[str, object]) -> Dict[str, bool]:
    """统一使用方案第6.2节的Irr；原始物理标志不清除、不覆盖。"""
    braking_met = bool(result["wheel_power_request_w"] < 0.0 and result["demand_met"])
    causes = {
        "irr_engine_speed": bool(result["engine_speed_command_limited"]),
        "irr_engine_torque": bool(result["engine_torque_command_limited"]),
        "irr_mg2": bool(result["mg2_machine_limited"] and not braking_met),
        "irr_battery": bool(result["battery_limited"] and not braking_met),
        "irr_kinematic": bool(result["kinematic_infeasible"]),
        "irr_demand": not bool(result["demand_met"]),
    }
    requested_on = float(result["engine_torque_command_nm"]) > 1e-12
    adjusted = requested_on and (
        abs(float(result["engine_speed_command_rpm"]) - float(result["engine_speed_rpm"])) > 1e-6
        or abs(float(result["engine_torque_command_nm"]) - float(result["engine_torque_nm"])) > 1e-7
    )
    return {
        "irr": any(causes.values()),
        "braking_demand_met": braking_met,
        "normal_braking_limit_exempt": bool(
            braking_met and (result["mg2_machine_limited"] or result["battery_limited"])
        ),
        **causes,
        "engine_command_adjusted": bool(adjusted),
    }


def _assert_finite_output(result: Dict[str, object], step_index: int) -> None:
    for key, value in result.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if not math.isfinite(float(value)):
                raise RuntimeError(f"第{step_index}步输出{key}出现NaN或无穷值")


def _sum(rows: Iterable[Dict[str, object]], key: str) -> float:
    return float(sum(float(row[key]) for row in rows))


def _count_true(rows: Iterable[Dict[str, object]], key: str) -> int:
    return int(sum(bool(row[key]) for row in rows))


def _maximum_abs(rows: Sequence[Dict[str, object]], key: str) -> float:
    return float(max(abs(float(row[key])) for row in rows))


def _battery_stored_energy_wh(soc: float, plant: PriusGen3Plant) -> float:
    """Approximate stored battery energy from the model OCV-SOC curve."""
    soc = float(np.clip(soc, 0.0, 1.0))
    axis = plant.battery_soc_axis
    voltage = plant.battery_ocv_v
    integral = 0.0
    for left, right, v_left, v_right in zip(axis[:-1], axis[1:], voltage[:-1], voltage[1:]):
        if soc <= left:
            break
        upper = min(soc, float(right))
        if upper <= left:
            continue
        fraction = (upper - float(left)) / (float(right) - float(left))
        v_upper = float(v_left) + fraction * (float(v_right) - float(v_left))
        integral += 0.5 * (float(v_left) + v_upper) * (upper - float(left))
        if soc <= right:
            break
    return float(plant.battery_capacity_rated_ah * integral)


def _build_summary(
    cycle_path: Path,
    points: Sequence[CyclePoint],
    rows: Sequence[Dict[str, object]],
    plant: PriusGen3Plant,
) -> Dict[str, object]:
    duration_s = points[-1].time_s - points[0].time_s
    distance_m = sum(
        0.5 * (left.speed_m_s + right.speed_m_s) * (right.time_s - left.time_s)
        for left, right in zip(points, points[1:])
    )
    distance_km = distance_m / 1000.0
    fuel_total_g = _sum(rows, "fuel_g_step")
    fuel_total_l = _sum(rows, "fuel_l_step")
    battery_net_wh = _sum(rows, "battery_energy_wh_step")
    initial_soc = float(rows[0]["soc_prev"])
    final_soc = float(rows[-1]["soc"])
    soc_values = [initial_soc] + [float(row["soc"]) for row in rows]

    return {
        "model_version": MODEL_VERSION,
        "cycle_name": cycle_path.stem,
        "experiment": EXPERIMENT,
        "action_source": "SAC_deterministic",
        "simulated_steps": len(rows),
        "duration_s": duration_s,
        "distance_km": distance_km,
        "average_speed_km_h": distance_km / duration_s * 3600.0,
        "maximum_speed_km_h": max(point.speed_m_s for point in points) * 3.6,
        "initial_soc": initial_soc,
        "final_soc": final_soc,
        "soc_delta": final_soc - initial_soc,
        "minimum_soc": min(soc_values),
        "maximum_soc": max(soc_values),
        "fuel_total_g": fuel_total_g,
        "fuel_total_l": fuel_total_l,
        "fuel_l_per_100km": fuel_total_l / distance_km * 100.0 if distance_km > 0.0 else None,
        "battery_energy_change_kwh": (_battery_stored_energy_wh(initial_soc, plant) - _battery_stored_energy_wh(final_soc, plant)) / 1000.0,
        "combined_fuel_k_l_per_100km": (
            (fuel_total_l + COMBINED_FUEL_K_L_PER_KWH *
             ((_battery_stored_energy_wh(initial_soc, plant) - _battery_stored_energy_wh(final_soc, plant)) / 1000.0))
            / distance_km * 100.0 if distance_km > 0.0 else None),
        "combined_fuel_conversion_k_l_per_kwh": COMBINED_FUEL_K_L_PER_KWH,
        "fuel_density_kg_per_l": FUEL_DENSITY_KG_PER_L,
        "soc_rmse": math.sqrt(sum((float(row["soc"]) - SOC_REFERENCE) ** 2 for row in rows) / len(rows)),
        "within_common_soc_working_band": all(SELECTION_SOC_LOW <= s <= SELECTION_SOC_HIGH for s in soc_values),
        "soc_working_band_low": SELECTION_SOC_LOW,
        "soc_working_band_high": SELECTION_SOC_HIGH,
        "soc_working_band_violation_steps": sum(not SELECTION_SOC_LOW <= s <= SELECTION_SOC_HIGH for s in soc_values[1:]),
        "soc_working_band_violation_integral_soc_s": sum(
            (max(SELECTION_SOC_LOW-float(r["soc"]),0.0)+max(float(r["soc"])-SELECTION_SOC_HIGH,0.0))*float(r["dt_s"])
            for r in rows),
        "maximum_soc_working_band_violation": max(
            max(SELECTION_SOC_LOW-s,0.0)+max(s-SELECTION_SOC_HIGH,0.0) for s in soc_values),
        "soc_reward_mode": CURRENT_CASE.mode,
        "soc_reward_low": CURRENT_CASE.low,
        "soc_reward_high": CURRENT_CASE.high,
        "zero_demand_unmet": all(bool(row["demand_met"]) for row in rows),
        "irr_steps": _count_true(rows, "irr"),
        "irr_rate": _count_true(rows, "irr") / len(rows),
        "zero_irr": not any(bool(row["irr"]) for row in rows),
        "irr_engine_speed_steps": _count_true(rows, "irr_engine_speed"),
        "irr_engine_torque_steps": _count_true(rows, "irr_engine_torque"),
        "irr_mg2_steps": _count_true(rows, "irr_mg2"),
        "irr_battery_steps": _count_true(rows, "irr_battery"),
        "irr_kinematic_steps": _count_true(rows, "irr_kinematic"),
        "irr_demand_steps": _count_true(rows, "irr_demand"),
        "normal_braking_limit_exempt_steps": _count_true(rows, "normal_braking_limit_exempt"),
        "engine_command_adjusted_steps": _count_true(rows, "engine_command_adjusted"),
        "battery_net_energy_wh": battery_net_wh,
        "electric_energy_consumed_wh": _sum(rows, "electric_energy_consumed_wh_step"),
        "electric_energy_recovered_wh": _sum(rows, "electric_energy_recovered_wh_step"),
        "battery_net_wh_per_km": battery_net_wh / distance_km if distance_km > 0.0 else None,
        "traction_shortfall_energy_wh": sum(
            float(row["traction_shortfall_power_w"]) * float(row["dt_s"]) / 3600.0
            for row in rows
        ),
        "electrical_unserved_energy_wh": sum(
            float(row["electrical_power_unserved_w"]) * float(row["dt_s"]) / 3600.0
            for row in rows
        ),
        "demand_unmet_steps": len(rows) - _count_true(rows, "demand_met"),
        "traction_unmet_steps": len(rows) - _count_true(rows, "traction_demand_met"),
        "electrical_unmet_steps": len(rows) - _count_true(rows, "electrical_demand_met"),
        "engine_on_steps": _count_true(rows, "engine_on"),
        "engine_on_fraction": sum(float(row["dt_s"]) for row in rows if row["engine_on"]) / duration_s,
        "engine_average_efficiency": (
            sum(float(row["engine_power_w"]) * float(row["dt_s"]) for row in rows)
            / (_sum(rows, "fuel_g_step") * plant.engine_lhv_j_g)
            if _sum(rows, "fuel_g_step") > 0.0 else None
        ),
        "engine_high_efficiency_time_fraction": (
            sum(float(row["dt_s"]) for row in rows if row["engine_on"] and float(row["engine_efficiency"]) >= ENGINE_HIGH_EFFICIENCY_THRESHOLD)
            / sum(float(row["dt_s"]) for row in rows if row["engine_on"])
            if any(bool(row["engine_on"]) for row in rows) else None
        ),
        "engine_high_efficiency_threshold": ENGINE_HIGH_EFFICIENCY_THRESHOLD,
        "engine_speed_limited_steps": _count_true(rows, "engine_speed_command_limited"),
        "engine_torque_limited_steps": _count_true(rows, "engine_torque_command_limited"),
        "mg2_limited_steps": _count_true(rows, "mg2_machine_limited"),
        "battery_limited_steps": _count_true(rows, "battery_limited"),
        "engine_protection_spin_steps": _count_true(rows, "engine_protection_spin"),
        "kinematic_infeasible_steps": _count_true(rows, "kinematic_infeasible"),
        "maximum_abs_mg1_speed_rpm": _maximum_abs(rows, "mg1_speed_rpm"),
        "maximum_abs_mg2_speed_rpm": _maximum_abs(rows, "mg2_speed_rpm"),
        "maximum_abs_mg1_torque_nm": _maximum_abs(rows, "mg1_torque_nm"),
        "maximum_abs_mg2_torque_nm": _maximum_abs(rows, "mg2_torque_nm"),
        "maximum_battery_discharge_power_w": max(float(row["battery_power_w"]) for row in rows),
        "maximum_battery_charge_power_w": max(max(-float(row["battery_power_w"]), 0.0) for row in rows),
        "maximum_abs_battery_current_a": _maximum_abs(rows, "battery_current_a"),
        "minimum_battery_voltage_v": min(float(row["battery_voltage_v"]) for row in rows),
        "maximum_battery_voltage_v": max(float(row["battery_voltage_v"]) for row in rows),
        "maximum_abs_wheel_power_error_w": _maximum_abs(rows, "wheel_power_error_w"),
        "maximum_abs_psd_error_w": _maximum_abs(rows, "psd_identity_error_w"),
        "maximum_abs_electrical_balance_error_w": _maximum_abs(rows, "electrical_balance_error_w"),
    }


def _save_plots(
    output: Path,
    rows: Sequence[Dict[str, object]],
    summary: Dict[str, object],
    plant: PriusGen3Plant,
) -> List[str]:
    if not SAVE_PLOTS:
        return []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("数值结果已保存；安装matplotlib后可生成结果图：pip install matplotlib")
        return []
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    saved: List[str] = []

    times = [float(rows[0]["time_start_s"])] + [float(row["time_end_s"]) for row in rows]
    soc = [float(rows[0]["soc_prev"])] + [float(row["soc"]) for row in rows]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axhspan(SELECTION_SOC_LOW, SELECTION_SOC_HIGH, color="#e2e8f0", label="Common selection SOC band")
    if CURRENT_CASE.mode == "band":
        ax.axhspan(CURRENT_CASE.low, CURRENT_CASE.high, color="#dbeafe", label="Training zero-penalty SOC band")
    ax.axhline(SOC_REFERENCE, color="#64748b", linestyle="--", linewidth=1)
    ax.plot(times, soc, color="#2563eb", label=f"{EXPERIMENT} SOC")
    ax.set(xlabel="Time (s)", ylabel="SOC", title=f"{EXPERIMENT} - {summary['cycle_name']}: SOC")
    ax.set_ylim(max(0.0, min(min(soc), SELECTION_SOC_LOW) - 0.03), min(1.02, max(max(soc), SELECTION_SOC_HIGH) + 0.03))
    ax.legend(loc="best")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "soc.png", dpi=180)
    plt.close(fig)
    saved.append("soc.png")

    mid_times = [(float(row["time_start_s"]) + float(row["time_end_s"])) / 2 for row in rows]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, height_ratios=[3, 1])
    axes[0].plot(mid_times, [float(row["wheel_power_request_w"]) / 1000 for row in rows], label="Requested", color="#2563eb")
    axes[0].plot(mid_times, [float(row["wheel_power_actual_w"]) / 1000 for row in rows], label="Actual", color="#f97316", linestyle="--", linewidth=1)
    axes[0].set(ylabel="Wheel power (kW)", title=f"{EXPERIMENT} - {summary['cycle_name']}: demand tracking")
    axes[0].legend(loc="best")
    axes[1].plot(mid_times, [float(row["wheel_power_error_w"]) for row in rows], color="#475569")
    axes[1].set(xlabel="Time (s)", ylabel="Error (W)")
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "wheel_power.png", dpi=180)
    plt.close(fig)
    saved.append("wheel_power.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    contours = ax.contourf(plant.engine_speed_axis_rpm, plant.engine_torque_axis_nm,
                           plant.engine_efficiency_map.T, levels=15, cmap="viridis")
    fig.colorbar(contours, ax=ax, label="Brake thermal efficiency")
    active = [row for row in rows if row["engine_on"]]
    if active:
        ax.scatter([float(row["engine_speed_rpm"]) for row in active],
                   [float(row["engine_torque_nm"]) for row in active],
                   s=9, color="#fb923c", alpha=0.6, label=f"Executed {EXPERIMENT} points")
        ax.legend(loc="best")
    ax.set(xlabel="Engine speed (rpm)", ylabel="Engine torque (N m)", title=f"{EXPERIMENT} - {summary['cycle_name']}: engine operating points")
    fig.tight_layout()
    fig.savefig(output / "engine_workpoints.png", dpi=180)
    plt.close(fig)
    saved.append("engine_workpoints.png")

    raw_keys = ["engine_speed_limited_steps", "engine_torque_limited_steps", "mg2_limited_steps", "battery_limited_steps", "kinematic_infeasible_steps", "demand_unmet_steps"]
    irr_keys = ["irr_engine_speed_steps", "irr_engine_torque_steps", "irr_mg2_steps", "irr_battery_steps", "irr_kinematic_steps", "irr_demand_steps"]
    labels = ["Engine speed", "Engine torque", "MG2", "Battery", "Kinematics", "Demand"]
    positions = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(positions - 0.18, [int(summary[key]) for key in raw_keys], 0.36, color="#94a3b8", label="Raw physical flags")
    ax.bar(positions + 0.18, [int(summary[key]) for key in irr_keys], 0.36, color="#2563eb", label="Counted as Irr causes")
    ax.set_xticks(positions, labels)
    ax.set(ylabel="Step count", title=f"{EXPERIMENT} constraints (total Irr steps: {summary['irr_steps']}; causes may overlap)")
    ax.legend(loc="best")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "constraint_counts.png", dpi=180)
    plt.close(fig)
    saved.append("constraint_counts.png")
    return saved


def episode_summary(cycle: CycleData, env: HEVEnvironment, rows: List[Dict[str, Any]],
                    seed: int, episode: int, phase: str) -> Dict[str, Any]:
    summary = _build_summary(cycle.spec.path, cycle.points, rows, env.plant)
    summary.update(cycle_name=cycle.spec.name, seed=seed, episode=episode, phase=phase,
                   source=cycle.spec.source, action_source="SAC_stochastic" if phase == "train" else "SAC_deterministic")
    for key in ["reward", "fuel_reward", "soc_penalty_raw", "soc_reward",
                "soc_running_reward", "soc_terminal_reward", "irr_reward"]:
        summary[f"{key}_total"] = _sum(rows, key)
    summary["feasibility_pass"] = summary["irr_steps"] == 0 and summary["demand_unmet_steps"] == 0
    summary["soc_pass"] = summary["within_common_soc_working_band"]
    summary["qualified"] = summary["feasibility_pass"] and summary["soc_pass"]
    return summary


def save_step_rows(path: Path, rows: List[Dict[str, Any]]) -> None:
    # 新奖励直接使用g/step，因此必须保留原始质量、奖励分项和物理标志。
    write_csv(path, rows)


def save_cycle_metadata(output: Path, cycle: CycleData) -> None:
    write_json(output / "cycle_parameters.json", cycle.metadata)
    write_csv(output / "processed_cycle.csv", [
        {"time_s": p.time_s, "speed_m_s": p.speed_m_s, "speed_km_h": p.speed_m_s*3.6}
        for p in cycle.points])


def evaluate(agent: SAC, cycle: CycleData, seed: int, episode: int, output: Path,
             phase: str = "checkpoint_eval", plots: bool = False) -> Dict[str, Any]:
    """固定SOC、均值动作、完整工况；不写经验池，不更新网络，不采样噪声。"""
    output.mkdir(parents=True, exist_ok=True)
    env = HEVEnvironment(cycle)
    state, rows, total_fuel = normalize_state(env.raw_state()), [], 0.0
    for step in range(len(cycle.points)-1):
        action = agent.action(state, deterministic=True)
        state, _, done, row = env.step(action)
        total_fuel += row["fuel_l_step"]
        row.update(seed=seed, episode=episode, phase=phase, cycle_name=cycle.spec.name,
                   global_step="", action_source="SAC_deterministic", fuel_cumulative_l=total_fuel)
        rows.append(row)
    if not done:
        raise RuntimeError("确定性评估未完成整个工况。")
    summary = episode_summary(cycle, env, rows, seed, episode, phase)
    save_step_rows(output / "step_results.csv", rows)
    write_json(output / "cycle_summary.json", summary)
    write_csv(output / "cycle_summary.csv", [summary])
    save_cycle_metadata(output, cycle)
    if plots:
        _save_plots(output, rows, summary, env.plant)
    fuel_text = "无里程，未定义" if summary["fuel_l_per_100km"] is None else f"{summary['fuel_l_per_100km']:.6f} L/100 km"
    (output / "summary.txt").write_text(
        f"{EXPERIMENT} | {cycle.spec.name} | seed={seed} | checkpoint_episode={episode}\n"
        f"原始油耗：{fuel_text}；总燃油：{summary['fuel_total_l']:.9f} L\n"
        f"SOC折算油耗：{summary['combined_fuel_k_l_per_100km']} L/100 km；"
        f"参考系数k={COMBINED_FUEL_K_L_PER_KWH:.2f} L/kWh（用于选模与报告，不进入训练奖励）\n"
        f"终端SOC：{summary['final_soc']:.9f}；SOC变化：{summary['soc_delta']:+.9f}\n"
        f"Irr：{summary['irr_steps']}步；触发率：{summary['irr_rate']:.6%}\n"
        f"需求未满足：{summary['demand_unmet_steps']}步；"
        f"牵引缺供：{summary['traction_shortfall_energy_wh']:.9f} Wh；"
        f"电缺供：{summary['electrical_unserved_energy_wh']:.9f} Wh\n"
        f"当前工况验收：{'达标' if summary['qualified'] else '未达标'}\n"
        "单圈合格条件为零Irr、零需求未满足且全程SOC在共同[0.50,0.70]内；WLTC/CITY/MOUNTAIN/HIGHWAY用于联合选模，四条外部测试工况不参与。\n",
        encoding="utf-8")
    return summary


def algorithm_config() -> Dict[str, Any]:
    return {"experiment": EXPERIMENT, "implementation_version": IMPLEMENTATION_VERSION,
        "training_form": "two_stage_WLTC_then_WLTC_CITY_MOUNTAIN_HIGHWAY",
        "seeds": SEEDS, "top_k_per_seed": 1,
        "total_wltc_equivalent_episodes_including_stage_a": TOTAL_EPISODES,
        "budget_unit": "environment_steps", "initial_soc": INITIAL_SOC,
        "control_dt_s": CONTROL_DT_S, "payload_mass_kg": PAYLOAD_MASS_KG,
        "state_dimensions": 3, "action_dimensions": 2, "hidden_dimensions": [HIDDEN_DIM, HIDDEN_DIM],
        "state_normalization": ["2*clip(v/50,0,1)-1", "clip(P_req/100000,-1,1)", "2*SOC-1"],
        "activation": "ReLU", "gamma": GAMMA, "tau": TAU,
        "learning_rate_actor": LEARNING_RATE, "learning_rate_critic": LEARNING_RATE,
        "learning_rate_alpha": LEARNING_RATE,
        "initial_alpha": INITIAL_ALPHA, "target_entropy": TARGET_ENTROPY,
        "batch_size": BATCH_SIZE, "stage_a_replay_capacity": REPLAY_CAPACITY,
        "stage_b_replay_capacity": STAGE_B_REPLAY_CAPACITY,
        "replay_type": replay_description(),
        "per": False, "importance_sampling": False,
        "random_exploration_steps": RANDOM_EXPLORATION_STEPS, "learning_starts": LEARNING_STARTS,
        "stage_b_learning_starts": BATCH_SIZE, "updates_per_environment_step": 1,
        "stage_a_actor_update_interval": 1, "stage_a_alpha_update_interval": 1,
        "stage_b_actor_update_interval": ACTOR_UPDATE_INTERVAL,
        "stage_b_alpha_update_interval": ALPHA_UPDATE_INTERVAL,
        "stage_b_critic_recalibration_episodes": 2, "stage_b_critic_recalibration_cycle": "WLTC",
        "stage_a_min_episodes": 15, "stage_a_max_episodes": 45,
        "stage_a_eval_interval_episodes": EVAL_INTERVAL, "stage_a_consecutive_zero_irr_evals": 3,
        "evaluation_interval_wltc_equivalents": EVAL_INTERVAL,
        "target_critic_update_interval": 1, "stage_a_gamma": GAMMA,
        "deadzone": DEADZONE, "stage_a_deadzone": DEADZONE,
        "soc_reference": SOC_REFERENCE, "soc_low": SOC_LOW, "soc_high": SOC_HIGH,
        "soc_penalty": CURRENT_CASE.mode, "soc_weight": SOC_WEIGHT,
        "irr_reward_weight": IRR_WEIGHT, "terminal_soc_weight": 0.0,
        "reward_version": "original_A2_band_058_062", "fuel_reward": "-fuel_g_step_without_scaling",
        "stage_b_initial_soc_sampling": "fixed", "evaluation_initial_soc": INITIAL_SOC,
        "training_step_fractions": TRAIN_STEP_FRACTIONS,
        "selection_cycle_weights": SELECTION_CYCLE_WEIGHTS, "checkpoint_selection": SELECTION_RULE,
        "selection_soc_working_band": [SELECTION_SOC_LOW, SELECTION_SOC_HIGH],
        "selection_soc_scope": "all_four_complete_training_traces_including_initial_soc",
        "selection_weight_provenance": SELECTION_WEIGHT_PROVENANCE,
        "automatic_early_stopping": False, "continuous_wltc_cycles": CONTINUOUS_WLTC_CYCLES,
        "continuous_wltc_diagnostic_only": True, "self_collected_content_validation": "strict_1s_and_published_geometry",
        "fuel_density_kg_per_l": FUEL_DENSITY_KG_PER_L,
        "combined_fuel_conversion_k_l_per_kwh": COMBINED_FUEL_K_L_PER_KWH,
        "engine_high_efficiency_threshold_logging_only": ENGINE_HIGH_EFFICIENCY_THRESHOLD}



def checkpoint_payload(agent: SAC, seed: int, episode: int, global_step: int,
                       candidates: List[Dict[str, Any]], parameters: Dict[str, Any],
                       stage: str, replay: UniformReplay,
                       stage_a_candidates: List[Dict[str, Any]], stage_a_zero_irr_evals: int,
                       stage_a_best: Optional[Dict[str, Any]], stage_b_start_episode: Optional[int],
                       stage_a_switch_episode: Optional[int],
                       training_state: Optional[Dict[str, Any]] = None,
                       include_replay: bool = True) -> Dict[str, Any]:
    payload = {"schema_version": 6, "suite_name": SUITE_NAME,
        "implementation_version": IMPLEMENTATION_VERSION,
        "soc_reward_case": asdict(CURRENT_CASE), "experiment": EXPERIMENT,
        "seed": seed, "episode": episode, "global_step": global_step, "stage": stage,
        "agent": agent.state_dict(), "config": parameters, "rng": rng_state(),
        "candidates": copy.deepcopy(candidates), "stage_a_candidates": copy.deepcopy(stage_a_candidates),
        "stage_a_zero_irr_evals": stage_a_zero_irr_evals, "stage_a_best": copy.deepcopy(stage_a_best),
        "stage_b_start_episode": stage_b_start_episode, "stage_a_switch_episode": stage_a_switch_episode,
        "fixed_training_initial_soc": INITIAL_SOC, "replay_capacity": replay.capacity,
        "mixed_training_state": copy.deepcopy(training_state or new_mixed_training_state(parameters, global_step))}
    if include_replay:
        payload["replay"] = replay.state_dict()
    else:
        payload["checkpoint_type"] = "candidate_for_selection_not_for_resume"
    return payload



def prune_logs_for_resume(seed_dir: Path, episode: int, global_step: int) -> None:
    for name, key, limit in [("training_episodes.csv", "episode", episode),
                             ("gradient_updates.csv", "global_step", global_step)]:
        path = seed_dir / name
        if not path.is_file():
            continue
        temporary = path.with_suffix(".resume.tmp")
        with path.open(encoding="utf-8-sig", newline="") as source, temporary.open(
                "w", encoding="utf-8-sig", newline="") as destination:
            reader = csv.DictReader(source)
            writer = csv.DictWriter(destination, fieldnames=reader.fieldnames or [])
            writer.writeheader()
            for row in reader:
                if int(row[key]) <= limit:
                    writer.writerow(row)
        os.replace(temporary, path)
    for folder in [seed_dir / "training_steps", seed_dir / "evaluations", seed_dir / "checkpoints"]:
        if not folder.is_dir():
            continue
        for path in folder.iterdir():
            limit = global_step if path.name.startswith("stage_b_step_") else episode
            if path.name.startswith(("stage_b_step_", "stage_a_episode_", "episode_")):
                number = int(path.stem.rsplit("_", 1)[1])
                if number > limit:
                    shutil.rmtree(path) if path.is_dir() else path.unlink()



def train_seed(seed: int, run_dir: Path, cycles: Sequence[CycleData], device: torch.device,
               parameters: Dict[str, Any], resume: bool) -> None:
    seed_dir = run_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    agent, replay = SAC(device), make_replay(capacity=REPLAY_CAPACITY)
    by_name = {c.spec.name: c for c in cycles}
    wltc = by_name["WLTC"]
    protocol = parameters["training_protocol"]
    budget = int(protocol["total_training_steps"])
    interval = int(protocol["evaluation_interval_steps"])
    probabilities = protocol["episode_sampling_probabilities"]
    candidates, stage_a_candidates, history = [], [], []
    global_step, start_episode = 0, 1
    stage, zero_evals = "stage_a", 0
    stage_a_best = stage_b_start_episode = stage_a_switch_episode = None
    training_state = new_mixed_training_state(parameters)
    latest = seed_dir / "latest_training.pt"
    if resume and latest.is_file():
        saved = load_checkpoint(latest, device)
        if (saved.get("suite_name") != SUITE_NAME or saved.get("implementation_version") != IMPLEMENTATION_VERSION
                or saved["seed"] != seed or saved["experiment"] != EXPERIMENT):
            raise ValueError("续训检查点与本实验版本、种子或配置不一致。")
        agent.load_state_dict(saved["agent"])
        stage = saved["stage"]
        if stage not in {"stage_a", "stage_b"}:
            raise ValueError("未知续训阶段。")
        replay = make_replay(capacity=STAGE_B_REPLAY_CAPACITY if stage == "stage_b" else REPLAY_CAPACITY)
        replay.load_state_dict(saved["replay"])
        global_step, start_episode = int(saved["global_step"]), int(saved["episode"]) + 1
        candidates, stage_a_candidates = saved["candidates"], saved["stage_a_candidates"]
        zero_evals, stage_a_best = int(saved["stage_a_zero_irr_evals"]), saved["stage_a_best"]
        stage_b_start_episode, stage_a_switch_episode = saved["stage_b_start_episode"], saved["stage_a_switch_episode"]
        training_state = saved["mixed_training_state"]
        if saved["config"]["training_protocol"] != protocol:
            raise ValueError("续训的训练步数预算或工况长度/比例发生变化。")
        restore_rng(saved["rng"])
        prune_logs_for_resume(seed_dir, start_episode - 1, global_step)
        history = load_csv(seed_dir / "training_episodes.csv")
        write_candidate_logs(seed_dir, stage_a_candidates, candidates)
        print(f"[{EXPERIMENT} seed={seed}] 从step={global_step}、episode={start_episode}恢复。", flush=True)
    elif latest.exists():
        raise ValueError("目录已有训练检查点，请使用--resume。")
    elif resume:
        prune_logs_for_resume(seed_dir, 0, 0)

    def payload(ep, include_replay=True):
        return checkpoint_payload(agent, seed, ep, global_step, candidates, parameters, stage, replay,
            stage_a_candidates, zero_evals, stage_a_best, stage_b_start_episode, stage_a_switch_episode,
            training_state, include_replay)

    def switch_to_stage_b(ep):
        nonlocal stage, replay, stage_b_start_episode, stage_a_switch_episode
        if stage != "stage_a" or ep < 15 or ep % EVAL_INTERVAL:
            return False
        if zero_evals < 3 and ep < 45:
            return False
        if zero_evals < 3:
            source = load_checkpoint(seed_dir / stage_a_best["checkpoint_path"], device)
            agent.load_state_dict(source["agent"], optimizers=False)
        replay = make_replay(capacity=STAGE_B_REPLAY_CAPACITY)
        agent.reset_optimizers_for_stage_b()
        stage, stage_b_start_episode, stage_a_switch_episode = "stage_b", ep + 1, ep
        training_state["next_evaluation_step"] = (global_step // interval + 1) * interval
        atomic_torch_save(seed_dir / "stage_b_entry.pt", payload(ep))
        print(f"  阶段B入口：step={global_step}，共享回放池={STAGE_B_REPLAY_CAPACITY}，先校准2圈WLTC。", flush=True)
        return True

    if resume and switch_to_stage_b(start_episode - 1):
        atomic_torch_save(latest, payload(start_episode - 1))
    update_log = StreamCSV(seed_dir / "gradient_updates.csv")
    episode = start_episode
    try:
        while global_step < budget:
            started = time.perf_counter()
            stage_a_episode = stage == "stage_a"
            b_index = episode - stage_b_start_episode + 1 if stage_b_start_episode else 0
            critic_only = not stage_a_episode and b_index <= 2
            mixed_episode = not stage_a_episode and not critic_only
            chosen_name = str(np.random.choice(list(probabilities), p=list(probabilities.values()))) if mixed_episode else "WLTC"
            cycle = by_name[chosen_name]
            episode_probability = probabilities[chosen_name] if mixed_episode else 1.0
            reward_mode = "stage_a" if stage_a_episode else "full"
            env = HEVEnvironment(cycle, initial_soc=INITIAL_SOC)
            state, rows, update_stats, total_fuel = normalize_state(env.raw_state()), [], [], 0.0
            actor_interval = 1 if stage_a_episode else ACTOR_UPDATE_INTERVAL
            alpha_interval = 1 if stage_a_episode else ALPHA_UPDATE_INTERVAL
            episode_start_step = global_step
            for step in range(min(len(cycle.points)-1, budget-global_step)):
                random_action = global_step < RANDOM_EXPLORATION_STEPS
                action = np.random.uniform(-1., 1., 2).astype(np.float32) if random_action else agent.action(state)
                next_state, reward, done, row = env.step(action, reward_mode=reward_mode)
                global_step += 1
                truncated = global_step == budget and not done
                # Budget truncation is not a natural terminal: preserve next-state bootstrap.
                replay.add(state, action, reward, next_state, done, row["irr"])
                if not stage_a_episode:
                    training_state["stage_b_steps"] += 1
                    training_state["stage_b_steps_by_cycle"][chosen_name] += 1
                    if mixed_episode:
                        training_state["mixed_steps_by_cycle"][chosen_name] += 1
                    else:
                        training_state["calibration_steps"] += 1
                total_fuel += row["fuel_l_step"]
                row.update(seed=seed, episode=episode, cycle_name=chosen_name, stage=stage,
                    phase="stage_a_train" if stage_a_episode else "stage_b_train", global_step=global_step,
                    action_source="uniform_random" if random_action else "SAC_stochastic",
                    replay_size=replay.size, replay_capacity=replay.capacity, fuel_cumulative_l=total_fuel,
                    critic_only=critic_only, train_initial_soc=INITIAL_SOC, initial_soc_randomized=False,
                    stage_b_episode_index=b_index, mixed_episode=mixed_episode,
                    episode_sampling_probability=episode_probability, truncated_by_step_budget=truncated,
                    replay_terminal=done)
                rows.append(row)
                minimum = LEARNING_STARTS if stage_a_episode else BATCH_SIZE
                if global_step >= LEARNING_STARTS and replay.size >= minimum:
                    stats = agent.update(replay, critic_only=critic_only,
                        actor_update_interval=actor_interval, alpha_update_interval=alpha_interval)
                    update_stats.append(stats)
                    update_log.add({"seed": seed, "episode": episode, "stage": stage, "cycle_name": chosen_name,
                        "global_step": global_step, "gradient_update": agent.updates,
                        "replay_size": replay.size, "replay_capacity": replay.capacity,
                        "replay_sampling": replay_description(), "critic_only": critic_only, **stats})
                state = next_state
                if not stage_a_episode and (global_step >= training_state["next_evaluation_step"] or global_step == budget):
                    folder = seed_dir / "evaluations" / f"stage_b_step_{global_step:09d}"
                    joint, individual = evaluate_joint(agent, cycles, seed, episode, global_step, folder)
                    relative = f"checkpoints/stage_b_step_{global_step:09d}.pt"
                    elapsed = time.perf_counter() - started
                    item = {"seed": seed, "episode": episode, "global_step": global_step, "stage": "stage_b",
                        "checkpoint_path": relative, "summary": joint, "cycle_summaries": individual,
                        "training_elapsed_seconds_to_checkpoint": training_state["training_elapsed_seconds"] + elapsed,
                        "stage_b_elapsed_seconds_to_checkpoint": training_state["stage_b_elapsed_seconds"] + elapsed}
                    candidates.append(item)
                    while training_state["next_evaluation_step"] <= global_step:
                        training_state["next_evaluation_step"] += interval
                    atomic_torch_save(seed_dir / relative, payload(episode, include_replay=False))
                    write_candidate_logs(seed_dir, stage_a_candidates, candidates)
                    scores = ", ".join(f"{name}={corrected_fuel(result):.4f}" for name,result in individual.items())
                    print(f"  联合评估 step={global_step}: {scores}, J={joint['joint_corrected_fuel_l_per_100km']:.4f}, "
                          f"{'四工况合格' if joint['qualified'] else '未同时合格'}", flush=True)

            summary_cycle = replace(cycle, points=cycle.points[:len(rows)+1])
            summary = episode_summary(summary_cycle, env, rows, seed, episode, "train")
            summary.update(stage=stage, cycle_name=chosen_name, reward_mode=reward_mode, critic_only=critic_only,
                stage_b_episode_index=b_index, train_initial_soc=INITIAL_SOC, initial_soc_randomized=False,
                global_step=global_step, episode_start_global_step=episode_start_step,
                episode_interaction_steps=len(rows), mixed_episode=mixed_episode,
                episode_sampling_probability=episode_probability, truncated_by_step_budget=not done,
                gradient_updates_total=agent.updates, gradient_updates_this_episode=len(update_stats),
                replay_size=replay.size, replay_capacity=replay.capacity,
                actor_update_interval=actor_interval, alpha_update_interval=alpha_interval,
                actor_updates_this_episode=sum(int(s["actor_updated"]) for s in update_stats),
                alpha_updates_this_episode=sum(int(s["alpha_updated"]) for s in update_stats),
                actor_updates_total=agent.actor_updates, alpha_updates_total=agent.alpha_updates,
                policy_update_opportunities=agent.policy_update_opportunities,
                uniform_sample_probability=1.0/replay.size)
            for key in ("q1_loss", "q2_loss", "actor_loss", "alpha_loss", "alpha", "policy_entropy", "td_error_mean", "td_error_max"):
                flag = {"actor_loss":"actor_updated", "alpha_loss":"alpha_updated", "policy_entropy":"policy_entropy_sampled"}.get(key)
                values = [s[key] for s in update_stats if flag is None or s[flag]]
                summary[key] = (max(values) if key == "td_error_max" else float(np.mean(values))) if values else None
            summary["alpha_last"] = agent.log_alpha.exp().detach().item()
            if stage_a_episode and episode >= 15 and episode % EVAL_INTERVAL == 0:
                evaluation = evaluate(agent, wltc, seed, episode,
                    seed_dir / "evaluations" / f"stage_a_episode_{episode:03d}", phase="stage_a_eval")
                zero_evals = zero_evals + 1 if evaluation["irr_steps"] == 0 else 0
                item = {"seed": seed, "episode": episode, "global_step": global_step, "stage":"stage_a",
                    "checkpoint_path":f"checkpoints/stage_a_episode_{episode:03d}.pt", "summary":evaluation}
                stage_a_candidates.append(item)
                if stage_a_best is None or (evaluation["irr_steps"], episode) < (stage_a_best["summary"]["irr_steps"], stage_a_best["episode"]):
                    stage_a_best = copy.deepcopy(item)
                atomic_torch_save(seed_dir / item["checkpoint_path"], payload(episode, include_replay=False))
                write_candidate_logs(seed_dir, stage_a_candidates, candidates)
            summary["elapsed_seconds"] = time.perf_counter() - started
            training_state["training_elapsed_seconds"] += summary["elapsed_seconds"]
            if not stage_a_episode:
                training_state["stage_b_elapsed_seconds"] += summary["elapsed_seconds"]
            for name, count in training_state["mixed_steps_by_cycle"].items():
                summary[f"mixed_steps_{name}"] = count
            save_step_rows(seed_dir / "training_steps" / f"episode_{episode:04d}.csv", rows)
            history.append(summary)
            write_csv(seed_dir / "training_episodes.csv", history)
            update_log.flush()
            if stage_a_episode:
                switch_to_stage_b(episode)
            atomic_torch_save(latest, payload(episode))
            corrected_value = summary["combined_fuel_k_l_per_100km"]
            corrected_text = "n/a_zero_distance" if corrected_value is None else f"{corrected_value:.4f}"
            print(f"[{EXPERIMENT} seed={seed}] episode={episode} step={global_step}/{budget} "
                  f"cycle={chosen_name} stage={summary['stage']} critic_only={critic_only} "
                  f"corrected={corrected_text} Irr={summary['irr_steps']}", flush=True)
            episode += 1
    finally:
        update_log.close()
    if not candidates:
        raise RuntimeError("没有阶段B联合选模候选；请检查训练预算。")
    prepare_best_model(seed_dir, device, candidates)
    write_json(seed_dir / "training_budget_summary.json", {"seed": seed, "global_step":global_step,
        "target_total_training_steps":budget, "completed_episodes":episode-1,
        "stage_a_switch_episode":stage_a_switch_episode, **training_state})



def aggregate_results(run_dir: Path, parameters: Dict[str, Any], expected_names: Sequence[str]) -> None:
    seeds = parameters["algorithm"]["seeds"]
    rows = []
    for seed in seeds:
        for name in expected_names:
            path = run_dir / f"seed_{seed}" / "final_results" / name / "cycle_summary.json"
            if path.exists():
                row = json.loads(path.read_text(encoding="utf-8"))
                rows.append(row)
    write_csv(run_dir / "seed_results.csv", rows)
    aggregates = []
    for name in expected_names:
        group = [row for row in rows if row["cycle_name"] == name]
        seed_ids = [row["seed"] for row in group]
        complete = sorted(seed_ids) == sorted(seeds)
        record: Dict[str, Any] = {"experiment": EXPERIMENT, "cycle_name": name,
                  "source": group[0]["source"] if group else None,
                  "expected_seed_count": len(seeds), "completed_seed_count": len(group),
                  "expected_seeds": ";".join(map(str, seeds)), "completed_seeds": ";".join(map(str, seed_ids)),
                  "complete": complete, "preselection_three_seed_result": complete and seeds == [0, 1, 2],
                  "joint_selected_qualified_seed_count": sum(r["selected_checkpoint_qualified"] for r in group),
                  "current_cycle_qualified_seed_count": sum(r["qualified"] for r in group),
                  "current_cycle_zero_demand_unmet_seed_count": sum(r["zero_demand_unmet"] for r in group)}
        # No failure-seed exclusion. Missing seeds yield empty means/std, not a misleading partial mean.
        if group:
            numeric_keys = list(dict.fromkeys(k for row in group for k, v in row.items()
                            if isinstance(v, (int, float)) and not isinstance(v, bool)
                            and k not in {"seed", "episode", "selected_checkpoint_episode"}))
            for key in numeric_keys:
                values = [r.get(key) for r in group]
                usable = complete and all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)
                record[f"{key}_mean"] = float(np.mean(values)) if usable else None
                record[f"{key}_sample_std"] = float(np.std(values, ddof=1)) if usable and len(values) > 1 else None
        aggregates.append(record)
    write_csv(run_dir / "aggregate_results.csv", aggregates)
    write_json(run_dir / "aggregate_results.json", aggregates)


def training_plots(run_dir: Path, parameters: Dict[str, Any]) -> None:
    if not SAVE_PLOTS:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(2,3,figsize=(15,8))
    keys = [("joint_corrected_fuel_l_per_100km","Joint corrected fuel (L/100 km)"),
            ("WLTC_combined_fuel_k_l_per_100km","WLTC corrected fuel (L/100 km)"),
            ("CITY_combined_fuel_k_l_per_100km","CITY corrected fuel (L/100 km)"),
            ("MOUNTAIN_combined_fuel_k_l_per_100km","MOUNTAIN corrected fuel (L/100 km)"),
            ("HIGHWAY_combined_fuel_k_l_per_100km","HIGHWAY corrected fuel (L/100 km)"),
            ("irr_steps","Four training cycles: total Irr steps")]
    for seed in SEEDS:
        rows = [r for r in load_csv(run_dir/f"seed_{seed}"/"checkpoint_evaluations.csv") if r["stage"]=="stage_b"]
        for ax,(key,label) in zip(axes.flat,keys):
            ax.plot([int(r["global_step"]) for r in rows],[float(r[key]) for r in rows],label=f"seed {seed}")
            ax.set(xlabel="Training environment steps including stage A",ylabel=label)
            ax.grid(alpha=.2)
            ax.legend()
    fig.tight_layout()
    fig.savefig(run_dir/"joint_evaluation_curves.png",dpi=180)
    plt.close(fig)



def get_device(requested: str) -> torch.device:
    """Resolve the configured device, preferring CUDA only for the auto setting."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("指定了CUDA，但当前PyTorch无法使用CUDA；请检查安装或改为cpu。")
    return torch.device(requested)


def validate_specs(specs: Sequence[CycleSpec]) -> None:
    """Reject duplicate or unsafe cycle names before creating result folders."""
    names = [spec.name for spec in specs]
    if len(set(names)) != len(names):
        raise ValueError("工况name不得重复，避免测试结果相互覆盖。")
    for name in names:
        if not name or name in {".", ".."} or any(char in name for char in "/\\:"):
            raise ValueError("工况name请用普通文件夹名称，不能含路径分隔符。")


def soc_penalty_raw(next_soc: float) -> float:
    deviation = (next_soc - SOC_REFERENCE) ** 2
    return deviation if next_soc < SOC_LOW or next_soc > SOC_HIGH else 0.0


def configure_case(case: SOCRewardCase) -> None:
    global CURRENT_CASE, EXPERIMENT, SOC_LOW, SOC_HIGH
    CURRENT_CASE = case
    EXPERIMENT = case.name
    SOC_LOW, SOC_HIGH = case.low, case.high








def load_vehicle_model() -> None:
    """载入恢复版随附的原Prius模型。"""
    global plant_module, PriusGen3Plant, MODEL_VERSION
    model_path = MODEL_DIRECTORY / "model_prius3.py"
    sys.path.insert(0, str(MODEL_DIRECTORY))
    spec = importlib.util.spec_from_file_location("model_prius3", model_path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"无法载入车辆模型：{model_path}")
    plant_module = importlib.util.module_from_spec(spec)
    sys.modules["model_prius3"] = plant_module
    spec.loader.exec_module(plant_module)
    PriusGen3Plant = plant_module.PriusGen3Plant
    MODEL_VERSION = getattr(plant_module, "MODEL_VERSION", "not_specified")


def run_parameters(device: torch.device, train_cycle: CycleData) -> Dict[str, Any]:
    return {"created_at":datetime.now().astimezone().isoformat(timespec="seconds"),
        "suite_name":SUITE_NAME, "soc_reward_case":asdict(CURRENT_CASE), "algorithm":algorithm_config(),
        "stage_a_train_cycle":train_cycle.metadata,
        "versions_record_only":{"python":platform.python_version(),"numpy":np.__version__,"torch":str(torch.__version__),"device":str(device)},
        "model_version_record_only":MODEL_VERSION,"model_path":str(MODEL_DIRECTORY/"model_prius3.py"),
        "model_sha256":hashlib.sha256((MODEL_DIRECTORY/"model_prius3.py").read_bytes()).hexdigest(),
        "script_path":str(Path(__file__).resolve()),"checkpoint_selection":SELECTION_RULE,
        "test_protocol":"WLTC/CITY/MOUNTAIN/HIGHWAY joint selection; NEDC/UDDS/HWFET/US06 external tests; same frozen best on all 8 cycles"}






def evaluate_continuous_wltc(agent: SAC, cycle: CycleData, seed: int, episode: int,
                             output: Path) -> Dict[str, Any]:
    """保留同一个车辆对象和SOC，连续运行完整WLTC；仅作冻结模型诊断。"""
    output.mkdir(parents=True, exist_ok=True)
    endpoint_gap = abs(cycle.points[-1].speed_m_s - cycle.points[0].speed_m_s)
    if endpoint_gap > 1e-6:
        result = {"status": "not_run", "reason": "WLTC首尾速度不同，不能直接循环衔接",
                  "endpoint_speed_gap_m_s": endpoint_gap, "diagnostic_only": True}
        write_json(output / "summary.json", result)
        return result
    env = HEVEnvironment(cycle)
    boundaries, summaries, plot_times, plot_soc = [INITIAL_SOC], [], [0.0], [INITIAL_SOC]
    duration = cycle.points[-1].time_s - cycle.points[0].time_s
    all_irr, all_unmet = 0, 0
    for number in range(1, CONTINUOUS_WLTC_CYCLES + 1):
        if number > 1:
            env.index = 0  # 不调用reset；车辆内部状态和上一圈SOC均保留。
        state, rows, fuel = normalize_state(env.raw_state()), [], 0.0
        for _ in range(len(cycle.points) - 1):
            action = agent.action(state, deterministic=True)
            state, _, done, row = env.step(action)
            fuel += row["fuel_l_step"]
            row.update(seed=seed, episode=episode, phase="continuous_wltc_diagnostic",
                       cycle_name=cycle.spec.name, continuous_cycle=number,
                       continuous_time_start_s=(number-1)*duration+row["time_start_s"],
                       continuous_time_end_s=(number-1)*duration+row["time_end_s"],
                       action_source="SAC_deterministic", fuel_cumulative_l=fuel)
            rows.append(row)
            plot_times.append(row["continuous_time_end_s"])
            plot_soc.append(float(row["soc"]))
        if not done:
            raise RuntimeError("连续WLTC诊断未完整运行当前循环。")
        summary = episode_summary(cycle, env, rows, seed, episode, "continuous_wltc_diagnostic")
        summary.update(continuous_cycle=number, diagnostic_only=True)
        summaries.append(summary)
        boundaries.append(summary["final_soc"])
        all_irr += int(summary["irr_steps"])
        all_unmet += int(summary["demand_unmet_steps"])
        save_step_rows(output / f"cycle_{number}" / "step_results.csv", rows)
        write_json(output / f"cycle_{number}" / "cycle_summary.json", summary)
    changes = [b-a for a,b in zip(boundaries,boundaries[1:])]
    result = {"status": "completed", "diagnostic_only": True, "cycles": len(summaries),
              "boundary_soc": boundaries, "soc_change_per_cycle": changes,
              "initial_soc": boundaries[0], "final_soc": boundaries[-1],
              "minimum_soc": min(plot_soc), "maximum_soc": max(plot_soc),
              "total_irr_steps": all_irr, "total_demand_unmet_steps": all_unmet,
              "all_cycles_in_common_soc_working_band": all(s["soc_pass"] for s in summaries),
              "last_cycle_soc_change": changes[-1],
              "same_direction_boundary_changes": all(d>1e-9 for d in changes) or all(d< -1e-9 for d in changes),
              "last_to_first_absolute_soc_change_ratio": abs(changes[-1])/abs(changes[0]) if abs(changes[0])>1e-12 else None,
              "note": "记录漂移，不新增收敛阈值、不回头重选检查点；单调变化也可能逐渐收敛。"}
    write_csv(output / "cycle_summaries.csv", summaries)
    write_json(output / "summary.json", result)
    if SAVE_PLOTS:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(11,4))
            ax.axhspan(SELECTION_SOC_LOW, SELECTION_SOC_HIGH, color="#e2e8f0", label="Common SOC working band")
            ax.axhline(SOC_REFERENCE, color="#64748b", linestyle="--")
            ax.plot(plot_times, plot_soc, color="#2563eb")
            ax.set(xlabel="Continuous time (s)", ylabel="SOC", title=f"{EXPERIMENT}: continuous WLTC, seed={seed}")
            ax.legend(); fig.tight_layout(); fig.savefig(output / "continuous_soc.png", dpi=180); plt.close(fig)
        except ImportError:
            pass
    return result











def corrected_fuel(summary: Dict[str, Any]) -> float:
    return 100.0 * (float(summary["fuel_total_l"]) + COMBINED_FUEL_K_L_PER_KWH *
                    float(summary["battery_energy_change_kwh"])) / float(summary["distance_km"])


def select_top_checkpoints(candidates: Sequence[Dict[str, Any]],
                           top_k: Optional[int] = None) -> List[Dict[str, Any]]:
    """四训练工况均合格优先，按固定权重综合油耗选一个best；无合格时按论文回退。"""
    if not candidates:
        raise RuntimeError("阶段B没有四训练工况联合候选检查点。")
    limit = TOP_K if top_k is None else int(top_k)
    if limit != 1:
        raise ValueError("本实验每个种子只导出一个综合油耗best。")
    unique = {}
    for candidate in candidates:
        unique.setdefault(int(candidate["global_step"]), candidate)
    def economic_key(c):
        return (float(c["summary"]["joint_corrected_fuel_l_per_100km"]), int(c["global_step"]))
    def fallback_key(c):
        s = c["summary"]
        return (s["irr_steps"], s["demand_unmet_steps"],
                s["soc_working_band_violation_integral_soc_s"], *economic_key(c))
    qualified = sorted((c for c in unique.values() if c["summary"]["qualified"]), key=economic_key)
    failed = sorted((c for c in unique.values() if not c["summary"]["qualified"]), key=fallback_key)
    chosen = copy.deepcopy((qualified + failed)[0])
    good = bool(chosen["summary"]["qualified"])
    chosen.update(rank=1, selection_tier="qualified" if good else "fallback_unqualified",
        selection_rule=SELECTION_RULE if good else "fallback_sum_irr_then_unmet_then_soc_violation_then_joint_corrected_fuel",
        selection_role="joint_combined_fuel", selection_cycle_weights=SELECTION_CYCLE_WEIGHTS,
        selection_correction_k_l_per_kwh=COMBINED_FUEL_K_L_PER_KWH,
        selection_corrected_fuel_l_per_100km=chosen["summary"]["joint_corrected_fuel_l_per_100km"],
        qualified_candidate_count=len(qualified), candidate_count=len(unique), requested_top_k=1)
    return [chosen]



def choose_checkpoint(candidates: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return select_top_checkpoints(candidates, top_k=1)[0]


def prepare_best_model(seed_dir: Path, device: torch.device,
                       candidates: Optional[Sequence[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    catalog = seed_dir / "checkpoint_candidate_catalog.json"
    if candidates is None:
        candidates = (json.loads(catalog.read_text(encoding="utf-8")) if catalog.is_file()
                      else load_checkpoint(seed_dir / "latest_training.pt", device)["candidates"])
    write_json(catalog, list(candidates))
    item = choose_checkpoint(candidates)
    item.update(model_directory="best_model", model_checkpoint_path="best_model/checkpoint.pt",
        training_time_scope="stage_a_plus_b", stage_a_reused=False,
        reused_stage_a_elapsed_seconds=None)
    folder = seed_dir / "best_model"
    target = folder / "checkpoint.pt"
    same = False
    if target.is_file():
        old = load_checkpoint(target, device)
        same = (old.get("suite_name") == SUITE_NAME and old.get("implementation_version") == IMPLEMENTATION_VERSION
                and int(old.get("global_step", -1)) == int(item["global_step"]))
    if not same:
        for stale in (folder / "final_results", folder / "continuous_WLTC"):
            if stale.is_dir():
                shutil.rmtree(stale)
        source = load_checkpoint(seed_dir / item["checkpoint_path"], device)
        selected = {key:source[key] for key in ("schema_version", "suite_name", "implementation_version", "experiment",
            "seed", "episode", "global_step", "stage", "agent", "config", "stage_a_switch_episode", "stage_b_start_episode")}
        selected.update(checkpoint_type="selected_model_for_evaluation", selection=item)
        atomic_torch_save(target, selected)
    write_json(folder / "selection.json", item)
    write_json(seed_dir / "best_selection.json", item)
    write_json(seed_dir / "selection.json", item)
    write_csv(seed_dir / "best_selection.csv", [{"rank":1, "episode":item["episode"],
        "global_step":item["global_step"], "selection_tier":item["selection_tier"],
        "selection_rule":item["selection_rule"], **item["summary"],
        "training_elapsed_seconds_to_checkpoint":item["training_elapsed_seconds_to_checkpoint"],
        "stage_b_elapsed_seconds_to_checkpoint":item["stage_b_elapsed_seconds_to_checkpoint"],
        "stage_a_reused":item["stage_a_reused"], "model_checkpoint_path":item["model_checkpoint_path"]}])
    primary = load_checkpoint(target, device)
    primary["selection"] = item
    atomic_torch_save(seed_dir / "final_checkpoint.pt", primary)
    return [item]



def annotate_rank_summary(summary: Dict[str, Any], item: Dict[str, Any]) -> None:
    summary.update(selected_checkpoint_episode=item["episode"], selected_checkpoint_global_step=item["global_step"],
        selected_checkpoint_qualified=bool(item["summary"]["qualified"]), joint_selection_rank=1,
        selected_checkpoint_rank=1, selection_role="joint_combined_fuel",
        selection_tier=item["selection_tier"], selection_rule=item["selection_rule"],
        selection_joint_corrected_fuel_l_per_100km=item["summary"]["joint_corrected_fuel_l_per_100km"],
        selection_WLTC_corrected_fuel_l_per_100km=corrected_fuel(item["cycle_summaries"]["WLTC"]),
        training_elapsed_seconds_to_checkpoint=item["training_elapsed_seconds_to_checkpoint"],
        stage_b_elapsed_seconds_to_checkpoint=item["stage_b_elapsed_seconds_to_checkpoint"],
        training_time_scope=item["training_time_scope"], stage_a_reused=item["stage_a_reused"],
        reused_stage_a_elapsed_seconds=item["reused_stage_a_elapsed_seconds"])
    for name, result in item["cycle_summaries"].items():
        summary[f"selection_{name}_corrected_fuel_l_per_100km"] = corrected_fuel(result)
    if summary["cycle_name"] in SELECTION_CYCLE_WEIGHTS:
        summary["cycle_role"] = "training_and_selection_cycle_report"
    elif summary["cycle_name"] in TRAIN_STEP_FRACTIONS:
        summary["cycle_role"] = "training_cycle_diagnostic_no_selection"
    else:
        summary["cycle_role"] = "external_test_no_selection"



def save_primary_summary(seed_dir: Path, cycle_name: str, summary: Dict[str, Any]) -> None:
    output = seed_dir / "final_results" / cycle_name
    write_json(output / "cycle_summary.json", summary)
    write_csv(output / "cycle_summary.csv", [summary])


def evaluate_best_wltc(seed_dir: Path, selections: Sequence[Dict[str, Any]],
                       cycle: CycleData, device: torch.device) -> None:
    for item in selections:
        folder = seed_dir / item["model_directory"]
        result_path = folder / "final_results" / "WLTC" / "cycle_summary.json"
        diagnostic_path = folder / "continuous_WLTC" / "summary.json"
        agent = None
        if not result_path.is_file() or not diagnostic_path.is_file():
            checkpoint = load_checkpoint(folder / "checkpoint.pt", device)
            agent = SAC(device); agent.load_state_dict(checkpoint["agent"], optimizers=False)
        if not result_path.is_file():
            evaluate(agent, cycle, int(item["summary"]["seed"]), int(item["episode"]),
                     result_path.parent, phase="best_final_wltc", plots=SAVE_PLOTS)
        if not diagnostic_path.is_file():
            evaluate_continuous_wltc(agent, cycle, int(item["summary"]["seed"]),
                                     int(item["episode"]), folder / "continuous_WLTC")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        diagnostic = json.loads(diagnostic_path.read_text(encoding="utf-8"))
        annotate_rank_summary(result, item)
        result.update(continuous_completed=diagnostic["status"]=="completed",
            continuous_final_soc=diagnostic.get("final_soc"),
            continuous_total_irr_steps=diagnostic.get("total_irr_steps"),
            continuous_total_unmet_steps=diagnostic.get("total_demand_unmet_steps"),
            continuous_soc_band_pass=diagnostic.get("all_cycles_in_common_soc_working_band"),
            continuous_last_cycle_soc_change=diagnostic.get("last_cycle_soc_change"))
        write_json(result_path, result); write_csv(result_path.with_suffix(".csv"), [result])
        if int(item["rank"]) == 1:
            save_primary_summary(seed_dir, "WLTC", result)
            write_json(seed_dir / "continuous_WLTC" / "summary.json", diagnostic)


def evaluate_best_external(seed_dir: Path, selections: Sequence[Dict[str, Any]],
                           cycles: Sequence[CycleData], device: torch.device) -> None:
    """同一冻结best报告训练工况和四条外部测试工况，分别标明角色。"""
    for item in selections:
        folder = seed_dir / item["model_directory"]
        pending = [c for c in cycles if not (folder / "final_results" / c.spec.name / "cycle_summary.json").is_file()]
        agent = None
        if pending:
            checkpoint = load_checkpoint(folder / "checkpoint.pt", device)
            agent = SAC(device)
            agent.load_state_dict(checkpoint["agent"], optimizers=False)
        for cycle in cycles:
            path = folder / "final_results" / cycle.spec.name / "cycle_summary.json"
            if not path.is_file():
                result = evaluate(agent, cycle, int(item["summary"]["seed"]), int(item["episode"]), path.parent,
                    phase=("best_training_cycle_report" if cycle.spec.name in SELECTION_CYCLE_WEIGHTS
                           else "best_training_cycle_diagnostic" if cycle.spec.name in TRAIN_STEP_FRACTIONS
                           else "best_external_test"),
                    plots=SAVE_PLOTS)
            else:
                result = json.loads(path.read_text(encoding="utf-8"))
            annotate_rank_summary(result, item)
            write_json(path, result)
            write_csv(path.with_suffix(".csv"), [result])
            save_primary_summary(seed_dir, cycle.spec.name, result)
            print(f"[{EXPERIMENT} seed={item['summary']['seed']}] best→{cycle.spec.name}: "
                  f"综合={result['combined_fuel_k_l_per_100km']:.4f}, 原始={result['fuel_l_per_100km']:.4f}, "
                  f"SOC_RMSE={result['soc_rmse']:.5f}, Irr={result['irr_steps']}, unmet={result['demand_unmet_steps']}", flush=True)



def summarize_best_results(run_dir: Path, cases: Sequence[SOCRewardCase], cycle_names: Sequence[str]) -> None:
    rows, summaries, joint_rows = [], [], []
    for case in cases:
        case_rows = []
        for seed in SEEDS:
            seed_dir = run_dir / case.name / f"seed_{seed}"
            item = json.loads((seed_dir / "best_selection.json").read_text(encoding="utf-8"))
            joint_rows.append({"experiment":case.name, "seed":seed, "episode":item["episode"],
                "global_step":item["global_step"], **item["summary"], "selection_tier":item["selection_tier"],
                "training_elapsed_seconds_to_checkpoint":item["training_elapsed_seconds_to_checkpoint"],
                "stage_b_elapsed_seconds_to_checkpoint":item["stage_b_elapsed_seconds_to_checkpoint"],
                "stage_a_reused":item["stage_a_reused"],
                "model_checkpoint_path":str(Path(case.name) / f"seed_{seed}" / item["model_checkpoint_path"])})
            for name in cycle_names:
                path = seed_dir / "best_model" / "final_results" / name / "cycle_summary.json"
                if path.is_file():
                    result = json.loads(path.read_text(encoding="utf-8"))
                    row = {**result, "experiment":case.name, "model_checkpoint_path":item["model_checkpoint_path"]}
                    rows.append(row)
                    case_rows.append(row)
        write_csv(run_dir / case.name / "best_model_results.csv", case_rows)
        for name in cycle_names:
            group = [r for r in case_rows if r["cycle_name"] == name]
            complete = sorted(int(r["seed"]) for r in group) == sorted(SEEDS)
            record = {"experiment":case.name, "cycle_name":name, "seed_count":len(group),
                "expected_seed_count":len(SEEDS), "complete":complete,
                "qualified_seed_count":sum(bool(r["qualified"]) for r in group)}
            for key in ("fuel_l_per_100km", "combined_fuel_k_l_per_100km", "final_soc", "soc_rmse",
                        "irr_steps", "demand_unmet_steps", "training_elapsed_seconds_to_checkpoint"):
                values = [r.get(key) for r in group]
                usable = complete and all(isinstance(v,(int,float)) and math.isfinite(v) for v in values)
                record[key + "_mean"] = float(np.mean(values)) if usable else None
                record[key + "_sample_std"] = float(np.std(values,ddof=1)) if usable and len(values)>1 else None
            summaries.append(record)
    write_csv(run_dir / "Best_model_results.csv", rows)
    write_csv(run_dir / "Best_seed_summary.csv", summaries)
    write_csv(run_dir / "Best_joint_selection.csv", joint_rows)
    write_csv(run_dir / "Best_selection_cycle_results.csv", [r for r in rows if r["cycle_name"] in SELECTION_CYCLE_WEIGHTS])
    write_csv(run_dir / "Best_training_cycle_results.csv", [r for r in rows if r["cycle_name"] in TRAIN_STEP_FRACTIONS])
    write_csv(run_dir / "Best_external_test_results.csv", [r for r in rows if r["cycle_name"] not in TRAIN_STEP_FRACTIONS])
    write_csv(run_dir / "Best_US06_results.csv", [r for r in rows if r["cycle_name"] == "US06"])



SAVED_SETTING_NAMES = (
    "SEEDS", "TOTAL_EPISODES", "SOC_WEIGHT", "IRR_WEIGHT", "INITIAL_SOC", "SOC_REFERENCE",
    "SELECTION_SOC_LOW", "SELECTION_SOC_HIGH", "HIDDEN_DIM", "GAMMA", "TAU", "LEARNING_RATE",
    "INITIAL_ALPHA", "TARGET_ENTROPY", "BATCH_SIZE", "REPLAY_CAPACITY", "STAGE_B_REPLAY_CAPACITY", "RANDOM_EXPLORATION_STEPS",
    "LEARNING_STARTS", "EVAL_INTERVAL", "DEADZONE", "CONTROL_DT_S", "PAYLOAD_MASS_KG",
    "FUEL_DENSITY_KG_PER_L", "COMBINED_FUEL_K_L_PER_KWH", "ENGINE_HIGH_EFFICIENCY_THRESHOLD",
    "CONTINUOUS_WLTC_CYCLES", "TOP_K", "CPU_THREADS", "ACTOR_UPDATE_INTERVAL", "ALPHA_UPDATE_INTERVAL",
    "TRAIN_STEP_FRACTIONS", "SELECTION_CYCLE_WEIGHTS",
    "REPLAY_MODE", "SELECTION_WEIGHT_PROVENANCE")


def training_initial_soc(stage: str, stage_b_episode_index: int) -> float:
    """所有阶段和回合固定SOC初值，不使用任何初值采样器。"""
    if stage == "stage_a":
        return INITIAL_SOC
    if stage != "stage_b" or stage_b_episode_index < 1:
        raise ValueError("阶段B回合序号必须从1开始。")
    return INITIAL_SOC










def write_training_update_summary(seed_dir: Path) -> None:
    rows = load_csv(seed_dir / "training_episodes.csv")
    b_rows = [r for r in rows if r["stage"]=="stage_b"]
    mixed_rows = [r for r in b_rows if r["mixed_episode"]=="True"]
    counts = {name:sum(int(r["episode_interaction_steps"]) for r in mixed_rows if r["cycle_name"]==name)
              for name in TRAIN_STEP_FRACTIONS}
    total = sum(counts.values())
    write_json(seed_dir / "training_update_summary.json", {"experiment":EXPERIMENT,
        "fixed_training_initial_soc":INITIAL_SOC,
        "replay_type":replay_description(),
        "stage_a_replay_capacity":REPLAY_CAPACITY, "stage_b_replay_capacity":STAGE_B_REPLAY_CAPACITY,
        "stage_b_maximum_observed_replay_size":max((int(r["replay_size"]) for r in b_rows),default=0),
        "stage_b_critic_updates":sum(int(r["gradient_updates_this_episode"]) for r in b_rows),
        "stage_b_actor_updates":sum(int(r["actor_updates_this_episode"]) for r in b_rows),
        "stage_b_alpha_updates":sum(int(r["alpha_updates_this_episode"]) for r in b_rows),
        "mixed_target_step_fractions":TRAIN_STEP_FRACTIONS,
        "mixed_observed_steps_by_cycle":counts,
        "mixed_observed_step_fractions":{name:count/total if total else None for name,count in counts.items()},
        "ratio_scope":"mixed_phase_excluding_A_and_two_WLTC_critic_recalibration_episodes",
        "fraction_is_expectation_not_exact_quota":True})



def load_dataset(data_dir, highway_path=None):
    wltc, specs = make_cycle_specs(data_dir)
    if highway_path is not None:
        specs = [replace(c,path=highway_path.resolve()) if c.name == "HIGHWAY" else c for c in specs]
    validate_specs([wltc,*specs])
    cycles, errors = [], []
    for spec in [wltc,*specs]:
        try:
            cycles.append(load_cycle(spec))
        except (FileNotFoundError, ValueError, ImportError, KeyError, OSError) as exc:
            message = str(exc)
            if spec.name == "HIGHWAY" and not spec.path.is_file():
                message += " 请用--highway-path指定用户确认的HIGHWAY_372_1407_1s.csv。"
            errors.append({"cycle":spec.name,"path":str(spec.path),"error":message})
    report = {"ok":not errors,"data_directory":str(data_dir),"cycles":[c.metadata for c in cycles],"errors":errors,
              "training_cycles":list(TRAIN_STEP_FRACTIONS),"external_test_cycles":["NEDC","UDDS","HWFET","US06"]}
    if not errors:
        by_name = {c.spec.name:c for c in cycles}
        report["training_protocol"] = mixed_training_protocol([by_name[n] for n in TRAIN_STEP_FRACTIONS])
    return cycles, report


def dataset_fingerprints(cycles):
    return {c.spec.name:{"source_sha256":c.metadata["source_sha256"],
                         "processed_sha256":c.metadata["processed_sha256"]} for c in cycles}


def main() -> None:
    global SAVE_PLOTS, TRAIN_CYCLE, OTHER_CYCLE_SPECS, SELECTION_CYCLE_WEIGHTS, SELECTION_WEIGHT_PROVENANCE
    parser = argparse.ArgumentParser(description="Mix-TS-SAC恢复版：四工况40/40/10/10；100K；540000步；五种子；四训练工况选模")
    parser.add_argument("--run-dir",type=Path,help="新实验或续训目录，位于--output-root下")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--data-dir",type=Path,help="Cycle directory; defaults to data beside this script, including the HIGHWAY CSV")
    parser.add_argument("--check-data",action="store_true",help="仅检查全部数据，打印规格、错误和混合概率，不训练")
    parser.add_argument("--report",type=Path,help="--check-data 的JSON报告路径")
    parser.add_argument("--highway-path",type=Path,help="论文对应HIGHWAY的1s文件（1035s/34.763km）")
    parser.add_argument("--output-root",type=Path,default=OUTPUT_ROOT)
    parser.add_argument("--selection-weights",type=float,nargs=4,metavar=("WLTC","CITY","MOUNTAIN","HIGHWAY"),
                        help="默认各0.25；显式值非负且和为1")
    parser.add_argument("--device",default=DEVICE)
    parser.add_argument("--no-plots",action="store_true")
    args = parser.parse_args()
    if args.resume and (args.run_dir is None or args.selection_weights is not None or args.check_data):
        parser.error("Resume requires --resume --run-dir; selection weights cannot be overridden.")
    if args.report and not args.check_data:
        parser.error("--report只能与--check-data一起使用。")
    if args.selection_weights is not None:
        weights = args.selection_weights
        if any(not math.isfinite(w) or w < 0 for w in weights) or not math.isclose(sum(weights),1.0,abs_tol=1e-9):
            parser.error("联合选模权重必须非负有限且和为1。")
        SELECTION_CYCLE_WEIGHTS = dict(zip(TRAIN_STEP_FRACTIONS,weights))
        SELECTION_WEIGHT_PROVENANCE = "explicit_command_line"
    root = args.output_root.resolve()
    run_dir = args.run_dir.resolve() if args.run_dir else root/datetime.now().strftime("Mix_TS_SAC_4Cycle_%Y%m%d_%H%M%S_%f")
    try:
        run_dir.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"结果目录必须位于{root}下。") from exc
    manifest_path = run_dir/"suite_parameters.json"
    data_dir, cases = (args.data_dir or DATA_DIRECTORY).resolve(),list(SOC_REWARD_CASES)
    if args.resume:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("suite_name")!=SUITE_NAME or manifest.get("implementation_version")!=IMPLEMENTATION_VERSION:
            raise ValueError("该目录不是本四工况恢复版实验，不能与旧代码交叉续训。")
        if manifest.get("settings",{}).get("SEEDS") != [0,1,2,3,4]:
            raise ValueError("续训记录不是本次0～4五种子设置。")
        if manifest.get("all_cases_start_from_scratch") is not True or manifest.get("stage_a_reused") is not False:
            raise ValueError("只允许恢复本脚本从头开始的A+B训练记录。")
        for name in SAVED_SETTING_NAMES:
            globals()[name] = manifest["settings"][name]
        cases = [SOCRewardCase(**c) for c in manifest["soc_reward_cases"]]
        saved_data_dir = Path(manifest["data_directory"])
        data_dir = (args.data_dir or (saved_data_dir if saved_data_dir.is_dir() else DATA_DIRECTORY)).resolve()
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise ValueError("新实验需要空目录，继续本实验请使用--resume。")
    SAVE_PLOTS = SAVE_PLOTS and not args.no_plots
    highway_path = args.highway_path
    if args.resume and highway_path is None:
        saved_highway = Path(manifest["highway_path"])
        highway_path = saved_highway if args.data_dir is None and saved_highway.is_file() else data_dir / "HIGHWAY_372_1407_1s.csv"
    all_cycles, data_report = load_dataset(data_dir,highway_path)
    if args.check_data:
        if args.report:
            write_json(args.report.resolve(),data_report)
        print(json.dumps(json_ready(data_report),ensure_ascii=False,indent=2,allow_nan=False))
        if not data_report["ok"]:
            raise SystemExit(2)
        return
    if not data_report["ok"]:
        raise ValueError("数据未通过检查，未开始训练：\n"+"\n".join(e["cycle"]+": "+e["error"] for e in data_report["errors"]))
    torch.set_num_threads(CPU_THREADS)
    device = get_device(args.device)
    load_vehicle_model()
    by_name = {c.spec.name:c for c in all_cycles}
    wltc = by_name["WLTC"]
    training_cycles = [by_name[name] for name in TRAIN_STEP_FRACTIONS]
    # Reports include seen cycles too; their cycle_role identifies training/selection.
    tests = [c for c in all_cycles if c.spec.name != "WLTC"]
    protocol = mixed_training_protocol(training_cycles)
    model_sha256 = hashlib.sha256((MODEL_DIRECTORY/"model_prius3.py").read_bytes()).hexdigest()
    if args.resume:
        if manifest.get("model_sha256") != model_sha256:
            raise ValueError("车辆模型与原运行不一致，拒绝续训。")
        if manifest.get("dataset_fingerprints") != dataset_fingerprints(all_cycles):
            raise ValueError("源数据或处理后轨迹与原运行不一致，拒绝续训。")
        if manifest["training_protocol"] != protocol:
            raise ValueError("训练协议与已保存的预算、工况长度或比例不一致。")
    else:
        manifest = {"suite_name":SUITE_NAME,"implementation_version":IMPLEMENTATION_VERSION,
            "created_at":datetime.now().astimezone().isoformat(timespec="seconds"),
            "settings":{name:globals()[name] for name in SAVED_SETTING_NAMES},
            "soc_reward_cases":[asdict(c) for c in cases],"data_directory":str(data_dir),
            "model_directory":str(MODEL_DIRECTORY),"result_directory":str(run_dir),
            "training_protocol":protocol,"all_cases_start_from_scratch":True,
            "stage_a_reused":False,"stage_a_from_scratch_seeds":list(SEEDS),
            "independent_stage_b_runs":len(SEEDS),"top_k_per_seed":1,
            "selection_rule":SELECTION_RULE,"selection_cycle_weights":SELECTION_CYCLE_WEIGHTS,
            "selection_weight_provenance":SELECTION_WEIGHT_PROVENANCE,
            "dataset_fingerprints":dataset_fingerprints(all_cycles),
            "model_sha256":model_sha256,
            "highway_path":str(by_name["HIGHWAY"].spec.path.resolve()),
            "automatic_early_stopping":False,"continuous_diagnostic_only":True}
        run_dir.mkdir(parents=True,exist_ok=True)
        write_json(manifest_path,manifest)
    script_copy = run_dir/Path(__file__).name
    if Path(__file__).resolve()!=script_copy.resolve():
        shutil.copy2(Path(__file__),script_copy)
    model_copy = run_dir/"model_prius3.py"
    if (MODEL_DIRECTORY/"model_prius3.py").resolve()!=model_copy.resolve():
        shutil.copy2(MODEL_DIRECTORY/"model_prius3.py",model_copy)
    write_json(run_dir/"suite_complete.json",{"completed":False,"seeds":SEEDS,"phase":"training_and_best_testing"})
    print(f"结果：{run_dir}\n数据：{data_dir}\n设备：{device}\n"
          f"种子={SEEDS}；阶段A回放池={REPLAY_CAPACITY}，阶段B共享回放池={STAGE_B_REPLAY_CAPACITY}；"
          f"总训练预算={protocol['total_training_steps']}步；回放={REPLAY_MODE}。\n"
          f"混合阶段整圈采样概率={protocol['episode_sampling_probabilities']}；目标步数份额={TRAIN_STEP_FRACTIONS}；"
          f"联合选模权重={SELECTION_CYCLE_WEIGHTS}。",flush=True)
    for case in cases:
        configure_case(case)
        case_dir = run_dir/case.name
        case_dir.mkdir(parents=True,exist_ok=True)
        parameters = run_parameters(device,wltc)
        parameters.update(training_protocol=protocol,training_cycles=[c.metadata for c in training_cycles],
            test_cycles=[c.metadata for c in tests if c.spec.name not in TRAIN_STEP_FRACTIONS],
            reported_cycles=[c.metadata for c in [wltc,*tests]],stage_a_reused=False,
            all_cases_start_from_scratch=True,stage_a_from_scratch_seeds=list(SEEDS))
        write_json(case_dir/"run_parameters.json",parameters)
        for cycle in training_cycles:
            if not (case_dir/"training_cycles"/cycle.spec.name/"cycle_parameters.json").is_file():
                save_cycle_metadata(case_dir/"training_cycles"/cycle.spec.name,cycle)
        for seed in SEEDS:
            seed_dir = case_dir/f"seed_{seed}"
            marker = seed_dir/"training_complete.json"
            if not (args.resume and marker.is_file()):
                train_seed(seed,case_dir,training_cycles,device,parameters,args.resume)
                final_state = load_checkpoint(seed_dir/"latest_training.pt",device)
                write_json(marker,{"experiment":case.name,"seed":seed,"global_step":final_state["global_step"],
                    "completed_episodes":final_state["episode"],"stage_a_reused":False})
            write_training_update_summary(seed_dir)
            selections = prepare_best_model(seed_dir,device)
            evaluate_best_wltc(seed_dir,selections,wltc,device)
            evaluate_best_external(seed_dir,selections,tests,device)
        aggregate_results(case_dir,parameters,["WLTC",*[c.spec.name for c in tests]])
        training_plots(case_dir,parameters)
    summarize_best_results(run_dir,cases,["WLTC",*[c.spec.name for c in tests]])
    write_json(run_dir/"suite_complete.json",{"completed":True,"seeds":SEEDS,"top_k_per_seed":1,"cycle_names":list(by_name)})
    print(f"全部完成。US06五种子完整诊断：{run_dir/'Best_US06_results.csv'}\n"
          f"四训练工况分别结果：{run_dir/'Best_training_cycle_results.csv'}\n"
          f"四训练选模工况分别结果：{run_dir/'Best_selection_cycle_results.csv'}\n"
          f"全部工况逐种子：{run_dir/'Best_model_results.csv'}\n"
          f"5种子均值与样本标准差：{run_dir/'Best_seed_summary.csv'}\n"
          f"联合选模记录：{run_dir/'Best_joint_selection.csv'}",flush=True)



def read_prevalidated_cycle(spec: CycleSpec) -> CycleData:
    """兼容调用入口；已处理数据也验证有限值、严格1s时间和论文规格。"""
    return load_cycle(replace(spec, prevalidated_1s=True))


def mixed_training_protocol(cycles: Sequence[CycleData]) -> Dict[str, Any]:
    """按目标步数份额反推整圈采样概率；300是WLTC等效圈数。"""
    by_name = {c.spec.name: c for c in cycles}
    if set(by_name) != set(TRAIN_STEP_FRACTIONS):
        raise ValueError("混合训练工况必须与TRAIN_STEP_FRACTIONS逐项一致。")
    lengths = {name: len(c.points) - 1 for name, c in by_name.items()}
    if any(n < 1 for n in lengths.values()):
        raise ValueError("训练工况必须至少包含一个交互步。")
    if any(not math.isfinite(w) or w <= 0 for w in TRAIN_STEP_FRACTIONS.values()):
        raise ValueError("训练步数份额必须为正有限数。")
    total_weight = sum(TRAIN_STEP_FRACTIONS.values())
    fractions = {name: w / total_weight for name, w in TRAIN_STEP_FRACTIONS.items()}
    rates = {name: fractions[name] / lengths[name] for name in fractions}
    probability = {name: rate / sum(rates.values()) for name, rate in rates.items()}
    return {"cycle_steps": lengths, "target_mixed_step_fractions": fractions,
        "episode_sampling_probabilities": probability,
        "sampling_scope": "stage_B_after_two_WLTC_critic_recalibration_episodes",
        "sampling_method": "whole_cycle_random_choice_probability_proportional_to_weight_over_steps",
        "fraction_is_expectation": True,
        "total_training_steps": TOTAL_EPISODES * lengths["WLTC"],
        "total_wltc_equivalent_episodes_including_stage_a": TOTAL_EPISODES,
        "evaluation_interval_steps": EVAL_INTERVAL * lengths["WLTC"],
        "stage_a_cycle": "WLTC", "stage_b_critic_recalibration_cycle": "WLTC",
        "stage_b_critic_recalibration_episodes": 2,
        "last_episode_policy": "truncate_at_exact_step_budget_bootstrap_unless_naturally_terminal",
        "episode_boundary": "reset_plant_and_SOC_keep_network_optimizer_and_replay",
        "latest_checkpoint_scope": "completed_episode_boundary_mid_episode_work_replayed_on_resume"}


def new_mixed_training_state(parameters: Dict[str, Any], global_step: int = 0) -> Dict[str, Any]:
    protocol = parameters["training_protocol"]
    interval = int(protocol["evaluation_interval_steps"])
    return {"stage_b_steps": 0, "calibration_steps": 0,
        "stage_b_steps_by_cycle": {name: 0 for name in TRAIN_STEP_FRACTIONS},
        "mixed_steps_by_cycle": {name: 0 for name in TRAIN_STEP_FRACTIONS},
        "next_evaluation_step": (global_step // interval + 1) * interval,
        "training_elapsed_seconds": 0.0, "stage_b_elapsed_seconds": 0.0}


def joint_selection_summary(summaries: Dict[str, Dict[str, Any]], seed: int,
                            episode: int, global_step: int) -> Dict[str, Any]:
    if set(summaries) != set(SELECTION_CYCLE_WEIGHTS):
        raise ValueError("联合选模必须完整评估四条训练工况。")
    score = sum(SELECTION_CYCLE_WEIGHTS[name] * corrected_fuel(s)
                for name, s in summaries.items())
    if not math.isfinite(score):
        raise RuntimeError("联合综合油耗为非有限值。")
    result = {"seed": seed, "episode": episode, "global_step": global_step,
        "cycle_name": "+".join(SELECTION_CYCLE_WEIGHTS), "joint_corrected_fuel_l_per_100km": score,
        "qualified": all(bool(s["qualified"]) for s in summaries.values()),
        "irr_steps": sum(int(s["irr_steps"]) for s in summaries.values()),
        "demand_unmet_steps": sum(int(s["demand_unmet_steps"]) for s in summaries.values()),
        "soc_working_band_violation_integral_soc_s": sum(
            float(s["soc_working_band_violation_integral_soc_s"]) for s in summaries.values())}
    for name, summary in summaries.items():
        for key in ("combined_fuel_k_l_per_100km", "fuel_l_per_100km", "soc_rmse", "final_soc",
                    "minimum_soc", "maximum_soc", "irr_steps", "demand_unmet_steps", "qualified"):
            result[f"{name}_{key}"] = summary[key]
    return result


def evaluate_joint(agent: SAC, cycles: Sequence[CycleData], seed: int, episode: int,
                   global_step: int, output: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """四训练工况联合选模；保存并恢复全部训练RNG，外部测试不参与。"""
    selection_cycles = {c.spec.name: c for c in cycles if c.spec.name in SELECTION_CYCLE_WEIGHTS}
    if set(selection_cycles) != set(SELECTION_CYCLE_WEIGHTS):
        raise ValueError("联合选模需要完整的WLTC/CITY/MOUNTAIN/HIGHWAY。")
    saved_rng = rng_state()
    try:
        summaries = {name: evaluate(agent, selection_cycles[name], seed, episode, output / name,
                     phase="stage_b_joint_selection") for name in SELECTION_CYCLE_WEIGHTS}
    finally:
        restore_rng(saved_rng)
    joint = joint_selection_summary(summaries, seed, episode, global_step)
    write_json(output / "joint_summary.json", joint)
    write_csv(output / "joint_summary.csv", [joint])
    return joint, summaries


def write_candidate_logs(seed_dir: Path, stage_a_candidates: Sequence[Dict[str, Any]],
                         candidates: Sequence[Dict[str, Any]]) -> None:
    rows = [{"stage": "stage_a", "global_step": c.get("global_step"),
             "checkpoint_path": c["checkpoint_path"], **c["summary"]} for c in stage_a_candidates]
    rows.extend({"stage": "stage_b", "checkpoint_path": c["checkpoint_path"], **c["summary"]}
                for c in candidates)
    write_csv(seed_dir / "checkpoint_evaluations.csv", rows)
    individual = []
    for c in candidates:
        for name, summary in c["cycle_summaries"].items():
            individual.append({**summary, "global_step": c["global_step"],
                "checkpoint_path": c["checkpoint_path"],
                "joint_corrected_fuel_l_per_100km": c["summary"]["joint_corrected_fuel_l_per_100km"],
                "joint_qualified": c["summary"]["qualified"]})
    write_csv(seed_dir / "joint_selection_by_cycle.csv", individual)



if __name__ == "__main__":
    main()
