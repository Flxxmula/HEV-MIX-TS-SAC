# Fixed protocol

This file describes the implementation settings supplied with this repository.

| Setting | Value |
|---|---|
| Plant | Prius Gen3 P410 quasi-static power-split model |
| State | Current speed, wheel power request, SOC |
| Action | Original normalized engine speed and torque/on-off requests |
| Initial SOC | 0.60 for every cycle |
| SOC reference and penalty-free interval | 0.60; [0.58, 0.62] |
| Fuel, SOC, Irr reward coefficients | 1, 128, 40 |
| Stage I reward | Irr penalty only |
| Stage II reward | Fuel mass in g/step + SOC penalty + Irr penalty |
| Terminal SOC reward | No additional terminal penalty |
| Engine action deadband | 0.10 |
| Replay | Uniform, capacity 100000 in both stages |
| Batch size | 256 |
| Initial uniform random exploration | 5000 steps |
| Actor/critic hidden layers | 256, 256; ReLU |
| Learning rates | 3e-4 for actor, critics, and temperature |
| Discount and target update | gamma 0.99; tau 0.005 |
| Initial temperature and target entropy | 0.20; -2 |
| Seeds | 0, 1, 2, 3, 4 |
| Interaction budget | 540000 per seed, including Stage I and calibration |
| Stage I checks | Every five WLTC episodes from episode 15 |
| Stage I transition | Three consecutive zero-Irr checks; maximum 45 episodes |
| Critic calibration | First two Stage II WLTC episodes |
| Mixed step shares | WLTC/CITY/MOUNTAIN/HIGHWAY = 0.40/0.40/0.10/0.10 |
| Stage II checkpoint evaluation | Every 9000 global environment steps, and at budget end |
| Joint selection weights | 0.25 for each training cycle |
| Qualified-candidate condition | Zero Irr, zero unmet, full-trajectory SOC in [0.50,0.70] for every training cycle |
| Fuel density | 0.745 kg/L |
| Stored-energy fuel correction | 0.40 L/kWh, using the plant's OCV integral |
| Additional payload, road grade, auxiliary electric load | Zero |
| Continuous WLTC check | Three consecutive cycles; diagnostic only |

Corrected fuel consumption is used for checkpoint selection and reporting. It does not replace fuel mass in the training reward. The reward SOC interval and the selection SOC band serve different purposes. External test results never select checkpoints.
