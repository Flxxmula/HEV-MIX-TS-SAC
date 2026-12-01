# Driving-cycle data

The files in this directory are the complete inputs required by `train_mix_ts_sac.py`. Speed units below describe the stored files; the simulation uses m/s and a 1 s control interval.

| Cycle | File | Stored speed unit | Duration (s) | Distance (km, rounded) | Role |
|---|---|---|---:|---:|---|
| WLTC | `WLTC.xlsx` | km/h | 1800 | 23.262 | Stage I, calibration, mixed training, selection |
| CITY | `city_1s.xlsx` | km/h | 750 | 8.437 | Mixed training and selection |
| MOUNTAIN | `mountain_1s.xlsx` | km/h | 1043 | 13.336 | Mixed training and selection |
| HIGHWAY | `HIGHWAY_372_1407_1s.csv` | km/h | 1035 | 34.763 | Mixed training and selection |
| NEDC | `NEDC.xlsx` | km/h | 1180 | 11.028 | External test only |
| UDDS | `udds.txt` | mph | 1369 | 11.990 | External test only |
| HWFET | `hwfet.txt` | mph | 765 | 16.507 | External test only |
| US06 | `us06.txt` | mph | 600 | 12.888 | External test only |

The Excel files and HIGHWAY CSV use columns 1 and 2 for time and speed, with a header row. HIGHWAY uses the column names `time_s` and `speed_kmh`. The EPA-format text files retain their two original introductory/header lines and tab-separated time/speed data.

The standard cycles were supplied in the formats above. CITY, MOUNTAIN, and HIGHWAY are author-provided measured speed profiles already processed to 1 s. HIGHWAY is the confirmed 372–1407 s segment, shifted to `0..1035 s`; this package copies the supplied CSV without cropping or modifying it. MOUNTAIN denotes the measured speed profile's dynamic characteristics; the vehicle model does not add road grade.

Preprocessing in the loader shifts the first time to zero, converts km/h by division by 3.6 and mph by multiplication by 0.44704, linearly interpolates public data to the 1 s grid when required, and sets negative interpolated speeds to zero. Measured 1 s files are validated and retain their samples. Acceleration is the difference of neighboring speeds divided by 1 s. Distance uses interval-average speed. No extra smoothing is applied.

`dataset_manifest.json` contains per-file SHA-256 hashes, processed time/speed trajectory hashes, durations, point counts, and distances. Dataset bytes are preserved by `.gitattributes` when Git checks out this repository.
