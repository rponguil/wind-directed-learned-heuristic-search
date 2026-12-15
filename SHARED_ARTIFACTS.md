# Shared artefacts

A file used by more than one study exists in more than one repository and can drift. This file records the digest of each shared artefact so that drift is detectable.

| Artefact | Role here | SHA-256 |
|---|---|---|
| `data/processed/battery/esc_params.json` | consumed by this repository (produced by the companion battery study) | `8942841dad4ff86047be86ed6213f2bf1d2de3d4384fdc2acd712928266e97f6` |
| `data/raw/hospitals/amsterdam_hospitals_raw.json` | hospital goals of the hospital scenario (same file as the companion routing study) | `a428af0f74d129420376cad06ffdd4bcce35f304e744ded7318e02781bd387f5` |
| `data/raw/hospitals/barcelona_hospitals_raw.json` | hospital goals of the hospital scenario (same file as the companion routing study) | `7237de4e63bf5fa3e1854323b42d3a6466a34062c9998fbf111065cbee5c6a48` |
| `data/raw/hospitals/berlin_hospitals_raw.json` | hospital goals of the hospital scenario (same file as the companion routing study) | `27cab139fae88b22922a9430d8f360ce25d51b0e2a8a42c979c90a9b1ef81e8e` |
| `data/raw/hospitals/ghent_hospitals_raw.json` | hospital goals of the hospital scenario (same file as the companion routing study) | `70014808c14f208dbe7c8b9e1fb823d4691d2755e19e9b039e3c50fdb0707705` |
| `data/raw/hospitals/lisbon_hospitals_raw.json` | hospital goals of the hospital scenario (same file as the companion routing study) | `60f5a81145aa05191df4a29cce5044b1af05d8de17ea11ea0c3ee3a19f4812a0` |

To check a copy:

```bash
sha256sum data/processed/battery/esc_params.json
sha256sum data/raw/hospitals/*.json
```

A copy with a different digest holds different battery parameters from the ones used for the results in this repository. `pipeline/common.py` checks this digest before running.

## What the parameters contain

Cell parameters identified from CMU eVTOL cell VAH27 (capacity, `R0`, `R1`, `tau1`, OCV anchors and their PCHIP interpolation) and the pack scaling for the DJI TB60 configuration: 12 cells in series and two packs in parallel, represented by `N_P = 4` capacity-equivalent branches of the modelled cell. Resulting pack values: `R0 + R1` = 109.0 mOhm, `V_nom` = 44.86 V, energy 532.5 Wh. The file also carries the cruise power derived from the DJI M300 RTK flight telemetry (`multirotor.P_cruise_used_W`).
