# Raw data

## Charging stations (versioned in this repository)

`charging_stations/<city>_stations.json` holds the EV charging stations of Amsterdam, Barcelona,
Berlin, Ghent and Lisbon: the result of one OpenStreetMap Overpass query per city
(`amenity=charging_station` within the radius around the centre given in each file), retrieved on
the date recorded in the file. They are what the pipeline reads, and they are committed so that a
clone reproduces the published numbers exactly rather than whatever OpenStreetMap returns today.

OpenStreetMap data are © OpenStreetMap contributors, available under the Open Database License
(ODbL 1.0).

## Hospitals (versioned in this repository)

`hospitals/<city>_hospitals_raw.json` holds the OpenStreetMap features tagged `amenity=hospital`
within the same radius and around the same centre as the stations of each city (one Overpass query
per city, retrieved on the date recorded in the file). The files are byte-identical to those of the
companion routing study (digests in `SHARED_ARTIFACTS.md`). `pipeline/04b_hospital_scenario.py`
uses the hospitals tagged `emergency=yes` as the goals of the hospital scenario. ODbL 1.0, as above.

No other raw data are needed: the cruise power and the pack energy come from
`data/processed/battery/esc_params.json` (see `SHARED_ARTIFACTS.md`).
