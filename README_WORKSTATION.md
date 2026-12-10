# BORAT | Electrochemical Workstation

**Version:** prototype software overlay for theertha9/EL_BORAT. Python 3.10+ (3.10 or 3.11 recommended for the instrument library). The physical circuit is NOT validated. Do not use unattended. No CHI software, pH sensor, or DB9 is needed.

## 1. Install into your existing GitHub repository (Windows PowerShell)

If already cloned, skip the clone command and enter the existing repository. Keep your existing files and raw data. Extract this ZIP, then copy its *contents* (not the enclosing directory) into the repository root. The only files here are new overlay files; existing legacy modules and sample_dataset.txt stay untouched. If you already made a dashboard.py, back it up first.

```powershell
git clone https://github.com/theertha9/EL_BORAT.git
cd EL_BORAT
git switch -c feature/borat-workstation
# Copy the extracted contents into this directory now.
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-workstation.txt
python -m unittest discover -s tests -v
python dashboard.py
```

If PowerShell blocks activation: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` then activate again. If Python 3.10 is not installed, install it from python.org, or use `py -3.11`. Install the correct ExpEYES USB driver as described in the manufacturer documentation. Close the stock ExpEYES GUI before connecting in this app. The app opens the instrument only for hardware actions, then closes it; connection check does not guarantee the custom circuit works.

Standalone: the same commands work inside the extracted directory, without cloning. A snapshot of the repository's configuration is provided for this case. No repository clone was possible in the build environment; the public source files were inspected via the web. This is an additive implementation, not an untested rewrite of legacy modules. **Do not use the old `run_pipeline.py` live path for this wiring.** The new `dashboard.py` and `run_workstation.py` use a separate, coherent implementation.

## 2. Choose a source before starting

- **Repository sample:** reads the actual root `sample_dataset.txt`, or the bundled configuration snapshot if missing. That file contains settings, not measured CV rows. The existing repo's seeded two-peak synthetic signal model is independently implemented here, using its sweep parameters, shunt, peak positions/amplitudes, noise and capacitive background. A 0.1 cm² assumed sample area is exposed in the GUI because the original config has `None` and its generator refuses to run without a positive area. This area is NOT a real electrode measurement. The original model has a fixed 25 + 0.05 × repeat temperature, not sensor data. It is not an ascorbic acid measurement. Sample settings take precedence over live sweep settings, except repeat count, sample area and analysis controls. Default sample repeats are loaded from the repo. The original generator supports one cycle per trace; this implementation rejects other sample cycle counts rather than ignoring them.
- **Live experiment:** uses two TL072 DIP-8 ICs (TL072 is dual, TL074 is quad), ExpEYES-17 and SEN temperature monitoring. Requires calibration and physical checks below. Default parameters are tentative; choose a narrower range after checking the blank. A3 CE-monitor divider is mandatory for this implementation.
- **Import CSV:** choose a file from a previous run. Required columns `v_meas_v` and either `current_a` or `current_ua`; supported aliases `Potential/V`, `Current/A`, `Potential (V)`, `Current (A)`, `Current (uA)`. Optional `t_rel_s` (strictly increasing), `v_cmd_v`, `cycle`, `branch`, `temp_c`, `temp_timestamp_s`. If branches are absent they are inferred from command or measured potential and can be unreliable. The raw file is copied byte-for-byte; metadata is preserved if available; provenance is not independently verified. Do not analyze ambiguous current units.

Offline CLI (no device):
```powershell
python run_workstation.py --sample --repeats 3
python run_workstation.py --import-csv "C:\path\to\raw.csv"
```

## 3. Hardware: authoritative connection table for the proposed circuit

See HARDWARE_GUIDE.md. Use an isolated/current-limited regulated ±9 V supply, physical CE switch, multimeter and oscilloscope. Keep the chemical cell disconnected during assembly and dummy calibration. Both ±9 V rails power both TL072 chips. Supply midpoint is the sole circuit reference tied to ExpEYES GND. Never connect a rail to GND or A3. Do not wire the working electrode directly to ground. PV1 drives the control input, not the cell directly. Check the actual TL072 datasheet for your manufacturer and package. Prototype circuit compensation has not been validated; a 100 pF TIA capacitor is only a starting point, not a guarantee of loop stability. The op amps may saturate or oscillate and the software is not a safety interlock.

Temperature: wire an electrically insulated 10 kΩ NTC between SEN and GND. Verify resistance and temperature with a reference thermometer (prefer two or more points over the intended range). The software assumes B3950 initially and lets you enter actual R25, Beta and additive correction. No ADS1115 in this release; PV1 is needed for control. If your immersion probe uses an exposed metal sheath, verify electrical isolation and chemical compatibility before use. Keep NTC leads short and away from high impedance RE wiring.

## 4. Live operating procedure

1. Connect USB, power the circuit, open the physical CE disconnect switch. Verify all rails, output ranges, wiring, no shorts. Select **Live experiment**. Click **Check USB / A1 / A2 / A3**; inspect the audit log. No PV1 command is issued by the app for this check (the device library may initialize outputs).
2. Disconnect the real cell. Attach dummy: CE → 1 kΩ → RE node → 10 kΩ → WE. This is in addition to the driver's 1 kΩ series resistor. Verify A3 divider and dummy resistances with DMM. Set actual Rf and dummy resistor values. Close CE switch only for the dummy test. Optional manual **PV1 pulse/test** limited to ±0.2 V, returns to 0 V in finally. It is a dummy-only test. Open CE switch afterwards.
3. Confirm the dummy checkbox and click **Run dummy-cell calibration**. The routine applies −0.2, 0 and +0.2 V *electrode* potentials (opposite PV1 sign), verifies reference tracking, current polarity and gain, CE monitor response, zero offset and SEN resistance. The expected current is E/10 kΩ, ±20 µA at ±0.2 V; the nominal tolerance is 15% or 5 µA, whichever is larger. This is a coarse functional check, not a precision calibration. At 1 kΩ feedback gain, the small A2 signal may require a more sensitive input range; if failure, diagnose rather than disable checks. Confirm actual current gain with a calibrated DMM / independent source. Offset is measured at zero in dummy and saved in live metadata. Calibration expires after one hour and is invalidated by changes to hardware settings; changing wiring/device/power also requires a new calibration manually. Device version comparison is not a unique serial identity.
4. Open CE switch. With a scope, check WE virtual-ground accuracy, TIA output and CE output for saturation and oscillations, including representative RC dummy loads across the intended window. Confirm NTC calibration and A3 actual attenuation. Check the circuit against a known electrochemical standard if possible. Do not proceed if unstable. Check the dashboard physical validation checkbox only after these checks.
5. Prepare a blank (KCl + distilled water) first, label analyte as `Blank`, concentration 0; select narrow sweep verified with the blank. For ascorbic acid, start with 5 mM if possible, then 50 mM; 0.1 M KCl, distilled water. In 100 mL final volume, 0.05 M ascorbic acid = 0.8806 g; 0.1 M KCl = 0.7455 g. Prepare fresh, record actual amounts, electrode area and geometry. KCl does not buffer pH; changes in pH and calomel reference potential can confound thermal comparisons. Use a controlled bath to set temperature, stationary solution during scan, fresh comparable samples. Handle mercury-containing calomel under lab supervision and dispose properly.
6. Open CE switch while replacing dummy with cell. Connect WE/RE/CE, insert isolated temperature probe, select parameters, use Preview to see actual PV1 commands. Close CE switch just before starting only after checking the cell is connected, and remain ready to open it. Start. The dashboard plots sequential A1/A2/A3 readings, not truly simultaneous samples; the nominal step uses absolute deadlines. Default 20 mV/s, 10 mV steps, 0.5 s/step, 80 s per nominal cycle plus initial hold and last measurement. Remainder intervals can be shorter when not an integer number of steps; choose sweep legs divisible by step. Benchmark hardware speed; auto-ranging reads may overrun deadlines. Stop on faults. If PC or USB fails, open CE physically. Returning PV1 to 0 is not disconnection.
7. On completion, stop or fault, physically open CE and switch off supply as appropriate. The program attempts to set PV1 to zero. Incomplete data are retained; review metadata. Do not assume output is zero if USB reset fails. For repeats, the app runs automatically under same settings; physically supervise and consider fresh solution/clean electrode between independent experiments (use separate runs if needed).
8. Read the Results tab and **Open detailed report**. The report opens as local HTML, with embedded links to plots/data. In the browser use Ctrl+P → Save as PDF for a printable version; keep the full results folder for images/links. Reports do not claim clinical validation or deduce unverified concentration from a single curve.

## 5. Controls and outputs

The dashboard includes source selection, device check, manual dummy PV1 pulse, calibration, start/stop, start/vertex/end potentials, scan rate, step, cycles/repeats, timing and averaging, gain, current/tracking/CE limits, NTC settings, chemistry, electrode area, filter window, peak prominence and notes. Scroll the left sidebar for all controls. Settings apply only as relevant to source; offline model settings come from the repository. Graphs: raw/filtered CV, potential sweep, current vs time, and temperature vs time. Analysis preserves acquisition order (does not sort by potential), smooths per branch, checks peak shifts and current changes, reports candidates not proven reactions, estimates removed-content RMS, net charge and repeatability where applicable. No invented reduction peaks or measured SNR. Reports include objective, method, plots, peak tables, settings, findings, limitations, possible applications and suggested validation.

Outputs are unique folders under `data/workstation/` (or `$env:DATA_DIR` override). Every repeat contains `raw.csv`, `metadata.json`, `processed.csv`, `metrics.json`, `graphs.png`; live also has `individual_samples.csv`. Failed runs may not have processed outputs. `report.html` is at the session root. All raw records stay untouched after creation. The output folders may contain sensitive lab notes; do not commit them unless appropriate.

## 6. Contribute

```powershell
git add dashboard.py run_workstation.py borat_workstation tests/test_workstation.py requirements-workstation.txt README_WORKSTATION.md HARDWARE_GUIDE.md launch_workstation.ps1
git commit -m "Add integrated TL072 CV workstation and report workflow"
git push -u origin feature/borat-workstation
```
Open a pull request. The old pipeline remains available for legacy simulation only until deliberately migrated.

## 7. Validation and references

Offline tests cover repository sample reproduction, CSV import fidelity, NTC conversion, sweep generation, invalid timing, fake-device calibration/acquisition, cancellation and rejection of missing calibration. Fake-device tests are not instrument validation. No actual hardware, USB driver or physical stability tests were possible here. See the accompanying test log for exact results.

- Source: https://github.com/theertha9/EL_BORAT (main; public files reviewed)
- https://eyes17lib.readthedocs.io/en/latest/programming/analog/
- https://eyes17lib.readthedocs.io/en/latest/programming/analogout/
- https://eyes17lib.readthedocs.io/en/latest/programming/meters/
- https://www.ti.com/product/TL072
