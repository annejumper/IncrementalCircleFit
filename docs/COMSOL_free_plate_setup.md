# COMSOL setup: free square plate on two kinds of soft supports

**For:** a Claude assistant helping the user build this COMSOL model. Walk the user through it step by step in the COMSOL GUI. Ask the open questions in section 2 before building the support models.

## 1. Goal and context

The user measured the vibration modes of a thin aluminium plate by roving-hammer impact testing. Their circle-fitting tool extracted natural frequencies and mode shapes. They now want COMSOL eigenfrequency models of the plate in two "free" test conditions, to see how much each support setup shifts the modes away from a truly free plate:

- **Condition A, screws:** the plate rests on small screws near its four corners.
- **Condition B, rubber bands:** the plate hangs from two rubber bands, each stretched around one of two edges.

Build it in three stages:
1. A **fully free** baseline model.
2. A copy with the **screw supports** added.
3. A copy with the **rubber-band supports** added.

The support stiffnesses aren't known. Don't try to guess one value: make each a parameter and **sweep it** over a wide range, then compare the sweep with the measurements. The aim is to learn which modes the supports affect and by how much.

## 2. What is known, and what to ask first

**Plate:**
- 150 × 150 mm, measured thickness **0.77 mm**. The thickness is not perfectly uniform all around; ask for the spread if it matters (section 6).
- Material believed to be aluminium: E = 69 GPa, ν = 0.33, ρ = 2700 kg/m³.

**Check the material.** The user weighed the plate at about **31 g**. An aluminium plate this size at 0.77 mm should weigh **46.8 g**. 31 g implies about 1.79 g/cm³, which is close to magnesium (AZ31: E ≈ 45 GPa, ρ ≈ 1770 kg/m³, ν ≈ 0.35). Ask the user to re-weigh on a reliable scale before trusting either value.

The frequencies can't settle this, because aluminium and magnesium have almost the same E/ρ: magnesium at 0.77 mm gives 110.1, 161.0, 207.3, 287.1 Hz against aluminium's 111.1, 162.2, 205.5, 288.7. The density does matter for the support models, though, because the support modes depend on the plate's mass. Use aluminium unless the weight is confirmed.

**Accelerometer:** about 0.6 g, stuck to the underside. Ask where it is on the plate (x, y). Its mass is small but can be added as a point mass.

**Ask before building the support models:**
1. **Screws:** where exactly are they (distance from each corner edge), how many, and what are their tips like (pointed or rounded)? Is the plate just resting on them under gravity, or fixed?
2. **Rubber bands:** which two edges, opposite (most likely) or adjacent? Where does each band touch the plate: a line across the plate how far from the edge, or wrapped right around the edge? How is the plate hung: horizontal or vertical, and how long are the bands? About how much does one band weigh?
3. **Data:** which measured dataset belongs to which condition? Demo_09 (frequencies in section 7) is believed to be the rubber-band test. Is there a screw-test dataset?

Coordinates used below: the plate occupies −75 ≤ x, y ≤ 75 mm, origin at the centre, z normal to the plate.

## 3. Stage 1: fully free baseline

1. **Model Wizard:** 3D. Physics: *Structural Mechanics → Shell*. Study: *Eigenfrequency*.
   - Shell suits a 0.77 mm plate. A *Solid Mechanics* model also works, with quadratic elements and at least 2 elements through the thickness, but it's slower.
2. **Parameters** (Global Definitions):
   - `L = 150[mm]`, `W = 150[mm]`, `h = 0.77[mm]`
   - `E0 = 69[GPa]`, `nu0 = 0.33`, `rho0 = 2700[kg/m^3]`
3. **Geometry:** a Work Plane (xy, z = 0) containing a square of side L, centred on the origin. Then *Convert to 3D*, or use the work plane directly as the shell surface.
4. **Material:** a blank material with E0, nu0 and rho0. Don't rely on a library "aluminium", whose properties may differ slightly.
5. **Shell → Thickness and Offset:** thickness `h`, no offset.
6. **Constraints:** none. Leave all edges free.
7. **Mesh:** Mapped (quadrilateral) on the surface, maximum element size about 3 mm, quadratic shape functions (the default).
   - Check convergence: re-run with 1.5 mm. The first 20 non-zero frequencies should change by under 0.1%.
8. **Study → Eigenfrequency:**
   - Desired number of eigenfrequencies: 30.
   - **Search for eigenfrequencies around: 100 Hz.** A free body has **six rigid-body modes at about 0 Hz** (3 translations, 3 rotations). Searching around 100 Hz keeps the solver well-conditioned. Ignore any result below about 1 Hz.
9. **Check the results against these targets.** They come from the user's own Rayleigh–Ritz plate solver, which reproduces Leissa's published free square-plate values:

   | Mode | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
   |---|---|---|---|---|---|---|---|---|---|---|
   | Hz | 111.1 | 162.2 | 205.5 | 288.7 | 288.7 | 513.2 | 513.2 | 529.1 | 574.5 | 648.3 |

   Modes 11–20: 878.4, 878.4, 980.8, 1031.4, 1101.4, 1101.4, 1274.6, 1347.5, 1411.6, 1665.7 Hz.

   Equal pairs such as 288.7/288.7 are expected for a perfectly square plate: they're the same shape rotated 90°. Agreement within about 0.5% means the baseline is right. Don't add supports until it agrees.

10. **Save mode-shape plots** of the first ~12 modes (*Shell → Displacement*, the z component), so they can be compared with the measured shapes.

**Optional:** add the accelerometer as a *Point Mass* of 0.6 g at its location (add a point to the geometry there). It should shift the modes by well under 1%. Confirm that, then move on.

## 4. Stage 2: resting on screws near the corners (Condition A)

**Why this can matter a lot:** in a free square plate's low modes, the corners move the most. A screw tip under the plate's weight is also quite stiff. A rough Hertz-contact estimate (steel tip of about 0.5 mm radius, about 0.13 N per corner) gives roughly **10⁵ N/m**, far stiffer than the plate is locally near a corner. While contact holds, the corners behave almost as if pinned vertically, which can raise the low modes substantially.

**Steps:**
1. Duplicate the baseline model or component.
2. **Geometry:** add points at the screw locations (*Point* features in the work plane, at the positions the user gives), so the mesh has nodes there.
3. **Shell → Spring Foundation** on those points:
   - z direction only, stiffness `k_screw`.
   - Leave x and y free, or very soft; friction is not being modelled.
4. **Parameter** `k_screw = 1e5[N/m]`, then a **Parametric Sweep**: `10^range(2,0.5,7)` N/m.
   - Plot the first ~12 frequencies against log10(k_screw).
   - Add a final case with the points **pinned** in z (a *Prescribed Displacement* w = 0), to see the stiff limit.
5. **Expect:**
   - At low stiffness, three "support modes" appear (the plate bouncing and rocking on the screws) and the bending modes are unchanged.
   - As stiffness rises, the support modes climb into the bending range and the low bending modes shift. See which modes move and by how much.

**Caveat to tell the user:** the plate simply rests on the screws, so the contact is one-sided. If a hammer hit accelerates a corner by more than 1 g, that corner lifts off and chatters. That is nonlinear, and no linear eigenfrequency model captures it. Odd or hit-to-hit-varying low modes in the screw test are a sign of this.

## 5. Stage 3: hung on two rubber bands (Condition B)

1. Duplicate the baseline.
2. **Geometry:** add the lines where the bands touch the plate, using the positions the user gives.
   - For example, two lines parallel to the supported edges, a few mm in from each.
   - If a band wraps around the edge, use the plate edge itself.
3. **Shell → Spring Foundation** on those lines (or edges):
   - z direction, stiffness per unit length `k_band` (N/m per metre of line).
   - If the plate hangs **vertically**, the bands mainly resist in-plane motion instead; ask the user, and put the spring in the in-plane direction that matches.
4. **Added Mass** on the same lines: the band's mass per unit length.
   - Each band is about 0.5–1 g; ask the user to weigh one.
   - Only the part of the band in contact with the plate moves with it, so this mass is an upper bound.
5. **Parameter** `k_band`, with a Parametric Sweep `10^range(1,0.5,5)` N/m per m.
6. **Reference behaviour** from the user's plate solver, for springs along two opposite edges of the 0.77 mm aluminium plate:

   | Springs (N/m per m) | Support modes (Hz) | Bending modes 1–5 (Hz) |
   |---|---|---|
   | 0 (free) | none | 111.1, 162.2, 205.5, 288.7, 288.7 |
   | 300 | 7.0, 7.0, 12.1 | 111.7, 162.6, 205.8, 288.9, 289.0 |
   | 3,000 | 21.4, 21.8, 38.1 | 117.0, 166.0, 208.6, 290.9, 291.9 |
   | 10,000 | 36.5, 38.8, 68.8 | 129.3, 174.2, 216.2, 295.8, 299.3 |
   | 30,000 | 53.7, 62.4, 115.8 | 157.8, 191.0, 240.9, 309.2, 319.9 |

   COMSOL with springs along the whole edges should land close to these. Real bands touch only along short lines or at points. For the same support-mode frequencies, they stiffen the bending modes **less** than the whole-edge springs in this table.

7. **Compare with the measurements:** the measured rubber-band test (Demo_09) shows **four low peaks at 27.1, 33.1, 43.5 and 53.9 Hz**. These are almost certainly support modes, i.e. bouncing, rocking or swinging on the bands. Find the `k_band` at which COMSOL's support modes land there, then report how much the bending modes moved at that stiffness. A fourth support peak, beyond the model's three, could be a pendulum swing or a resonance of the bands themselves.

## 6. Optional: thickness variation

If the user gives thickness readings on a grid (5 × 5 is plenty):
1. Create an *Interpolation* function `h_map(x, y)`.
2. Use it as the shell thickness.
3. Compare with the uniform 0.77 mm model.

Uneven thickness shifts modes by different amounts, and splits the equal-frequency pairs into two close peaks; the measurements show such splits (e.g. 1363.7 and 1417.2 Hz).

## 7. Measured frequencies to compare against (Demo_09, believed to be the rubber-band test)

Peaks from the rms FRF over 49 points, on a central 7 × 7 grid at 15 mm spacing (the edges were too obstructed to test), with 0.2 Hz bins:
- **27.1, 33.1, 43.5, 53.9 Hz:** support modes.
- **119.2 Hz:** very weak; likely bending mode 1. Its nodal lines run through the centre, where the test points and accelerometer are.
- **Higher:** 151.3, 236.7, 292.4, 524.2, 664.7, 888.2, 976.4, 1098.4, 1363.7, 1417.2, 1700.8, 1828.9, 2016.2, 2367.3, 2497.6, 2847.1 Hz.

What's known so far from the user's analytical tool:
- With 0.77 mm and textbook aluminium, the measured modes **above about 290 Hz match the free-plate model within about 1% rms**, with no fitting.
- **The three lowest bending modes (119, 151, 237 Hz) do not fit any single setting.** The supports, uneven thickness, or a slight bend in the plate are the suspected causes. Stage 3 is meant to test the support explanation.
- About two-thirds of the recordings clipped the accelerometer (161 of 245), so peak **heights** in this dataset are unreliable. The frequencies are less affected.

## 8. What to hand back to the user

For each stage:
- A table of the first ~20 non-zero eigenfrequencies.
- For stages 2 and 3, the sweep plot of frequency against support stiffness.
- Mode-shape images of the first ~12 modes, labelled, for matching against the measured shapes.

Then a short summary:
- Which modes the supports affect.
- What support stiffness, if any, explains the measured low peaks.
- Whether that stiffness also explains the 119/151/237 Hz modes, or something else is needed (thickness map, curvature).
