---
title: Generative Diffusion Model for 3D Low-Altitude Wind Field Downscaling
name: Tang Ziqing
student_id: 522025380027
major: Atmospheric Science
mentor: Prof. Wang Yuting
institute: Nanjing-Helsinki Institute in Atmospheric and Earth System Sciences, Nanjing University
date: November 2026
---

# 1. Proposed Title and Abstract

**Proposed title:** Generative Diffusion Model for 3D Low-Altitude Wind Field Downscaling

## Abstract

The low-altitude economy—unmanned logistics, urban air mobility, inspection, and emergency response—operates mainly below 1 km above ground level (AGL), where wind shear, gusts, and turbulence affect safety and route planning. Operational services need three-dimensional (3D) wind at kilometer horizontal resolution and minute-scale update, but neither global nor regional models provide it at an affordable cost. A 1-km WRF simulation costs two to three orders of magnitude more than its 9-km driver, and the machine-learning (ML) downscaling studies reviewed here range from 10-m wind to pressure-level and 3D fields; in these studies, the choice of where the accuracy loss is evaluated—on native model levels or on AGL delivery levels—is usually implicit rather than tested.

This thesis develops a generative diffusion framework that downscales 9-km WRF fields to 1-km 3D wind on the native Arakawa C grid and delivers 11 AGL levels from 10 to 1000 m. It combines a residual stochastic-interpolant diffusion model with a 79.26M-parameter U-Net, a differentiable AGL layer for dual-space supervision, and a compressible divergence constraint on the native staggered grid. Preliminary work identifies a compact variable set, selects pure L1, and shows that dual-space supervision reduces AGL vector RMSE by 9.2% in the primary seed (seed-dependent) and shear RMSE by 20.5% (consistent across seeds); a deterministic 79.26M U-Net reaches 0.8277 m s⁻¹ (−12.1% against the ensemble baseline), while regression-plus-EDM gives the best CRPS (0.3384). The remaining work quantifies skill across 27→1 and 3→1 gaps, extends output to 10 minutes, and anchors the model against soundings and surface stations.

**Keywords:** low-altitude wind; 3D downscaling; diffusion model; WRF; dual-space supervision; above ground level; Shenzhen

# 2. Proposed Scientific Problem and Significance

## 2.1 The operational gap

Low-altitude operations share a dependence on wind in the first kilometer. Unmanned aircraft are sensitive to gusts and vertical shear during climb and descent; urban air mobility needs route-level wind in street canopies and above rooftops; inspection and emergency missions need wind shifts in complex terrain and coastal zones. The most restrictive layer is the lowest few hundred meters, where take-off, landing, and safety margins are concentrated. A useful product must be 3D, resolve the 1-km scale of terrain and coastline, and update at minute scale rather than the hourly cadence of global analyses.

Global reanalyses provide about 25-km fields hourly; regional models provide 1–3 km fields at hourly cadence and a cost that rules out routine high-resolution ensembles (Bauer et al., 2015). The gap is largest near the surface, where the lowest model level is far above a drone, and in the vertical, where a single 10-m value cannot describe shear during a climb.

## 2.2 Why existing approaches are not sufficient

Dynamical downscaling nests a regional model in a coarse analysis and simulates the response to terrain, land–water contrast, and urban surfaces. It is physically defensible but costs two to three orders of magnitude more than its 9-km driver, requires case-by-case configuration, and drifts unless reinitialized—suitable for case studies and training data, not a 10-minute city-scale update.

In the studies reviewed in Section 3, three limitations recur. First, targets range from 10-m wind to pressure levels and 3D fields, but the target space is usually an implementation detail, and none provides a controlled comparison of native versus AGL supervision. Second, physical consistency is usually imposed after training or evaluated qualitatively. Third, the studies differ in target, region, and forcing, so reported gains are not directly comparable and do not isolate the supervision choice.

## 2.3 The scientific problem

The thesis is organized around one question: **how should a generative model be designed so that its 3D wind is accurate on the native grid, consistent with the model's physics, and skillful on the AGL levels used by low-altitude operations?** The question has four dimensions: where the accuracy is measured (native levels or the AGL delivery grid); whether mass continuity can be enforced on the native staggered grid in physical units; how skill degrades as the coarse–fine gap widens; and whether the generative ensemble is calibrated. Section 4.3 turns these dimensions into the four key scientific problems K1–K4, with the comparison design for each.

## 2.4 Significance and scope

The methodological significance is threefold: it treats the supervision space as an explicit design variable; it develops a discrete compressible divergence constraint on the native C grid; and it quantifies how skill degrades as the resolution gap increases. Practically, a 1-km, 10-minute, 3D wind product at a fraction of the cost of a nested simulation would support route planning, fleet management, and risk assessment. The study focuses on July 2020 over Shenzhen, with one WRF configuration (MYJ), the 9→1 pair for method development, and 27→1/3→1 for cross-resolution analysis; the vertical target is 23 native levels and 11 AGL levels, and evaluation combines 1-km WRF truth with two Hong Kong surface stations and one IGRA sounding.

# 3. Current Status of International and Domestic Studies

## 3.1 Dynamical and statistical downscaling

Dynamical downscaling remains the reference. WRF (Skamarock et al., 2019) is nested in ERA5 (Hersbach et al., 2020), and the response to terrain, land–water contrast, and urban morphology is simulated explicitly. At 1 km it begins to resolve sea-breeze fronts, valley flows, and urban circulations, but cost, configuration dependence, and drift limit routine use. Data-driven global models (Pathak et al., 2022; Bi et al., 2023; Lam et al., 2023) do not provide 1-km 3D wind, and the reviewed studies do not share a benchmark comparable to WeatherBench 2 (Rasp et al., 2024) for 3D low-altitude downscaling.

## 3.2 Discriminative deep learning

The first generation of deep-learning downscaling borrowed from image super-resolution: SRCNN, SRResNet, U-Net (Ronneberger et al., 2015), Uformer (Wang et al., 2022), and SwinIR (Liang et al., 2021). Ericson et al. (2025) compared these families for 10-m wind from IFS 9 km to 1 km and found the best at 0.99 m s⁻¹ against 1.52 m s⁻¹ for linear interpolation. These models produce a conditional mean and are smooth by construction; extending them to 3D is not just adding channels, because the vertical coordinate has a non-uniform metric and the wind components are coupled by continuity.

## 3.3 Generative models: GANs and diffusion

GANs were the first generative approach. Stengel et al. (2020) used an adversarial loss for high-resolution wind and solar fields; Benton et al. (2025) produced a 24-year, 2-km, 5-minute wind dataset for Ukraine from ERA5 at 30 km; Dettling et al. (2025) mapped about 1-km mesoscale fields to 30-m turbulence over complex terrain; Kurihana et al. (2023) applied a physics-informed GAN to a 3D wind field with eight levels.

Diffusion models are now leading. DDPM (Ho et al., 2020) and score-based models (Song et al., 2021) reverse a noising process; EDM (Karras et al., 2022) provides preconditioning and sampling; stochastic interpolants (Albergo & Vanden-Eijnden, 2023) generalize to continuous-time interpolation. CorrDiff (Mardani et al., 2025) combined a deterministic U-Net with an EDM residual and downscaled ERA5 at 25 km to WRF at 2 km over Taiwan, improving CRPS, spectra, and frontal structure at about 12 steps, more than 20 times faster than a 928-core WRF simulation and about 1,300 times more energy-efficient. Sun et al. (2026) adapted it to China at 3 km and six pressure levels; regression remained better on point MAE, diffusion on CRPS and small-scale realism.

## 3.4 Three-dimensional, urban, and domestic work

The 3D studies reviewed here are recent. Kurihana et al. (2023) is the clearest precursor, though idealized and limited to eight levels. U3DWind (Zhou et al., 2026) provides a lattice-Boltzmann LES dataset for five Chinese megacities at 10-m spacing with 720 scenarios; reconstructing a full field from sparse sensors is isomorphic to downscaling, but the LES uses prescribed boundary conditions and does not represent synoptic-to-local coupling. Wu et al. (2025) pretrained SRGAN experts on one DNS and reconstructed turbulence in unseen flows, but assumes a stationary cascade rather than terrain forcing.

China has the need and the infrastructure: CMA-GFS at about 25 km, CMA-MESO at about 3 km, a dense surface network, and sparse vertical profiles. In the reviewed set, Sun et al. (2026) is the most relevant Chinese application and U3DWind the most relevant 3D dataset, but the latter is an LES benchmark, not a synoptic downscaling system. None of the studies reviewed here combines a WRF-native 3D target, an AGL delivery grid, a controlled comparison of supervision spaces, and a native-grid physical constraint in a single framework.

# 4. Specific Contents, Objectives and Key Scientific Problems

## 4.1 Overall objective

The objective is to develop and evaluate a generative diffusion method that produces 1-km 3D wind from 9-km WRF fields, delivers it on an AGL grid, and remains physically consistent and probabilistically calibrated. The Shenzhen case combines complex terrain, a rugged coastline, and a dense urban canopy. Accuracy, physical consistency, cross-resolution behavior, and calibration are evaluated together.

## 4.2 Research contents

**WP1. Data and evaluation.** Build the native-grid archive, define variables and normalization, implement the AGL operator, fix the split, and establish evaluation.

**WP2. Generative downscaling.** Compare direct and residual output, ablate inputs, select the loss, compare UNet, SwinIR, and EDM, introduce the differentiable AGL layer and dual-space loss, and implement the divergence constraint.

**WP3. Cross-resolution and temporal.** Quantify skill at 27 km and 3 km, test multi-scale joint training and a cascade, and extend to 10-minute output.

**WP4. Generalization and observations.** Test MYJ↔YSU and eta mismatch, validate against surface stations and the sounding, and analyze cases.

## 4.3 Key scientific problems

The four dimensions in Section 2.3 become the key problems below; each specifies the comparison and the criterion that make it testable.

**K1. How does supervision space change accuracy and physical structure?** Compare model-level, AGL-only, low-level weighting, and dual-space; report native and AGL accuracy. Success is at least 5% lower AGL RMSE with no more than 2% higher native-level RMSE.

**K2. Can a native-grid divergence constraint improve consistency without unacceptable accuracy loss, and does it act on bias or noise?** Success is lower P95 and exceedance with an RMSE cost below 0.10 m s⁻¹.

**K3. How does skill depend on the coarse–fine variance gap, and can the gap predict achievable skill?** The 27→9, 9→3, 3→1, and 27→1 pairs provide a controlled sequence. Success is that the gap fractions explain more of the variation in gain than the nominal ratio, and that 27→1 follows the gain bands.

**K4. How well calibrated is the ensemble, and where does it fail?** Compare CRPS, spread–skill, and rank histograms across SI, EDM, and SwinIR. Success is lower CRPS and better spread–skill, with RMSE no more than 10% above regression.

# 5. Proposed Research Plan and Feasibility

## 5.1 Technical route

The technical route has six stages. (1) Data: extract d04 and d02 on the native C grid, pair them hourly, and fix the split before model comparison. (2) Representation: place U, V, and W on a common 100 × 121 canvas, fold 23 mass levels and 24 W interfaces into channels, and build the regridding and AGL operators. (3) Model: train a residual stochastic-interpolant diffusion model with a U-Net. (4) Supervision: compute accuracy on native levels and, in the dual-space variant, on 11 AGL levels through a fixed differentiable layer; add the divergence penalty on the native grid. (5) Evaluation: score AGL vector wind, shear, spectra, and calibration against 1-km WRF truth. (6) Extension: run 27→1 and 3→1, extend to 10 minutes, and test MYJ↔YSU and eta transfer against observations.

## 5.2 Study area and data

The domain is Shenzhen and the Pearl River Delta, where the wind is shaped by a complex coastline, a mountain range to the east, a dense urban canopy, and the South China Sea monsoon. July 2020 contains southwesterly flow, sea-breeze circulations, convective outflows, and a strong-wind episode. WRF-ARW v4 uses four one-way nests at 27, 9, 3, and 1 km; the 1-km nest covers the Shenzhen–Hong Kong–Dongguan core. The vertical grid has 61 levels, with 20 below 1 km and 40 below 2 km; MYJ (Janjić, 1994; Mellor & Yamada, 1982) is used for development and YSU for transfer. The run produces 744 hourly coarse frames; d04 is saved every 10 minutes, giving 4,464 frames per scheme. The split is 528 training, 72 validation, and 144 test hours.

Table 1 lists the provenance of every input; the derived fields are documented below the table.

**Table 1. Provenance of the input variables.**

| Variable | Provenance | Construction and validation |
|---|---|---|
| Coarse U, V, W, θ, PH, surface fields | Provided (WRF d02 archive) | Extracted from wrfout on the native C grid; eta consistency checked to 2.9 × 10⁻⁸ |
| Fine U, V, W, U10, V10 | Provided (WRF d04 archive) | Extracted every 10 min on the native C grid; shapes checked against the WRF grid |
| Terrain height (HGT) | Provided (WRF static) | Used as the reference for z_agl and the AGL operator |
| Per-level z_agl | **Constructed** | PHB/g − HGT; PH is not used because it includes the perturbed pressure field |
| Coarse log z0 (monthly) | **Constructed** | WRF does not write ZNT. Reconstructed offline from the WPS static geography archived with the run (MODIS land cover and monthly green fraction) using the Noah Z0BRD formula with VEGPARM.TBL; water surfaces use the monthly table value |
| cos(SZA) | **Constructed** | Astronomical formula at the domain coordinates and time; validated against WRF COSZEN (maximum difference 0.007; lag-1 autocorrelation 0.996) |
| Coarse 10-m wind proxy | **Constructed** | The coarse archive has no U10/V10; the lowest-level coarse wind is de-staggered to mass points and regridded; used only for the coarse 10-m channels of the residual state |
| Land-cover and green-fraction fractions | **Constructed** | Offline aggregation of the MODIS/static geography to the fine grid; static input channels |
| Dry-air density ρ | **Constructed (diagnostic)** | Hydrostatic integration of psfc and θ with qv ≈ 0 (error about 1%); used only in the divergence loss, never as a network input |

Log z0 is constructed because WRF does not write ZNT; it is rebuilt from the WPS static geography (MODIS land cover and monthly green fraction) with the Noah Z0BRD formula and VEGPARM.TBL, with water using the monthly table value. Per-level z_agl is constructed as PHB/g − HGT (PH is not used); the coarse 10-m wind is a de-staggered lowest-level proxy; cos(SZA) and land-cover fractions are constructed. The archive stores 40 mass levels and 41 interfaces; the experiments use 23 levels, and a 40-level sensitivity run is possible without re-extraction.

Fields are stored on the native Arakawa C grid: U, V, and W are staggered, and the discrete divergence operator is defined on this arrangement. After the faces are placed on a 100 × 121 canvas, the target uses 23 mass levels and 24 W interfaces (72 channels); the input has 146 channels. A precomputed four-point operator maps the coarse field to the fine grid; the eta check deviates by at most 2.9 × 10⁻⁸, and the point-by-point comparison with wrfout is zero. The AGL operator interpolates to 11 heights from 10 to 1000 m by linear interpolation in ln z; its round-trip error is about 11% of the signal.

## 5.3 Methodology

The model is a conditional stochastic-interpolant diffusion model with a U-Net backbone: inner width 64, 79.26M parameters, 146 input channels, and 72 residual output channels. Fine static fields are injected mid-path. Diffusion uses ten timesteps; training uses r = y − y0, where y0 is the coarse field regridded to the fine grid. Training minimizes a weighted L1 loss on the residual, with U and V weighted 1.0 and W 0.5; the weighting reflects the smaller magnitude of W and its larger share of the unweighted loss. Optimization uses Adam (Kingma & Ba, 2015) with learning rate 2 × 10⁻⁴, early stopping with patience 40, and two seeds for key models. The deterministic product integrates the probability-flow ODE from zero noise, while the ensemble draws 16 initial-noise samples and averages them for the mean product. Sampling uses an eleven-step Euler integration rather than a long ancestral chain.

Dual-space supervision passes the output through a differentiable AGL layer using the same per-pixel weights as evaluation. The accuracy loss is on the AGL grid, while the physical constraint stays on the model grid; the 10-m channels bypass the layer. The loss is L = L_model + λ L_AGL, with λ = 0.339. The four compared spaces are model-level only, AGL only, model-level with low-level weighting, and dual-space. Figure 1 summarizes the two designs.

![](figures/fig_two_methods.png)

**Figure 1. The two supervision spaces.** Method 1 computes the accuracy loss on the 23 native levels and interpolates to the 11 AGL delivery levels after training. Method 2 inserts a fixed, differentiable AGL interpolation layer, computes the accuracy loss on the delivery grid, and keeps the physical constraint on the model grid; the 10-m channels bypass the layer.

The divergence penalty uses the C-grid stencil; density comes from hydrostatic integration of psfc and θ with qv ≈ 0; τ is the 95th percentile of truth divergence; the loss is hinge max(0, |D| − τ) on the single-step prediction.

## 5.4 Experimental methods

Evaluation uses pooled vector RMSE over nine AGL levels from 10 to 500 m on the 144-h test set; errors are summed over hours, points, and levels, and the square root is taken once. A paired moving-block bootstrap (24-h blocks, 2,000 resamples; 12-h robustness) gives confidence intervals. The bootstrap resamples blocks within the 144-h test set and recomputes the pooled metric, preserving temporal dependence; a change is called significant when the interval excludes zero. Shear is the vector vertical gradient between adjacent AGL levels for eight pairs. Probabilistic metrics are CRPS, spread–skill, rank histogram, and mean rank; physical metrics are divergence P95, exceedance, spectra, and percentiles. Evaluation is stratified by day/night, urban/rural, weak/strong wind, and height relative to PBL top, with masks applied identically to every model. Baselines are bicubic, the regridded coarse field, regression, and the ensemble mean. The observational anchor is Hong Kong GHCNh 45039/45045 (3-hourly surface wind) and IGRA 45004 (two soundings per day).

Cross-resolution experiments use 27→1 and 3→1. Gap fractions are 2.6% (27→9), 20.4% (9→3), 15.8% (3→1), and 55.7% (27→1); relative gain over interpolation uses four bands (≥30%, 20–30%, 10–20%, <10%). The 3→1 run reuses a model trained earlier under the same architecture, data, and split after four equivalence checks; 27→1 is trained from scratch.

Temporal experiments generate five intermediate 10-minute frames per hourly pair, directly or by cascade, against linear interpolation; evaluation uses the distribution of 10-minute variability, the temporal spectrum, and the rank histogram. Generalization experiments test MYJ↔YSU, eta-coordinate remapping with and without an adaptation layer, observations, and three cases.

## 5.5 Key technologies

Five technologies are central. The native C-grid representation keeps U, V, and W staggered and maps the coarse field with a precomputed four-point operator, preserving the grid on which divergence is defined. The differentiable AGL layer uses the same weights as evaluation, so accuracy can be scored on delivery levels while physics stays on the native grid. The residual SI/EDM model separates the coarse drift from the unresolved increment with an 11-step sampler. The compressible divergence penalty is discretized on the native grid with hydrostatic density and a truth-derived threshold. The cross-resolution analysis combines gap decomposition with gain bands.

## 5.6 Feasibility and risks

About 85% of variables are directly available; the rest are the derived fields in Table 1, each with a documented construction. The archive covers July 2020, the splits are fixed, the AGL operator is validated, and the YSU simulation exists. The pipeline, SI/EDM models, AGL operator, divergence loss, and evaluation scripts are in place; the remaining experiments fit on one GPU.

A negative 27→1 result is interpreted with the gain bands as an information-content limit, not a method failure. The single-month period is addressed by YSU transfer and strong-wind cases; sparse vertical observations are anchored by d04 truth and the sounding; the 23-versus-40-level choice has a stored 40-level archive; under-dispersion is addressed by EDM and post-hoc calibration.

# 6. Progress Related to This Proposed Study

## 6.1 Data and evaluation protocol

The archive contains 744 paired hours. d04 provides 4,464 frames per scheme (8,928 files, 44 GB) and d02 744 frames (1,488 files, 18 GB). The target uses 23 mass levels and 24 W interfaces; the archive stores 40 and 41. The AGL operator's round-trip error is 0.146 m s⁻¹ for U and 0.155 for V, about 11% of the 1.31 m s⁻¹ signal. Spectra steepen at about 7Δx (d04 from −2.31 to −4.09), so the target has little reliable power below seven grid intervals. MYJ–YSU differences are large: near-surface wind RMSE 1.39 m s⁻¹, PBLH difference 90.7 m, friction velocity 0.115 m s⁻¹. 

## 6.2 Input variables and residual output

The input experiments compared direct and residual output and added variables one at a time. The direct baseline is 1.311 m s⁻¹, and 13 of 15 direct models are worse than bicubic (1.162). The residual baseline is 0.963 (−27%), and all 13 residual models beat bicubic (1.1617). The compact set V*—coarse U/V on 23 levels, coarse z_agl, log z0, cos(SZA), and fine geometry—is best or indistinguishable. MOST is neutral (0.9731 versus 0.9634, not significant); θ is slightly worse (+0.9%); urban roughness (+8.2%), urban-plus-vegetation (+8.4%), height difference (+12.1%), coordinates (+8.6%), W (+12.6%), and PH (+14.9%) degrade. Coordinates are the clearest failure: the network memorizes training-month geography. W is one third of the channels but 68% of the unweighted L1 loss, so later experiments weight it 0.5. The residual gain is largest near the surface and decreases with height: relative to interpolation, RMSE falls by 29.9% at 10 m, 18.1% at 500 m, and 14.2% at 1 km; deterministic sampling at 1 km is 1.5% worse than the baseline, while the ensemble and SwinIR are 6.3% and 3.5% better.

## 6.3 Loss functions and physical constraints

A loss study of 15 experiments gives L1 0.9601; spectral 1.0118 (+0.052 m s⁻¹), L2 1.0213 (+0.061), vorticity warm-start 1.0021 (+0.042), divergence warm-start 1.0460 (+0.086), and extremum 1.1175 (+0.157). The extremum model improves tails but collapses point accuracy. The divergence model reduces P95 by 9.7% and exceedance by 16.5%, at +0.086 m s⁻¹ RMSE. A probe explains why: output divergence is already 5.5 × 10⁻⁴ s⁻¹, close to truth 4.9 × 10⁻⁴, so the constraint suppresses estimator noise rather than a large bias. Intermittent collapse (0.11–0.13 to 0.27–0.30, epochs 7–51) is fixed by lowering the learning rate to 2 × 10⁻⁴; a 147-epoch run is stable at 0.9574. The collapse is not a NaN: training and validation loss jump together and can recover, and patience 40 can stop a run that would have converged.

## 6.4 Supervision space and architecture

The supervision study fixed the UNet, V*, L1, residual output, and learning rate 2 × 10⁻⁴, changing only the loss space. Model-level is 0.9574; AGL-only 0.9383 (−2.0%, not significant); low-level weighting 0.8904 (−7.0%); dual-space 0.8697 (−9.2%, CI [−0.1030, −0.0721]). Shear falls from 0.00885 to 0.00704 (−20.5%). The ordering is monotonic.

**Table 2. Supervision-space comparison (144-h test set; 10–500 m AGL; 8 shear pairs).**

| Supervision | AGL vector RMSE (m s⁻¹) | Δ vs model-level | 95% CI | Shear RMSE (m s⁻¹ m⁻¹) | Δ shear | 95% CI |
|---|---|---|---|---|---|---|
| Model-level (baseline) | 0.9574 | — | — | 0.00885 | — | — |
| AGL only | 0.9383 | −2.0% | [−0.0444, +0.0046] | 0.00798 | −9.9% | [−0.00099, −0.00077] |
| Model-level + low-level weighting | 0.8904 | −7.0% | [−0.0878, −0.0475] | 0.00741 | −16.4% | [−0.00174, −0.00117] |
| Dual-space | 0.8697 | −9.2% | [−0.1030, −0.0721] | 0.00704 | −20.5% | [−0.00201, −0.00164] |

Three seeds give −9.2%, −0.01%, and −5.6% (mean −4.9%); shear is consistent (−20.5%, −13.7%, −14.5%). Decomposition attributes 76% to low-level weighting and 24% to spatial alignment. In the single-seed comparison, dual-space does not degrade 500–700 m AGL, while low-level weighting alone degrades at 500 and 700 m (+0.046, +0.034). The gain holds across surface types: at 10–100 m, baseline RMSEs for steep-urban, steep-rural, flat-urban, and flat-rural are 1.2605, 1.2850, 1.0447, and 0.9054; dual-space gives 1.1201, 1.1778, 0.9354, and 0.7967 (−8.3% to −12.0%).

Six configurations were compared against the 16-member SI baseline (0.9420). Deterministic regression reached 0.8277 (−12.1%, CI [−0.1853, −0.0520]); second seed 0.8215; regression+EDM 0.8715 (−7.5%) with the best CRPS 0.3384; SwinIR 0.9981 (+5.9%); small UNet 1.0596 (+12.5%). The deterministic regression improves all eight shear pairs, from −15.2% at 10–30 m to −7.1% at 300–500 m; SwinIR improves the four pairs below 100 m (−13.5%) but only −2.0% above and degrades 300–500 m by 3.7%. Capacity is first-order, architecture second-order; regression is the point product, EDM the distributional product.

## 6.5 Implications for the thesis

The results support a two-product design: deterministic regression for point accuracy and EDM for the distribution. The natural next step is a regression-plus-EDM model trained with dual-space supervision, evaluated in the cross-resolution and temporal experiments. Open questions are seed sensitivity, 23 versus 40 levels, calibration, and whether 27→1 yields a positive envelope or an information-content limit.

# 7. Preliminary Chapter Outline of the Thesis

The thesis has seven chapters. The first two establish the problem and the data; the middle three present the method and its evaluation; the last two synthesize results and state limits.

## Chapter 1 Introduction

### 1.1 Background: the low-altitude economy and the need for 3D wind
### 1.2 Dynamical, statistical, and machine-learning downscaling
### 1.3 Scientific questions, objectives, and contributions

## Chapter 2 Data, Variable System, and Evaluation Framework

### 2.1 Study domain and WRF simulation
### 2.2 Native-grid data engineering and the AGL operator
### 2.3 Variable system and data provenance
### 2.4 Evaluation protocol, baselines, and statistical tests

## Chapter 3 Model-Level Downscaling Baseline and Input Conditions

### 3.1 Direct versus residual output
### 3.2 Input ablation and the compact variable set V*
### 3.3 Error decomposition: drift, W dominance, and the limits of added variables

## Chapter 4 Method Comparison and Supervision Space

### 4.1 Stochastic-interpolant diffusion and the regression-plus-EDM design
### 4.2 Dual-space supervision: operator, loss, and mechanism
### 4.3 Architecture and capacity at fixed data and loss
### 4.4 Compressible divergence on the native C grid
### 4.5 Ensemble calibration: CRPS, spread–skill, and rank histograms

## Chapter 5 Cross-Resolution and Temporal Downscaling

### 5.1 The resolution-gap experiment and the gain bands
### 5.2 Multi-scale joint training
### 5.3 Cascade versus direct downscaling
### 5.4 Temporal downscaling from hourly to 10 minutes

## Chapter 6 Generalization, Robustness, and Observational Anchoring

### 6.1 Boundary-layer scheme transfer
### 6.2 Eta-coordinate mismatch and input adaptation
### 6.3 Surface and sounding validation
### 6.4 Case studies: sea breeze, strong wind, and convective outflow
### 6.5 Limitations and their implications

## Chapter 7 Conclusions and Outlook

### 7.1 Summary of findings
### 7.2 Contributions and claims
### 7.3 Outlook

# References

Albergo, M. S., & Vanden-Eijnden, E. (2023). Building normalizing flows with stochastic interpolants. In *International Conference on Learning Representations (ICLR)*.

Bauer, P., Thorpe, A., & Brunet, G. (2015). The quiet revolution of numerical weather prediction. *Nature, 525*(7567), 47–55. https://doi.org/10.1038/nature14956

Benton, B. N., Buster, G., Pinchuk, P., Glaws, A., King, R. N., Maclaurin, G., & Chernyakhovskiy, I. (2025). Super-resolution for renewable energy resource data with wind from reanalysis data and application to Ukraine. *Energies, 18*(14), 3769. https://doi.org/10.3390/en18143769

Bi, K., Xie, L., Zhang, H., Chen, X., Gu, X., & Tian, Q. (2023). Accurate medium-range global weather forecasting with 3D neural networks. *Nature, 619*(7970), 533–538. https://doi.org/10.1038/s41586-023-06185-3

Dettling, S., Haupt, S. E., Brummet, T., Kosović, B., Gagne, D. J., & Jimenez, P. A. (2025). Downscaling from mesoscale to microscale in complex terrain using a compound generative adversarial network. *Artificial Intelligence for the Earth Systems, 4*(3), e240004. https://doi.org/10.1175/AIES-D-24-0004.1

Ericson, W., Achermann, F., Lawrance, N., Villinger, J., Andersson, O., & Siegwart, R. (2025). Evaluating machine-learning models for wind-speed downscaling from ECMWF-IFS data. *Quarterly Journal of the Royal Meteorological Society, 151*(773), e5063. https://doi.org/10.1002/qj.5063

Hersbach, H., Bell, B., Berrisford, P., Hirahara, S., Horányi, A., Muñoz-Sabater, J., Nicolas, J., Peubey, C., Radu, R., Schepers, D., Simmons, A., Soci, C., Abdalla, S., Abellan, X., Balsamo, G., Bechtold, P., Biavati, G., Bidlot, J., Bonavita, M., ... Thépaut, J.-N. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society, 146*(730), 1999–2049. https://doi.org/10.1002/qj.3803

Ho, J., Jain, A., & Abbeel, P. (2020). Denoising diffusion probabilistic models. In *Advances in Neural Information Processing Systems* (Vol. 33, pp. 6840–6851).

Janjić, Z. I. (1994). The step-mountain eta coordinate model: Further developments of the convection, viscous sublayer, and turbulence closure schemes. *Monthly Weather Review, 122*(5), 927–945.

Karras, T., Aittala, M., Aila, T., & Laine, S. (2022). Elucidating the design space of diffusion-based generative models. In *Advances in Neural Information Processing Systems* (Vol. 35, pp. 26565–26577).

Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. In *International Conference on Learning Representations (ICLR)*.

Kurihana, T., Yeo, K., Szwarcman, D., Elmegreen, B., Mukkavilli, S. K., Schmude, J., & Klein, L. (2023). *A 3D super-resolution of wind fields via physics-informed pixel-wise self-attention generative adversarial network* (arXiv:2312.13212).

Lam, R., Sanchez-Gonzalez, A., Willson, M., Wirnsberger, P., Fortunato, M., Alet, F., Ravuri, S., Ewalds, T., Eaton-Rosen, Z., Hu, W., Merose, A., Hoyer, S., Holland, G., Vinyals, O., Stott, J., Pritzel, A., Mohamed, S., & Battaglia, P. (2023). Learning skillful medium-range global weather forecasting. *Science, 382*(6677), 1416–1421. https://doi.org/10.1126/science.adi2336

Liang, J., Cao, J., Sun, G., Zhang, K., Van Gool, L., & Timofte, R. (2021). SwinIR: Image restoration using Swin Transformer. In *Proceedings of the IEEE/CVF International Conference on Computer Vision Workshops* (pp. 1833–1844).

Mardani, M., Brenowitz, N., Cohen, Y., Pathak, J., Chen, C.-Y., Liu, C.-C., Vahdat, A., Nabian, M. A., Ge, T., Subramaniam, A., Kashinath, K., Kautz, J., & Pritchard, M. (2025). Residual corrective diffusion modeling for km-scale atmospheric downscaling. *Communications Earth & Environment, 6*, 124. https://doi.org/10.1038/s43247-025-02042-5

Mellor, G. L., & Yamada, T. (1982). Development of a turbulence closure model for geophysical fluid problems. *Reviews of Geophysics, 20*(4), 851–875.

Pathak, J., Subramanian, S., Harrington, P., Raja, S., Chattopadhyay, A., Mardani, M., Kurth, T., Hall, D., Li, Z., Azizzadenesheli, K., Hassanzadeh, P., Kashinath, K., & Anandkumar, A. (2022). *FourCastNet: A global data-driven high-resolution weather model using adaptive Fourier neural operators* (arXiv:2202.11214).

Rasp, S., Hoyer, S., Merose, A., Langmore, I., Battaglia, P., Russell, T., Sanchez-Gonzalez, A., Yang, V., Carver, R., Agrawal, S., Chantry, M., Ben Bouallegue, Z., Dueben, P., Bromberg, C., Sisk, J., Barrington, L., Bell, A., & Sha, F. (2024). WeatherBench 2: A benchmark for the next generation of data-driven global weather models. *Journal of Advances in Modeling Earth Systems, 16*(6), e2023MS004019. https://doi.org/10.1029/2023MS004019

Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. In *Medical Image Computing and Computer-Assisted Intervention (MICCAI)* (pp. 234–241). Springer.

Skamarock, W. C., Klemp, J. B., Dudhia, J., Gill, D. O., Liu, Z., Berner, J., Wang, W., Powers, J. G., Duda, M. G., Barker, D. M., & Huang, X.-Y. (2019). *A description of the Advanced Research WRF version 4* (NCAR Technical Note NCAR/TN-556+STR). National Center for Atmospheric Research.

Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S., & Poole, B. (2021). Score-based generative modeling through stochastic differential equations. In *International Conference on Learning Representations (ICLR)*.

Stengel, K., Glaws, A., Hettinger, D., & King, R. N. (2020). Adversarial super-resolution of climatological wind and solar data. *Proceedings of the National Academy of Sciences, 117*(29), 16805–16815. https://doi.org/10.1073/pnas.1918964117

Sun, H., Jing, H., Dai, Z., Xiao, S., Xue, W., Sun, J., & Lu, Q. (2026). *China regional 3 km downscaling based on residual corrective diffusion model* (arXiv:2512.05377).

Wang, Z., Cun, X., Bao, J., Zhou, W., Liu, J., & Li, H. (2022). Uformer: A general U-shaped transformer for image restoration. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 17683–17693).

Wu, H., Cao, Y., Chen, Y., Laima, S., Chen, W., Zhou, D., & Li, H. (2025). *Generalizable super-resolution turbulence reconstruction from minimal training data* (arXiv:2511.02604).

Zhou, S., Wei, H., Xia, C., Xing, Y., Jiang, C., Yang, H., & Jia, S. (2026). *U3DWind: A low altitude wind field dataset and benchmark for urban air mobility* (arXiv:2607.04495).

# Administrative Forms

## Mentor's Opinion on the Thesis Proposal

\

\

\

Mentor's signature: ______________________________    Date: ______________________________

## Record of Thesis Proposal Defence

Members of the assessment team of the thesis proposal:

| Name | Title | Specialization / direction |
|---|---|---|
|  |  |  |
|  |  |  |
|  |  |  |
|  |  |  |
|  |  |  |

Opinion of the assessment team:

\

\

\

Signature of the assessment team: ______________________________    Date: ______________________________
