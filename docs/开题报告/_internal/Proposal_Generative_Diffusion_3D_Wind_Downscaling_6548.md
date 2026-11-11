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

The low-altitude economy—unmanned logistics, urban air mobility, inspection, and emergency response—operates mainly below 1 km above ground level (AGL), where wind shear, gusts, and turbulence affect safety and route planning. Operational services need three-dimensional (3D) wind at kilometer horizontal resolution and minute-scale update, but neither global nor regional models provide it at an affordable cost. A 1-km Weather Research and Forecasting (WRF) simulation costs two to three orders of magnitude more than its 9-km driver, and the machine-learning (ML) downscaling studies reviewed here range from 10-m wind to pressure-level and 3D fields, but in these studies the choice of where the accuracy loss is evaluated—on the native model levels or on the AGL delivery levels—is usually made implicitly rather than tested.

This thesis develops a generative diffusion framework that downscales 9-km WRF fields to 1-km 3D wind on the native Arakawa C grid and delivers 11 AGL levels from 10 to 1000 m. It combines a residual stochastic-interpolant diffusion model with a 79.26M-parameter U-Net, a differentiable AGL layer for dual-space supervision, and a compressible divergence constraint on the native staggered grid. The preliminary work covers the data, variable set, loss, supervision, and architecture. A 28-run input ablation identifies a compact variable set; a 15-run loss study selects pure L1 and documents negative results for the alternatives; dual-space supervision reduces AGL vector RMSE by 9.2% in the primary seed (seed-dependent) and vector shear RMSE by 20.5% (consistent across seeds); and a six-model comparison shows that a deterministic 79.26M U-Net reaches 0.8277 m s⁻¹ (−12.1% against the ensemble baseline), while a regression-plus-EDM model achieves the best CRPS (0.3384). The remaining work quantifies skill degradation across 27→1 and 3→1 gaps, extends the model to 10-minute output, and anchors it against soundings and surface observations.

**Keywords:** low-altitude wind; 3D downscaling; diffusion model; WRF; dual-space supervision; above ground level; Shenzhen

# 2. Proposed Scientific Problem and Significance

## 2.1 The operational gap

Low-altitude operations share a meteorological dependency: the wind in the first kilometer of the atmosphere. Unmanned aircraft are sensitive to gusts and to the vertical shear encountered during climb and descent; urban air mobility needs route-level wind inside street canopies and above rooftops; inspection and emergency missions need nowcasting of wind shifts in complex terrain and coastal zones. The most restrictive layer is the lowest few hundred meters, where take-off, landing, and safety margins are concentrated. A useful product must be 3D, resolve the 1-km scale of local terrain and coastline, and update at minute scale rather than at the hourly cadence of global analyses.

Global reanalyses provide about 25-km fields hourly; regional models provide 1–3 km fields at hourly cadence and a cost that rules out routine high-resolution ensembles (Bauer et al., 2015). The gap is largest near the surface, where the lowest model level is far above a drone, and in the vertical, where a single 10-m value cannot describe the shear during a climb.

## 2.2 Why existing approaches are not sufficient

Dynamical downscaling nests a regional model in a coarse analysis and simulates the response to terrain, land–water contrast, and urban surfaces explicitly. It is physically defensible but costs two to three orders of magnitude more than its 9-km driver, requires case-by-case configuration, and drifts unless reinitialized—suitable for case studies and training-data generation, not a 10-minute city-scale update.

In the studies reviewed in Section 3, two limitations recur. Their targets range from 10-m wind to pressure levels and 3D fields, but the target space is usually an implementation detail, and none of the reviewed studies provides a controlled comparison of native versus AGL supervision. Physical consistency is usually imposed after training or evaluated qualitatively.

## 2.3 The scientific problem

The thesis is organized around one question: **how should a generative model be designed so that its 3D wind output is accurate on the native model grid, consistent with the model's physics, and skillful on the AGL levels that low-altitude operations use?** This decomposes into four sub-problems.

**(P1) Target-space design.** A 3D model must represent U, V, and W on the native Arakawa C grid and deliver a common AGL grid. Should the accuracy loss be computed before or after the fixed interpolation operator, and can a dual-space loss retain both advantages?

**(P2) Physical consistency on the native grid.** Mass continuity must be discretized with the same stencil that defines the model's divergence and applied in physical units with a density consistent with the terrain-following coordinate. A constraint on the wrong grid or with the wrong density is a smoothing prior, not a physical constraint.

**(P3) Skill across resolution gaps.** A model trained on a 9→1 km pair may not transfer to 27→1 km. The relation between the coarse–fine variance gap and achievable skill has not been quantified across multiple gaps in the studies reviewed here; without it, a negative result cannot be attributed to the method or to the input's information content.

**(P4) Probabilistic calibration and extremes.** A generative ensemble is useful only if its spread is calibrated against its error. The thesis evaluates spread–skill consistency, rank histograms, and strong-wind behavior, not only mean accuracy.

## 2.4 Significance and scope

The methodological significance is threefold: it treats the supervision space as an explicit design variable and provides a controlled comparison of model-level, AGL-only, low-level-weighted, and dual-space losses; it develops a discrete compressible divergence constraint on the native C grid and evaluates it as a physical regularizer; and it quantifies how skill degrades as the resolution gap increases, giving a predictor of achievable skill independent of the network.

The practical significance is direct: a 1-km, 10-minute, 3D wind product at a small fraction of the cost of a nested simulation would support route planning, fleet management, and risk assessment, and the protocol can be adopted by centers that need to certify a downscaling product.

The study focuses on July 2020 over Shenzhen, with one WRF configuration (MYJ) and the 9→1 km pair for method development; the 27→1 and 3→1 pairs are used for cross-resolution analysis. The vertical target is the lowest 1 km: 23 native levels and 11 AGL levels. Evaluation combines the 1-km WRF truth with two Hong Kong surface stations and one IGRA sounding.

# 3. Current Status of International and Domestic Studies

## 3.1 Dynamical and statistical downscaling

Dynamical downscaling remains the reference. WRF (Skamarock et al., 2019) is nested in ERA5 (Hersbach et al., 2020), and the fine-scale response to terrain, land–water contrast, and urban morphology is simulated explicitly. At 1 km it begins to resolve sea-breeze fronts, valley flows, and urban circulations, and it can be evaluated against observations; its limitations are cost, configuration dependence, and drift. Data-driven global models (Pathak et al., 2022; Bi et al., 2023; Lam et al., 2023) do not by themselves provide 1-km 3D wind, and the reviewed studies do not share a benchmark comparable to WeatherBench 2 (Rasp et al., 2024) for 3D low-altitude downscaling.

## 3.2 Discriminative deep learning

The first generation of deep-learning downscaling borrowed from image super-resolution: SRCNN, SRResNet, U-Net (Ronneberger et al., 2015), Uformer (Wang et al., 2022), SwinIR (Liang et al., 2021), and variants learn a coarse-to-fine mapping from paired data. Early studies focused on 10-m wind speed and showed that convolutional networks outperform bilinear or bicubic interpolation on standard metrics.

Discriminative models produce a conditional mean and are smooth by construction, and many are trained on a single-level or 2D target. Extending them to 3D is not just adding channels: the vertical coordinate has a non-uniform metric and the three wind components are coupled by continuity.

## 3.3 Generative models: GANs and diffusion

GANs were the first generative approach. Stengel et al. (2020) used an adversarial loss to generate high-resolution wind and solar fields with better spatial structure than a pixel-wise network. Benton et al. (2025) produced a 24-year, 2-km, 5-minute wind resource dataset for Ukraine from ERA5 at 30 km, reproducing dynamical downscaling at about two orders of magnitude lower cost. Dettling et al. (2025) mapped about 1-km mesoscale fields to 30-m turbulence over complex terrain, and Kurihana et al. (2023) applied a physics-informed GAN to a 3D wind field with eight near-surface levels, reducing cost relative to LES by about 89.7 times.

Diffusion models have become a leading generative approach for downscaling: the DDPM of Ho et al. (2020) and the score-based formulation of Song et al. (2021) learn to reverse a noising process. EDM (Karras et al., 2022) provides a clean preconditioning and sampling framework, and the stochastic-interpolant formulation (Albergo & Vanden-Eijnden, 2023) generalizes it to a continuous-time interpolation between coarse and fine states. CorrDiff (Mardani et al., 2025) combined a deterministic U-Net for the conditional mean with an EDM residual and downscaled ERA5 at 25 km to WRF at 2 km over Taiwan, improving CRPS, spectra, and frontal structure at about 12 sampling steps, more than 20 times faster than a 928-core WRF simulation and about 1,300 times more energy-efficient. Sun et al. (2026) adapted it to a Chinese domain at 3 km and six pressure levels; regression remained better on point-wise MAE, diffusion on CRPS and small-scale realism.

## 3.4 Three-dimensional, urban, and domestic work

The 3D wind studies reviewed here are recent. Kurihana et al. (2023) is the clearest precursor, although its domain is idealized and its target is limited to eight levels. U3DWind (Zhou et al., 2026) provides a GPU-accelerated lattice-Boltzmann LES dataset for five Chinese megacities at 10-m spacing with 720 scenarios and five urban air mobility tasks; reconstructing a full field from sparse sensors is isomorphic to downscaling, but the LES is driven by prescribed boundary conditions and does not represent the full synoptic-to-local coupling. Wu et al. (2025) pretrained SRGAN experts on one DNS and reconstructed turbulence in unseen flows without target-domain training, but the method assumes a stationary cascade rather than deterministic terrain forcing.

China has both the need and the infrastructure: CMA-GFS at about 25 km, CMA-MESO at about 3 km, a dense surface network, and sparse vertical profiles (two soundings per day, no routine Doppler lidar over the urban core). In the reviewed set, Sun et al. (2026) is the most relevant Chinese application and U3DWind the most relevant 3D dataset, but the latter is an LES benchmark, not a synoptic downscaling system. None of the studies reviewed here combines a WRF-native 3D target, an AGL delivery grid, a controlled comparison of supervision spaces, and a native-grid physical constraint in a single framework.

# 4. Specific Contents, Objectives and Key Scientific Problems

## 4.1 Overall objective

The objective is to develop and evaluate a generative diffusion method that produces 1-km 3D wind from 9-km WRF fields, delivers it on an AGL grid, and remains physically consistent and probabilistically calibrated. The Shenzhen case combines complex terrain, a rugged coastline, and a dense urban canopy. The objective is method-plus-evaluation rather than a single accuracy number: accuracy, calibration, physical consistency, and cross-resolution behavior are four co-equal axes.

## 4.2 Research contents

The work is organized into four work packages.

**WP1. Data, variable system, and evaluation protocol.** Build the native-grid archive, define the variable set and normalization, implement the AGL operator, fix the split, and establish the evaluation protocol.

**WP2. Generative 3D downscaling.** Compare direct and residual output, ablate inputs, select the data loss, compare UNet, SwinIR, and EDM, introduce the differentiable AGL layer and dual-space loss, and implement the native-grid divergence constraint.

**WP3. Cross-resolution and temporal downscaling.** Quantify skill degradation at 27 km and 3 km coarse input, test a multi-scale joint model and a cascade, and extend the method to 10-minute output using the archived intermediate frames.

**WP4. Generalization and observational anchoring.** Test MYJ↔YSU transfer and eta-coordinate mismatch, validate against surface stations and the IGRA sounding, and analyze representative cases.

## 4.3 Key scientific problems

**K1. How does the supervision space change accuracy and physical structure?** Compare model-level only, AGL only, model-level with low-level weighting, and dual-space; evaluate on the AGL grid but also report native-level accuracy and vertical structure.

**K2. Can a native-grid compressible divergence constraint improve physical consistency without unacceptable accuracy loss, and what does it act on?** The constraint is applied to the single-step prediction in physical units; the divergence probe tests whether it reduces a physical bias or suppresses estimator noise.

**K3. How does skill depend on the coarse–fine variance gap, and can the gap predict achievable skill?** The 27→9, 9→3, 3→1, and 27→1 pairs provide a controlled sequence; the gap fraction is computed independently of any model and tested as a predictor of relative gain over interpolation.

**K4. How well calibrated is the generative ensemble, and where does it fail?** Compare CRPS, spread–skill, and rank histograms across the SI, EDM, and SwinIR ensembles, and test whether under-dispersion is a constant scale error or regime-dependent.

## 4.4 Hypotheses and success criteria

**H1. Dual-space supervision improves AGL skill without degrading native-level skill.** Success: at least 5% lower AGL vector RMSE than model-level supervision with no more than 2% higher native-level RMSE. Preliminary evidence: −9.2% AGL RMSE and −20.5% shear RMSE, with no degradation at 500–700 m AGL in the single-seed comparison; the native-level check will be part of the thesis evaluation.

**H2. The divergence constraint reduces the divergence residual at a measurable accuracy cost, attributable to noise suppression rather than physical bias.** Success: at least 20% lower P95 divergence, a quantified RMSE cost, and a probe showing the unconstrained output is already close to truth. Preliminary: P95 −9.7%, exceedance −16.5%, RMSE +8.6%; output divergence 5.5 × 10⁻⁴ s⁻¹ versus truth 4.9 × 10⁻⁴ s⁻¹.

**H3. Skill degradation is predicted by the coarse–fine variance gap, not the nominal scale ratio.** Success: relative gain over interpolation ordered by gap fraction, and 27→1 follows the four gain bands. Gap fractions: 2.6% (27→9), 20.4% (9→3), 15.8% (3→1), 55.7% (27→1); the non-monotonicity between 9→3 and 3→1 is itself a result.

**H4. Regression-plus-EDM improves distributional metrics over regression and GAN but not point RMSE or shear; calibration remains an open problem.** Success: lower CRPS, a spread–skill ratio closer to one, and documented residual under-dispersion. Preliminary: EDM CRPS 0.3384 (best), RMSE 0.8715 versus 0.8277 for regression, shear −1.3%, spread–skill 0.87–0.91, mean rank 7.09.

# 5. Proposed Research Plan and Feasibility

## 5.1 Technical route

The technical route has six stages. (1) Data: extract the fine d04 and coarse d02 fields on the native Arakawa C grid, pair them at the top of each hour, and fix the training, validation, and test blocks before any model comparison. (2) Representation: place U, V, and W on a common 100 × 121 canvas, fold the lowest 23 mass levels and 24 W interfaces into channels, and build the coarse-to-fine regridding operator and the AGL interpolation operator. (3) Model: train a residual stochastic-interpolant diffusion model with a U-Net denoiser; the residual is the fine field minus the regridded coarse field. (4) Supervision: compute the accuracy loss on the native levels and, in the dual-space variant, on the 11 AGL delivery levels through a fixed differentiable interpolation layer; add the compressible divergence penalty on the native staggered grid. (5) Evaluation: score AGL vector wind, shear, spectra, and calibration against the 1-km WRF truth, with interpolation and regression baselines. (6) Extension: run the 9→1 protocol at 27→1 and 3→1, extend hourly output to 10 minutes, and test MYJ↔YSU and eta-coordinate transfer against surface and sounding observations.

## 5.2 Study area and simulation

The domain is Shenzhen and the Pearl River Delta, where low-altitude operations are expanding and the wind is shaped by a complex coastline, a mountain range to the east, a dense urban canopy, and the South China Sea monsoon. July 2020 contains synoptic southwesterly flow, sea-breeze circulations, convective outflows, and a strong-wind episode. WRF-ARW v4 (Skamarock et al., 2019) uses four one-way nests at 27, 9, 3, and 1 km (d01–d04); the 1-km nest covers the Shenzhen–Hong Kong–Dongguan core. The vertical grid has 61 levels, with 20 mass levels below 1 km and 40 below 2 km; MYJ (Janjić, 1994; Mellor & Yamada, 1982) is used for development and YSU for the transfer experiments. The run produces 744 hourly coarse frames; the 1-km nest is saved every 10 minutes, giving 4,464 frames per scheme, 8,928 fine files (44 GB), 1,488 coarse files (18 GB), and 744 hourly pairs. The split is 528 training, 72 validation, and 144 test hours.

## 5.3 Native-grid data and variables

The data are stored on the native Arakawa C grid rather than a regridded Cartesian product. U lives on the west–east faces, V on the north–south faces, and W on the vertical interfaces; the components are not collocated, and the discrete divergence operator is defined on this staggered arrangement. Regridding to a collocated product before training would destroy the structure the physical constraint is designed to respect.

After the native faces are placed on a common 100 × 121 canvas, the target uses the lowest 23 mass levels—20 below 1 km plus three background levels—and 24 W interfaces: 72 channels (23 U, 23 V, 24 W, and 10-m U/V). The input has 146 channels (74 condition + 72 coarse state). The coarse-to-fine mapping uses a precomputed four-point operator (nearest source node plus inverse-bilinear weights), built once and reused, separately for mass, U, V, and W. Coordinate reconstruction error is 0.13 m in latitude and 1.13 m in longitude, with no invalid points; the eta check against the WRF configuration deviates by at most 2.9 × 10⁻⁸, and the point-by-point comparison with wrfout is zero.

The AGL operator interpolates model-level wind to 11 heights—10, 30, 50, 70, 100, 150, 200, 300, 500, 700, and 1000 m—by linear interpolation in ln z with per-pixel weights from the 1-km static z_agl; 10 m is anchored to U10/V10. The same operator is used in training, evaluation, and loss. Its round-trip error is 0.146 m s⁻¹ for U and 0.155 for V (P95 0.300/0.319), about 11% of the 1.31 m s⁻¹ signal and small relative to the task error of about 31%. The split uses ten continuous blocks: validation block 0 (1–3 July), test blocks 5 (16–19 July) and 9 (30–31 July), and the rest for training; the held-out blocks are not adjacent.

The variable set is the input-ablation result: coarse U/V on 23 levels, coarse z_agl, coarse log z0, cos(SZA), and fine static geometry (HGT and per-level z_agl). The target is fine U, V, W plus 10-m wind; the residual output is the fine field minus the coarse field regridded to the fine grid.

**Table 1. Provenance of the input variables.**

| Variable | Provenance | Construction and validation |
|---|---|---|
| Coarse U, V, W, θ, PH, surface fields | Provided (WRF d02 archive) | Extracted from wrfout on the native C grid; eta consistency checked to 2.9 × 10⁻⁸ |
| Fine U, V, W, U10, V10 | Provided (WRF d04 archive) | Extracted every 10 min on the native C grid; shapes checked against the WRF grid |
| Terrain height (HGT) | Provided (WRF static) | Used as the reference for z_agl and the AGL operator |
| Per-level z_agl | Derived | PHB/g − HGT; PH is not used because it includes the perturbed pressure field |
| Coarse log z0 (monthly) | **Constructed** | WRF does not write ZNT. Reconstructed offline from the WPS static geography archived with the run (MODIS land cover and monthly green fraction) using the Noah Z0BRD formula with VEGPARM.TBL; water surfaces use the monthly table value |
| cos(SZA) | **Constructed** | Astronomical formula at the domain coordinates and time; validated against WRF COSZEN (maximum difference 0.007; lag-1 autocorrelation 0.996) |
| Coarse 10-m wind proxy | **Constructed** | The coarse archive has no U10/V10; the lowest-level coarse wind is de-staggered to mass points and regridded; used only for the coarse 10-m channels of the residual state |
| Land-cover and green-fraction fractions | **Constructed** | Offline aggregation of the MODIS/static geography to the fine grid; static input channels |
| Dry-air density ρ | **Constructed (diagnostic)** | Hydrostatic integration of psfc and θ with qv ≈ 0 (error about 1%); used only in the divergence loss, never as a network input |

Log z0 is a derived input: no z0 file is included in the WRF archive and WRF does not write ZNT, so the field was reconstructed from the static geography archived with the run. MODIS land-cover classes and monthly vegetation fraction were mapped through VEGPARM.TBL to the Noah Z0BRD formula, and water points used the monthly table value. The reconstruction is reproducible from the archived static fields and is recorded in the dataset metadata. Results that use this input report its provenance.

The WRF configuration has about 40 mass levels below 2 km. The experiments use 23 levels—20 below 1 km plus three background levels—because the target is below 1 km, and this set was fixed before the main experiments. The archive stores the 0–39 mass levels and 0–40 W interfaces, so a 40-level sensitivity run can be performed without re-extraction; its effect on the main conclusions will be reported. All results here use 23 levels.

The diffusion corrector was implemented directly, with Karras preconditioning and Heun sampling in the CorrDiff two-step style, rather than with PhysicsNeMo, because the package introduced a PyTorch dependency conflict without a scientific advantage. The interface is equivalent: regression provides the conditional mean and diffusion learns the residual.

## 5.4 Model and training

The model is a conditional stochastic-interpolant diffusion model with a U-Net backbone: inner width 64, 79.26M parameters, 146 input channels, and a 72-channel residual output. Fine static fields are injected mid-path, where the resolution is closest to terrain and land-cover contrasts. Diffusion uses ten timesteps (eleven Euler steps); the small number is deliberate, because operational inference must be fast and the residual is already close to the target. Training uses r = y − y0, where y0 is the coarse field regridded to the fine grid. At inference, a deterministic product sets the noise to zero and integrates the probability-flow ODE; an ensemble samples the initial noise. Point metrics use the deterministic product; CRPS, spread–skill, and rank histograms use the ensemble.

Training uses Adam (Kingma & Ba, 2015) with learning rate 2 × 10⁻⁴, early stopping with patience 40, and two seeds for key models. The rate is not free: 5 × 10⁻⁴ produces intermittent collapses, with losses jumping from 0.11–0.13 to 0.27–0.30 and recovering without NaN; patience 40 can terminate a run that would have recovered. At 2 × 10⁻⁴ a 147-epoch run is stable and reaches 0.9574, indistinguishable from the 0.9601 baseline.

## 5.5 Dual-space supervision

The central experiment compares four supervision spaces, holding model, data, architecture, and optimizer fixed: model-level only, AGL only, model-level with low-level weighting, and dual-space. In model-level supervision, the loss is computed on native levels and the output is interpolated after training. In dual-space supervision, the output passes through a differentiable AGL layer using the same per-pixel weights as evaluation; the accuracy loss is on the AGL grid, while the physical constraint remains on the model grid. The 10-m channels bypass the layer. The loss is L = L_model + λ L_AGL, with λ = 0.339, U/V weighted 1.0 and W 0.5; the unweighted magnitudes at initialization are 0.1020 for the data term and 0.3006 for the AGL term, and λ = 0.339 equalizes them at about 0.102. The value was not tuned on test data. Figure 1 summarizes the two designs.

![](figures/fig_two_methods.png)

**Figure 1. The two supervision spaces.** Method 1 computes the accuracy loss on the 23 native levels and interpolates to the 11 AGL delivery levels after training. Method 2 inserts a fixed, differentiable AGL interpolation layer, computes the accuracy loss on the delivery grid, and keeps the physical constraint on the model grid; the 10-m channels bypass the layer.

## 5.6 Physical constraint on the native grid

The constraint is a compressible divergence penalty. On the C grid, divergence at a mass point is computed from staggered U, V, and W with the model's finite-difference stencil; density comes from hydrostatic integration of psfc and θ with qv ≈ 0. The constraint is applied to the single-step prediction ŷ1 in physical units, not to the normalized residual or a post-processed field. τ is the 95th percentile of the truth-field divergence residual, so the penalty is inactive for a field already consistent with truth; the loss is hinge max(0, |D| − τ), with weight calibrated by a probe to the order of the data term.

## 5.7 Evaluation protocol

The protocol is common to every experiment. The primary metric is pooled vector RMSE over the nine AGL levels from 10 to 500 m on the 144-h test set: squared errors are summed over hours, points, and levels, and the square root is taken once, so each level is weighted by its valid count rather than equally. It is reported with a paired moving-block bootstrap (24-h blocks, 2,000 resamples), with 12-h blocks as a robustness check because the test set contains only six days. Shear error is the vector difference of the vertical gradient of horizontal wind between adjacent AGL levels, for the eight pairs from 10–30 to 300–500 m, in m s⁻¹ per m.

Probabilistic metrics are CRPS, spread–skill, rank histogram, and mean rank; spread–skill near one is calibrated, below one under-dispersed, above one over-dispersed. Physical metrics are output divergence P95 and exceedance fraction, spectrum, PDF, and 95th/99th percentiles. Evaluation is stratified by day/night, urban/rural, weak/strong wind, and height relative to the PBL top, with masks applied identically to every model. Baselines are bicubic, the regridded coarse field, deterministic regression, the ensemble mean, and—for temporal experiments—linear interpolation between hourly frames.

The observational anchor is Hong Kong GHCNh stations 45039 and 45045, which provide 3-hourly surface wind, and IGRA 45004 at King's Park, which provides two soundings per day. The surface stations check 10-m wind and the diurnal cycle; the sounding checks the vertical profile. Vertical validation therefore relies on one site and two times per day.

## 5.8 Cross-resolution and temporal downscaling

The cross-resolution experiments will test how the method behaves when the coarse input is 27 km or 3 km instead of 9 km. The 3→1 experiment will reuse a model trained earlier under the same architecture, data, and split, after four equivalence checks: static arrays and split file are byte-identical, normalization differs only in timestamp, and the fine input files are the same. The 27→1 experiment will be trained from scratch with the same architecture, variables, loss, and seed, so the two differ only in coarse resolution.

The interpretation uses four relative-gain bands. Gap fractions are 2.6% (27→9), 20.4% (9→3), 15.8% (3→1), and 55.7% (27→1); the gap is not a simple function of scale ratio—9→3 (20.4%) exceeds 3→1 (15.8%) although both are factor-3 gaps, and 27→1 is more than three times 3→1. Relative-gain bands over interpolation: ≥30% means coarse information is not the bottleneck; 20–30% means skill degrades but remains usable; 10–20% means the method is beginning to fail; <10% means the coarse field contains little usable information. Absolute RMSE is not comparable across scales, so the comparison is always relative to interpolation on the same coarse input. A 27→1 gain below 10% will be reported as an information-content limit, not an architecture failure.

The temporal experiments will extend the method from hourly to 10-minute output. The fine archive contains five intermediate frames per hourly pair, so the task is to generate them from the bounding analyses and the coarse sequence, directly or through a cascade; the baseline is linear interpolation in time. Evaluation is not dominated by point RMSE: a temporal model can have low RMSE and still be too smooth, so the metrics include the distribution of 10-minute variability, the temporal spectrum, and the rank histogram of intermediate frames. The difficulty is that 10-minute variability is partly stochastic and partly driven by the coarse field; the model must reproduce the former without inventing the latter.

## 5.9 Generalization

The generalization experiments will test transfer beyond the development configuration: the same architecture will be trained on YSU and evaluated on the MYJ period and vice versa; the coarse input will be remapped to a slightly different vertical coordinate and evaluated with and without an adaptation layer; the observational anchor will be applied; and three cases will be analyzed—sea breeze, strong wind, and convective outflow. The expected outcome is a quantified statement of how much skill is lost and which changes matter most, not perfect transfer.

## 5.10 Key technologies

Five components are central to the method. First, the native C-grid representation keeps U, V, and W at their staggered positions and maps the coarse field with a precomputed four-point operator; this preserves the grid on which the divergence constraint is defined and avoids a collocated product that would destroy the vertical structure. Second, the differentiable AGL interpolation layer uses the same weights as the evaluation operator, so the accuracy loss can be computed on the 11 delivery levels while the physical constraint remains on the native grid; the 10-m channels bypass the layer. Third, the residual stochastic-interpolant diffusion model predicts the fine-minus-coarse increment with a 79.26M U-Net and an 11-step Euler sampler, which separates the large-scale drift carried by the coarse input from the unresolved increment learned by the model. Fourth, the compressible divergence penalty is discretized on the native staggered grid, with density from a hydrostatic psfc/θ integration, a threshold from the truth-field P95, and a hinge on the single-step prediction; this makes the constraint a physical regularizer rather than a post-hoc filter. Fifth, the cross-resolution evaluation combines a gap decomposition with four relative-gain bands, so that skill at 27 km and 3 km is compared on the same test hours and AGL levels rather than on absolute RMSE across scales.

## 5.11 Feasibility

The study is feasible: about 85% of required variables are directly available from the WRF archive, and the remaining 15% are the derived variables in Table 1, each with a documented, reproducible construction. The archive covers July 2020, the splits are fixed, and the AGL operator has been validated; no new simulation is required for the remaining experiments, and the YSU simulation exists. The pipeline, dataset, SI and EDM models, AGL operator, divergence loss, and evaluation scripts are implemented and used in the preliminary experiments; the code is version-controlled, configurations are archived, and the evaluation chain has a synthetic self-test. The remaining experiments fit within the available single-GPU compute.

## 5.12 Risks and mitigation

The main risk is a negative 27→1 result; the interpretation uses the four gain bands, so it is a statement about the coarse field's information content, not a method failure. The single-month training period is addressed by testing YSU transfer and strong-wind cases. Sparse vertical observations are handled by using d04 truth for main evaluation and the sounding as an independent anchor, not a training signal. Intermittent collapse is handled by the lower learning rate and periodic model saving. The 23-versus-40-level question is handled by the stored 40-level archive and a planned sensitivity run. Ensemble under-dispersion is handled by the EDM model, rank histograms, and post-hoc calibration if the spread–skill ratio remains below one.

# 6. Progress Related to This Proposed Study

## 6.1 Data and evaluation protocol

The fine d04 was extracted every 10 minutes on the native C grid, giving 4,464 frames per scheme (8,928 files, 44 GB); the coarse d02 was extracted hourly, giving 744 frames per scheme (1,488 files, 18 GB). The archives are paired at the top of each hour, and the five intermediate fine frames are retained for the temporal experiments. The eta check against the WRF configuration deviates by at most 2.9 × 10⁻⁸, and the point-by-point comparison with wrfout is zero. The target uses 23 mass levels and 24 W interfaces; the archive stores 40 mass levels and 41 interfaces, so a 40-level sensitivity run can be performed without re-extraction. The AGL operator's round-trip error is 0.146 m s⁻¹ for U and 0.155 for V, about 11% of the 1.31 m s⁻¹ signal, small relative to the task error of about 31%.

Truth diagnostics bound what any method can recover. Power spectra of all four domains steepen at about 7Δx: d01 from −2.34 to −3.72, d02 from −2.60 to −3.91, d03 from −2.05 to −4.02, and d04 from −2.31 to −4.09. The target therefore contains little reliable power below about seven grid intervals, and a model that produces more small-scale structure than truth is not necessarily better. MYJ–YSU differences are large enough that the schemes are not interchangeable: near-surface wind RMSE 1.39 m s⁻¹ (P95 2.03), PBLH difference 90.7 m, friction-velocity RMSE 0.115 m s⁻¹. Development is fixed to MYJ; YSU is reserved for the transfer experiments.

## 6.2 Input variables and residual output

The input-variable experiments compared direct and residual output and then added variables one at a time. The direct baseline is 1.311 m s⁻¹, and 13 of 15 direct models are worse than bicubic (1.162). The residual baseline reaches 0.963 (−27%), and all 13 residual models beat bicubic (1.1617). The direct model must predict the full field, including the large-scale drift already in the coarse input; the drift error accumulates over eleven Euler steps to about 0.85 m s⁻¹. The residual model removes the drift and learns only the increment.

The residual models show that added variables do not help. The compact set V*—coarse U/V on 23 levels, coarse z_agl, coarse log z0, cos(SZA), and fine geometry—is best or indistinguishable from best. Adding MOST is neutral (0.9731 versus 0.9634); adding θ is slightly worse (+0.9%, significant); urban roughness (+7.9%), urban-plus-vegetation (+8.1%), height difference (+11.6%), coordinates (+8.3%), W (+12.1%), and PH (+14.3%) all degrade the score. Coordinates are the most striking: they degrade RMSE by 8.3%, significantly, because the network memorizes training-month geography instead of learning a transferable mapping. This motivates the decision not to input coordinates. W is one third of the target channels but contributes 68% of the unweighted L1 loss; later experiments down-weight W to 0.5, and the primary metric is on the horizontal vector.

## 6.3 Loss functions and physical constraints

A 15-experiment loss study with the UNet, V*, residual output, and model-level supervision gives L1 0.9601; spectral 1.0118 (+5.2%), L2 1.0213 (+6.1%), vorticity warm-start 1.0021 (+4.2%), divergence warm-start 1.0460 (+8.6%), and extremum 1.1175 (+15.7%). The extremum-weighted model pushes predictions toward the tails, but point accuracy collapses to the coarse-field level; emphasizing tails can improve tail statistics while degrading the bulk.

The divergence-constrained model is instructive. At training time the hinge acts on the single-step prediction, and a probe shows 42.7% of predicted divergence exceeds τ, with P95/τ = 3.95. At sampling time the exceedance fraction is 1.5% and P95 is 5.5 × 10⁻⁴ s⁻¹, close to truth 4.9 × 10⁻⁴ s⁻¹. The constraint does not correct a large bias; it suppresses high-frequency estimator noise, which is why the +8.6% RMSE cost is not matched by a proportional physical gain.

The loss study also found intermittent training collapse: about half of the runs jump from 0.11–0.13 to 0.27–0.30 between epochs 7 and 51, without NaN, and can recover; patience 40 can terminate a run that would have converged. Lowering the learning rate from 5 × 10⁻⁴ to 2 × 10⁻⁴ fixes it: a 147-epoch run is stable at 0.9574, indistinguishable from 0.9601. Runs stopped early in the input ablation should be read as lower bounds, not converged comparisons; the V* conclusion is unaffected.

## 6.4 Supervision space and architecture

The supervision study fixed the UNet, V*, pure L1, residual output, and learning rate 2 × 10⁻⁴, changing only the loss space. Model-level is 0.9574; AGL-only 0.9383 (−2.0%, not significant); low-level weighting 0.8904 (−7.0%, significant); dual-space 0.8697 (−9.2%, CI [−0.1030, −0.0721]). Shear falls from 0.00885 to 0.00704 (−20.5%, CI [−0.00201, −0.00164]). The ordering is monotonic: moving the loss toward delivery improves AGL skill, and dual-space is best.

**Table 2. Supervision-space comparison (144-h test set; 10–500 m AGL; 8 shear pairs).**

| Supervision | AGL vector RMSE (m s⁻¹) | Δ vs model-level | 95% CI | Shear RMSE (m s⁻¹ m⁻¹) | Δ shear | 95% CI |
|---|---|---|---|---|---|---|
| Model-level (baseline) | 0.9574 | — | — | 0.00885 | — | — |
| AGL only | 0.9383 | −2.0% | [−0.0444, +0.0046] | 0.00798 | −9.9% | [−0.00099, −0.00077] |
| Model-level + low-level weighting | 0.8904 | −7.0% | [−0.0878, −0.0475] | 0.00741 | −16.4% | [−0.00174, −0.00117] |
| Dual-space | 0.8697 | −9.2% | [−0.1030, −0.0721] | 0.00704 | −20.5% | [−0.00201, −0.00164] |

The three-seed check tempers this: 0.8697 (−9.2%), 0.9573 (−0.01%, not significant), 0.9041 (−5.6%), mean −4.9%. Shear is consistent (−20.5%, −13.7%, −14.5%), and the 10-m level improves in every seed. The AGL gain is real but seed-sensitive; shear is robust. Decomposition attributes 76% to low-level weighting (−0.0670 of −0.0876) and 24% to spatial alignment (−0.0206, CI [−0.0299, −0.0112]). The dual-space model does not degrade the 500–700 m AGL levels, while low-level weighting alone degrades at 500 and 700 m (+0.046, +0.034)—the strongest argument for dual-space. The gain holds across surface types: at 10–100 m, baseline RMSEs for steep-urban, steep-rural, flat-urban, flat-rural are 1.2605, 1.2850, 1.0447, 0.9054; dual-space 1.1201, 1.1778, 0.9354, 0.7967 (−8.3% to −12.0%).

The architecture study compared six models against the 16-member SI ensemble baseline (0.9420). Deterministic 79.26M regression: 0.8277 (−12.1%, CI [−0.1853, −0.0520]); second seed 0.8215 (−12.8%); regression+EDM 0.8715 (−7.5%, CI [−0.1418, −0.0076]); 19.01M SwinIR 0.9981 (+5.9%); 19.87M UNet 1.0596 (+12.5%).

**Table 3. Architecture and capacity comparison (144-h test set; 10–500 m AGL).**

| Model | Parameters | AGL vector RMSE (m s⁻¹) | Δ vs baseline | 95% CI | Shear RMSE (m s⁻¹ m⁻¹) | Δ shear |
|---|---|---|---|---|---|---|
| SI ensemble, N = 16 (baseline) | 79.26M | 0.9420 | — | — | 0.00960 | — |
| Deterministic regression | 79.26M | 0.8277 | −12.1% | [−0.1853, −0.0520] | 0.00809 | −15.7% |
| Regression, second seed | 79.26M | 0.8215 | −12.8% | [−0.1839, −0.0649] | 0.00803 | −16.4% |
| Regression + EDM | 79.26M + ε | 0.8715 | −7.5% | [−0.1418, −0.0076] | 0.00948 | −1.3% |
| SwinIR | 19.01M | 0.9981 | +5.9% | [+0.0356, +0.0788] | 0.00843 | −12.2% |
| Small UNet | 19.87M | 1.0596 | +12.5% | [+0.1059, +0.1301] | 0.01141 | +18.8% |

Capacity matters: 19.87M UNet 1.0596 versus 79.26M SI 0.9420, an 11.1% gain. Architecture matters at fixed capacity: 19.01M SwinIR is 5.8% better than 19.87M UNet with fewer parameters. And 79.26M UNet is 5.6% better than SwinIR, so capacity is first-order and architecture second-order. Per parameter SwinIR wins; absolute skill favors the larger UNet.

Shear adds nuance: regression improves all eight layer pairs (−15.2% at 10–30 m to −7.1% at 300–500 m); SwinIR improves the four pairs below 100 m (−13.5%) but only −2.0% above 100 m and degrades 300–500 m by 3.7%. Global attention captures near-surface texture but preserves the upper-level gradient poorly; the convolutional bias is better matched to vertical structure.

The ensemble ranking differs. UNet-SI spread 0.596, CRPS 0.363; SwinIR spread 0.461, CRPS 0.399. Both are under-dispersed: spread–skill 0.61–0.69 and 0.49–0.50. Rank histograms are U-shaped (UNet-SI first/last bins +54.4%/+96.7%; SwinIR +105.9%/+217.9%); mean ranks 8.55 and 9.00 against ideal 8. The 150–300 m layer is most under-dispersed (0.55–0.57). Spread contains information: Spearman with hourly RMSE is 0.734 for UNet-SI and 0.576 for SwinIR.

EDM is the best probabilistic model: CRPS 0.3384, 6.8% better than UNet-SI; spread–skill 0.87–0.91; mean rank 7.09 (slightly over-dispersed). But point RMSE is 0.8715, worse than regression 0.8277, and shear improvement is only −1.3%; on 31 July its bias is 0.105 versus 0.043 for regression. EDM is a distributional model, not a point model.

The learned advantage is largest near the surface and decreases with height: RMSE reduction relative to interpolation is 29.9% at 10 m, 18.1% at 500 m, and 14.2% at 1 km. Deterministic sampling at 1 km is 1.5% worse than the baseline, while the ensemble and SwinIR are 6.3% and 3.5% better. This is consistent with physics: the coarse field contains more information about the free atmosphere than about the surface layer. Height-band sensitivity confirms identical ranking for 10–100, 10–300, 10–500, and 10–1000 m (regression −11.8% to −12.4%, SwinIR +5.9% to +6.5%).

The comparison is fair to the ensemble baseline. The same weights sampled deterministically give 0.9574, while the 16-member ensemble mean gives 0.9420, a 1.6% advantage from averaging. The regression's −12.1% is therefore measured against a baseline already stronger than a single deterministic sample; the thesis reports both numbers so the reader can see the averaging effect.

## 6.5 Implications for the thesis

The results support a two-product design: deterministic regression for point accuracy (12.1% better than the ensemble baseline, shear improved at every layer pair, stable across seeds), and EDM for the distribution (lowest CRPS, best-calibrated spread, weaker point RMSE and strong-wind bias). The natural next step is a regression-plus-EDM model trained with dual-space supervision, which will be evaluated in the cross-resolution and temporal experiments.

The main open questions are the seed sensitivity of the AGL gain, the 23-versus-40-level sensitivity, ensemble calibration (the SI and SwinIR ensembles are under-dispersed and EDM is slightly over-dispersed), and whether 27→1 yields a positive envelope or an information-content limit.

# 7. Preliminary Chapter Outline of the Thesis

The thesis is organized into seven chapters. The first two establish the problem and the data; the middle three present the method and its evaluation; the last two synthesize results and state limits. The outline follows the work packages in Section 4.2, so each chapter corresponds to a coherent set of experiments rather than a chronological log.

## Chapter 1 Introduction



### 1.1 Background: the low-altitude economy and the need for 3D wind
### 1.2 Dynamical, statistical, and machine-learning downscaling
### 1.3 Scientific questions, objectives, and contributions
### 1.4 Thesis structure

## Chapter 2 Data, Variable System, and Evaluation Framework



### 2.1 Study domain and WRF simulation
### 2.2 Native-grid data engineering and the AGL operator
### 2.3 Variable system and data provenance
### 2.4 Evaluation protocol, baselines, and statistical tests
### 2.5 Truth diagnostics: spectra, divergence, and boundary-layer sensitivity

## Chapter 3 Model-Level Downscaling Baseline and Input Conditions



### 3.1 Direct versus residual output
### 3.2 Input ablation and the compact variable set V*
### 3.3 Error decomposition: drift, W dominance, and the limits of added variables
### 3.4 Implications for the 3D target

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
