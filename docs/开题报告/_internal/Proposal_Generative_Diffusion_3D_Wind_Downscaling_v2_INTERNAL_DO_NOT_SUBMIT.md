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

The low-altitude economy—unmanned logistics, urban air mobility, inspection, and emergency response—operates mainly below 1 km above ground level (AGL), where wind shear, gusts, and turbulence affect safety and route planning. Operational services need three-dimensional (3D) wind at kilometer horizontal resolution and minute-scale update, but neither global nor regional models provide it at an affordable cost. A 1-km Weather Research and Forecasting (WRF) simulation costs two to three orders of magnitude more than its 9-km driver, and most machine-learning (ML) downscaling studies target a single near-surface or pressure-level wind component. The choice of where the accuracy loss is evaluated—on the native model levels or on the AGL delivery levels—has not been treated as a design variable.

This thesis develops a generative diffusion framework that downscales 9-km WRF fields to 1-km 3D wind on the native Arakawa C grid and delivers 11 AGL levels from 10 to 1000 m. It combines a residual stochastic-interpolant diffusion model with a 79.26M-parameter U-Net, a differentiable AGL layer for dual-space supervision, and a compressible divergence constraint on the native staggered grid. Phases 0–3 are complete. A 28-run input ablation identifies a compact variable set; a 15-run loss study selects pure L1 and documents clean negative results; dual-space supervision reduces AGL vector RMSE by 9.2% in the primary seed (seed-dependent) and vector shear RMSE by 20.5% (consistent across seeds); and a six-arm study shows that a deterministic 79.26M U-Net reaches 0.8277 m s⁻¹ (−12.1% against the ensemble baseline), while a regression-plus-EDM arm achieves the best CRPS (0.3384). The remaining work quantifies skill degradation across 27→1 and 3→1 gaps, extends the model to 10-minute output, and anchors it against soundings and surface observations.

**Keywords:** low-altitude wind; 3D downscaling; diffusion model; WRF; dual-space supervision; above ground level; Shenzhen

# 2. Proposed Scientific Problem and Significance

## 2.1 The operational gap

Low-altitude operations share a meteorological dependency: the wind in the first kilometer of the atmosphere. Unmanned aircraft are sensitive to gusts and to the vertical shear encountered during climb and descent; urban air mobility needs route-level wind inside street canopies and above rooftops; inspection and emergency missions need nowcasting of wind shifts in complex terrain and coastal zones. The most restrictive layer is the lowest few hundred meters, where take-off, landing, and safety margins are concentrated. A useful product must be 3D, resolve the 1-km scale of local terrain and coastline, and update at minute scale rather than at the 6-hour cadence of global analyses.

Numerical weather prediction has improved steadily (Bauer et al., 2015), but the improvement is largest at synoptic scales. Global reanalyses provide about 25-km fields hourly; regional models provide 1–3 km fields at hourly or 3-hourly cadence and at a cost that rules out routine high-resolution ensembles. The gap is both spatial and temporal, and it is largest near the surface, where the lowest model level is far above a drone, and in the vertical, where a single 10-m value cannot describe the shear during a climb.

## 2.2 Why existing approaches are not sufficient

Dynamical downscaling is the reference method: a regional model is nested in a coarse analysis, and the response to terrain, land–water contrast, and urban surfaces is simulated explicitly. It is physically defensible, but a 1-km simulation costs two to three orders of magnitude more than its 9-km driver, and the cost grows with vertical refinement or an ensemble. It also requires case-by-case configuration—nest placement, spin-up, boundary-layer scheme, urban canopy, boundary-update frequency—and long integrations drift unless reinitialized. These properties suit case studies and training-data generation, not a 10-minute city-scale update.

Statistical downscaling is cheap and interpretable, but it assumes a stationary, approximately linear relation between large-scale and local variables. That assumption is weak for wind, where terrain, land–water contrast, and boundary-layer processes are not linear functions of the coarse state. Statistical methods also produce smooth fields: they reproduce the mean and variance of the training period but not the intermittent small-scale structures that dominate gusts and shear.

ML downscaling has advanced rapidly, but three limitations recur. First, most studies target a 2D field, usually 10-m wind speed, or a few pressure levels; a 10-m map does not describe the vertical structure a vehicle experiences, and pressure levels are not the native representation of the regional model. Second, the target space is treated as an implementation detail: training on native levels weights each level by its grid-point count and mass thickness and interpolates afterward, while training on AGL levels optimizes the delivered product but may lose native structure. These are different optimization problems, and there is no systematic evidence on which is better for a 3D low-altitude product. Third, physical consistency is often imposed after training or evaluated qualitatively; a field can look realistic while violating mass continuity on a staggered grid.

## 2.3 The scientific problem

The thesis is organized around one question: **how should a generative model be designed so that its 3D wind output is accurate on the native model grid, consistent with the model's physics, and skillful on the AGL levels that low-altitude operations use?** This decomposes into four sub-problems.

**(P1) Target-space design.** A 3D model must represent U, V, and W on the native Arakawa C grid, where the components live on different staggered positions and W lives on vertical interfaces, and it must deliver a common AGL grid. The mapping between the two is a linear operator with fixed weights. Should the accuracy loss be computed before or after this operator, and can a dual-space loss retain both advantages?

**(P2) Physical consistency on the native grid.** Mass continuity is a differential constraint. On a staggered grid it must be discretized with the same stencil that defines the model's divergence and applied in physical units with a density consistent with the terrain-following coordinate. A constraint imposed on the wrong grid or with the wrong density is a smoothing prior, not a physical constraint.

**(P3) Skill across resolution gaps.** A model trained on a 9→1 km pair may not transfer to 27→1 km, because the coarse field contains less fine-scale variance. The relation between the coarse–fine variance gap and achievable skill is not well quantified. Without it, a negative result at a larger gap cannot be attributed to the method or to the information content of the input.

**(P4) Probabilistic calibration and extremes.** A generative model produces an ensemble, which is useful only if its spread is calibrated against its error. The literature repeatedly finds that diffusion models improve CRPS while remaining under-dispersive in some regimes and over-confident in others. The thesis must evaluate spread–skill consistency, rank histograms, and strong-wind behavior, not only mean accuracy.

## 2.4 Significance and scope

The methodological significance is threefold. First, the thesis treats the supervision space as an explicit design variable and provides a controlled comparison of model-level, AGL-only, low-level-weighted, and dual-space losses. This question cuts across downscaling, super-resolution, and inverse problems, and image super-resolution does not answer it because the atmospheric vertical coordinate has a non-uniform metric. Second, the thesis develops a discrete compressible divergence constraint on the native C grid and evaluates it as a physical regularizer rather than a post-hoc correction, providing a template for differential constraints on staggered geophysical fields. Third, it quantifies how skill degrades as the resolution gap increases; the coarse–fine variance decomposition gives a predictor of achievable skill that is independent of the network. This is a step toward an operating envelope for ML downscaling rather than a single-case demonstration.

The practical significance is direct: a 1-km, 10-minute, 3D wind product at a small fraction of the cost of a nested simulation would support route planning, fleet management, and risk assessment. The method can be reused for other coastal cities, and the evaluation protocol can be adopted by centers that need to certify a downscaling product.

The study is bounded. It uses one month (July 2020) over Shenzhen and the Pearl River Delta, one WRF configuration (MYJ), and the 9→1 km pair for method development, with 27→1 and 3→1 for cross-resolution analysis. The vertical target is the lowest 1 km: 23 native levels and 11 AGL delivery levels. The observational anchor is two Hong Kong surface stations and one IGRA sounding; no wind profiler or Doppler lidar is available. The thesis therefore makes claims about method behavior and internal consistency, not about operational skill in all seasons.

# 3. Current Status of International and Domestic Studies

## 3.1 Dynamical and statistical downscaling

Dynamical downscaling remains the reference. WRF (Skamarock et al., 2019) is nested in ERA5 (Hersbach et al., 2020) or an operational global forecast, and the fine-scale response to terrain, land–water contrast, and urban morphology is simulated explicitly. At 1 km the model begins to resolve sea-breeze fronts, valley flows, and urban heat island circulations, and it can be evaluated against observations in a way a learned mapping cannot. Its limitations are cost, configuration dependence, and drift. Data-driven global models (Pathak et al., 2022; Bi et al., 2023; Lam et al., 2023) have changed the coarse-input landscape but do not by themselves provide 1-km 3D wind; WeatherBench 2 (Rasp et al., 2024) has standardized global evaluation, but no comparable benchmark exists for 3D low-altitude downscaling.

Statistical downscaling—delta method, bias correction and spatial disaggregation, analog methods, quantile mapping—is cheap and widely used for climate impacts. Its stationarity and linearity assumptions are reasonable for monthly means but weak for wind, and its output is smooth, lacking the intermittent structures that dominate gusts and shear.

## 3.2 Discriminative deep learning

The first generation of deep-learning downscaling borrowed from image super-resolution: SRCNN, SRResNet, U-Net (Ronneberger et al., 2015), Uformer (Wang et al., 2022), SwinIR (Liang et al., 2021), and variants learn a coarse-to-fine mapping from paired data. Early studies focused on 10-m wind speed and showed that convolutional networks outperform bilinear or bicubic interpolation on standard metrics.

Ericson et al. (2025) downscaled ECMWF-IFS fields from about 9 km to 1 km over Switzerland and compared SRCNN, SRResNet, DeepRU, ViT, Uformer, and Windflow-SRnet. The best model achieved a mean absolute error of 0.99 m s⁻¹ versus 1.52 m s⁻¹ for linear interpolation, a reduction of about 35%; the Uformer family was strongest, and cross-terrain generalization was limited. The study establishes a fair baseline and shows that architecture matters less than the input and training distribution.

Discriminative models have two structural limitations here. They produce a conditional mean and are therefore smooth by construction, and they are usually trained on a single-level or 2D target. Extending them to 3D is not just adding channels: the vertical coordinate has a non-uniform metric and the three wind components are coupled by continuity.

## 3.3 Generative models: GANs and diffusion

GANs were the first generative approach to atmospheric super-resolution. Stengel et al. (2020) used an adversarial loss to generate high-resolution wind and solar fields and showed better spatial structure than a pixel-wise network. Benton et al. (2025) extended the idea to a three-level cascade and produced a 24-year, 2-km, 5-minute wind resource dataset for Ukraine from ERA5 at 30 km, using the North American Wind Toolkit as supervision; the dataset reproduces the dynamical downscaling at about two orders of magnitude lower cost. The study is notable for using real coarse–fine pairs rather than synthetically coarsened data, which removes a common optimistic bias. Dettling et al. (2025) trained a compound GAN to map about 1-km mesoscale fields to 30-m turbulence over complex terrain, generating a 90 × 180 km domain in seconds on one GPU; the target is a distribution, and the evaluation is distribution-based. Kurihana et al. (2023) applied a physics-informed pixel-wise self-attention GAN to a 3D wind field with eight near-surface levels, upscaling by a factor of nine and reducing cost relative to LES by about 89.7 times; it is a preliminary prototype but shows that a 3D target is tractable and that the vertical axis needs dedicated architectural treatment.

Diffusion models are now the strongest generative approach for atmospheric downscaling. The DDPM of Ho et al. (2020) and the score-based formulation of Song et al. (2021) learn to reverse a noising process; EDM (Karras et al., 2022) provides a clean preconditioning and sampling framework; and the stochastic-interpolant (SI) formulation of Albergo and Vanden-Eijnden (2023) generalizes the idea to a continuous-time interpolation between coarse and fine states, which is convenient when the coarse field is a conditional input.

The most direct precedent is CorrDiff. Mardani et al. (2025) combined a deterministic U-Net for the conditional mean with an EDM model for the residual and downscaled ERA5 at 25 km to WRF at 2 km over Taiwan (12.5×). It improved CRPS, spectra, and the representation of fronts and typhoons relative to regression and interpolation, required about 12 sampling steps, and was about two orders of magnitude faster and three orders more energy-efficient than a 928-core WRF simulation; ensemble calibration remained unresolved. Sun et al. (2026) adapted the framework to a Chinese domain at 3 km, using CMA-GFS and a data-driven global model as coarse inputs and extending the target to six pressure levels. The downscaled fields were competitive with CMA-MESO, and the familiar division recurred: regression was better on point-wise MAE, diffusion on CRPS and small-scale realism.

## 3.4 Three-dimensional, urban, and domestic work

The 3D wind literature is smaller but growing. Kurihana et al. (2023) is the clearest precursor, although its domain is idealized and its target is limited to eight levels. U3DWind (Zhou et al., 2026) provides a GPU-accelerated lattice-Boltzmann LES dataset for Beijing, Shanghai, Guangzhou, Shenzhen, and Hong Kong at 10-m spacing, with 720 stationary scenarios and five urban air mobility tasks; reconstructing a full field from sparse sensors is mathematically isomorphic to downscaling. Its limitation is that the LES is driven by idealized or prescribed boundary conditions and does not represent the full synoptic-to-local coupling. Wu et al. (2025) approached the problem from turbulence physics, pretraining a library of SRGAN experts on a single direct numerical simulation, indexing them by the Taylor microscale, and reconstructing small-scale turbulence in unseen flows without target-domain training. The result demonstrates zero-shot generalization across Reynolds numbers and boundary-layer types, but the method is not directly applicable to the mesoscale-to-local problem, where the coarse field contains deterministic terrain forcing rather than a stationary cascade.

China has both the operational need and the modeling infrastructure. CMA-GFS provides global forecasts at about 25 km and CMA-MESO regional forecasts at about 3 km; the low-altitude economy is a strategic sector, and Shenzhen is a pilot city for drone logistics and urban air mobility. The surface network is dense—automatic weather stations, wind towers, and boundary-layer profilers in some districts—but vertical profiles remain sparse: two soundings per day at a limited number of sites, with no routine Doppler lidar or wind profiler over the urban core. Chinese ML downscaling has followed the international trend toward 10-m wind or 2D surface fields. Sun et al. (2026) is the most directly relevant application, and U3DWind (Zhou et al., 2026) the most relevant 3D dataset, but it is an LES benchmark rather than a synoptic downscaling system. To our knowledge, no published study has combined a WRF-native 3D target, an AGL delivery grid, a systematic comparison of supervision spaces, and a native-grid physical constraint in one framework.

## 3.5 Five gaps and the positioning of this thesis

The literature leaves five gaps. **G1 (target dimensionality):** most ML downscaling produces 2D near-surface fields or a few pressure levels; a 3D field on the native grid, with W on interfaces and U/V on staggered faces, is rare. **G2 (target space):** 3D studies usually train on pressure levels or a regridded Cartesian product, outside the terrain-following eta space where the model's physics and mass continuity are defined. **G3 (supervision space):** the choice between model-level and AGL supervision has not been isolated as a design variable, and there is no controlled comparison of whether a dual-space loss can retain both. **G4 (physical consistency):** physics-informed losses are often post-hoc corrections or soft penalties on derived diagnostics; a constraint discretized on the native staggered grid, with density consistent with the terrain-following coordinate and a threshold calibrated from truth, is uncommon. **G5 (cross-resolution and calibration):** the relation between the coarse–fine variance gap and achievable skill is not quantified, and ensemble calibration is usually reported as an open problem rather than a measured property.

**Table 1. Positioning of representative downscaling studies.**

| Study | Region | Coarse → fine | Target | Native grid | Supervision | Physics |
|---|---|---|---|---|---|---|
| Benton et al. (2025) | Ukraine | ERA5 30 km → 2 km, 5 min | 3D wind resource fields | No (reanalysis grid) | Pixel + adversarial | Content loss, bias correction |
| Dettling et al. (2025) | Complex terrain (US) | ~960 m → 30 m | 3D turbulent wind | No (LES grid) | Distribution-level GAN | Terrain conditioning |
| Ericson et al. (2025) | Switzerland | IFS 9 km → 1 km | 10-m wind speed | No | Pixel-wise regression | None |
| Kurihana et al. (2023) | Idealized | 900 m → 100 m | 3D wind, 8 levels | No | Adversarial + attention regularization | Vertical self-attention |
| Mardani et al. (2025) | Taiwan | ERA5 25 km → 2 km | Surface + pressure levels | No | Regression + EDM residual | None |
| Sun et al. (2026) | China | 25 km → 3 km | 6 pressure levels | No | Regression + EDM residual | None |
| Zhou et al. (2026) | 5 Chinese cities | LES at 10 m | 3D urban wind | LES only | Benchmark tasks | CFD |
| **This thesis** | **Shenzhen** | **WRF 9 km → 1 km** | **23 native levels + 11 AGL** | **Yes (Arakawa C)** | **Model-level, AGL, dual-space** | **Compressible divergence on native grid** |

The table makes the contribution visible: this is not another downscaling experiment but a controlled study of how the target space, the supervision space, and the physical constraint interact when the product is a 3D low-altitude wind field.

# 4. Specific Contents, Objectives and Key Scientific Problems

## 4.1 Overall objective

The objective is to develop and evaluate a generative diffusion method that produces 1-km 3D wind from 9-km WRF fields, delivers it on an AGL grid suitable for low-altitude operations, and remains physically consistent and probabilistically calibrated. The method is developed on the Shenzhen case, where complex terrain, a rugged coastline, and a dense urban canopy produce a wind field that is both scientifically interesting and operationally relevant.

The objective is method-plus-evaluation rather than a single accuracy number. A system that is accurate on average but under-dispersed, physically inconsistent, or transferable only to the training month is not a solution. The thesis therefore treats accuracy, calibration, physical consistency, and cross-resolution behavior as four co-equal evaluation axes.

## 4.2 Research contents

The work is organized into four work packages.

**WP1. Data, variable system, and evaluation protocol.** Build the native-grid archive for the fine and coarse domains, define the variable set and normalization, implement the AGL operator, freeze the split, and establish the evaluation protocol before any model comparison. Complete (Phase 0).

**WP2. Generative 3D downscaling: architecture, supervision space, and physical constraint.** Compare direct and residual output, ablate input variables, select the data loss, compare UNet, SwinIR, and EDM, introduce the differentiable AGL layer and dual-space loss, and implement the native-grid divergence constraint. Complete at the level of the main pre-registered comparisons (Phases 1–3); a secondary ablation review remains.

**WP3. Cross-resolution and temporal downscaling.** Quantify how skill degrades when the coarse input is 27 km or 3 km instead of 9 km, test a multi-scale joint model and a cascade, and extend the method from hourly to 10-minute output using the five intermediate fine frames already archived. This is the immediate next step (Phases 4–5).

**WP4. Generalization, robustness, and observational anchoring.** Test MYJ↔YSU transfer and eta-coordinate mismatch, validate against surface stations and the IGRA sounding, and analyze representative cases. This completes the thesis (Phase 6).

## 4.3 Key scientific problems

**K1. How does the choice of supervision space change the accuracy and physical structure of a 3D downscaled wind field?** The comparison is model-level only, AGL only, model-level with low-level weighting, and dual-space. Evaluation is on the AGL delivery grid, but native-level accuracy and vertical structure will also be reported, because a gain on the delivery grid that costs the native field is not a gain for a 3D product.

**K2. Can a compressible divergence constraint on the native C grid improve physical consistency without unacceptable accuracy loss, and what does it actually act on?** The constraint is applied to the single-step prediction in physical units. The diagnostic question is whether it reduces a physical bias or merely suppresses estimator noise; the Phase 2 probe, comparing output and truth divergence, is the basis for the answer.

**K3. How does downscaling skill depend on the coarse–fine variance gap, and can the gap predict achievable skill?** The 27→9, 9→3, 3→1, and 27→1 pairs provide a controlled sequence. The gap fraction—the fine-scale variance not explained by the coarse field—is computed independently of any model and can serve as a predictor. The test is whether the relative gain over interpolation follows the gap rather than the nominal scale ratio.

**K4. How well calibrated is the generative ensemble, and where does it fail?** The evaluation compares CRPS, spread–skill, and rank histograms across the SI, EDM, and SwinIR ensembles. The diagnostic question is whether under-dispersion is a constant scale error or regime-dependent, for example on strong-wind days or in the upper part of the 10–500 m layer. A method that is accurate on the mean but over-confident in those regimes is not suitable for operational risk assessment.

## 4.4 Hypotheses and success criteria

The thesis is organized around four hypotheses, stated with the evidence that would support or falsify them, so that results cannot be reinterpreted after the fact.

**H1. Dual-space supervision improves AGL skill without degrading native-level skill.** Success: at least 5% reduction in AGL vector RMSE relative to model-level supervision, with no more than a 2% increase in native-level RMSE. Preliminary evidence: −9.2% AGL RMSE and −20.5% shear RMSE, with no degradation at 500–700 m AGL in the single-seed comparison; the native-level check itself remains to be run. The hypothesis is supported but not yet confirmed across seeds.

**H2. A native-grid divergence constraint reduces the divergence residual at a measurable accuracy cost, and the cost is attributable to noise suppression rather than physical bias.** Success: at least 20% reduction in the 95th percentile of output divergence, a quantified RMSE cost, and a probe showing that the unconstrained output divergence is already close to truth. Preliminary evidence: the divergence arm reduced P95 by 9.7% and the exceedance fraction by 16.5% at a +8.6% RMSE cost; the probe showed unconstrained output divergence of 5.5 × 10⁻⁴ s⁻¹ versus truth 4.9 × 10⁻⁴ s⁻¹. This supports the noise-suppression interpretation, not a claim of improved accuracy.

**H3. Skill degradation across resolution gaps is predicted by the coarse–fine variance gap, not by the nominal scale ratio.** Success: the relative gain over interpolation is ordered by the gap fraction, and the 27→1 case follows the pre-registered bands. The gap fractions are 2.6% (27→9), 20.4% (9→3), 15.8% (3→1), and 55.7% (27→1). The non-monotonicity between 9→3 and 3→1 is itself a result: the gap is not a simple function of the scale ratio.

**H4. A regression-plus-EDM model improves distributional metrics relative to a deterministic regression and a GAN, but does not improve point RMSE or shear; calibration remains incomplete.** Success: lower CRPS than the alternatives, a spread–skill ratio closer to one, and a documented residual under-dispersion. Preliminary evidence: EDM achieves the best CRPS (0.3384) but a higher RMSE (0.8715) than regression (0.8277) and a shear improvement of only −1.3%; its spread–skill ratio is 0.87–0.91 and its mean rank is 7.09.

## 4.5 Deliverables and boundaries

The thesis will produce two journal papers—one on the method (Phases 0–3: 3D target, supervision space, native-grid constraint, and clean negative results) and one on the application and evaluation (Phases 4–6: cross-resolution envelope, temporal downscaling, observational anchoring)—plus an open, reproducible codebase and a prototype that produces a 1-km, 10-minute, 11-level AGL wind field from a coarse WRF input. A patent application on the differentiable AGL interpolation layer and dual-space supervision will be submitted before the method paper is published; a software copyright will cover the implementation.

The thesis does not attempt an operational forecast system, observation assimilation, or all-season coverage. It does not claim that a model trained on July 2020 generalizes to winter or another city without retraining, and it does not resolve meter-scale turbulence: the target is the 1-km, 10-minute field, and the smallest resolved scales are those the WRF simulation contains. These boundaries define the claims the thesis will and will not make.

# 5. Proposed Research Plan and Feasibility

## 5.1 Study area and simulation

The domain is Shenzhen and the surrounding Pearl River Delta, where low-altitude operations are expanding and the wind is shaped by a complex coastline, a mountain range to the east, a dense urban canopy, and the South China Sea monsoon. July 2020 is chosen because it contains synoptic southwesterly flow, strong daytime sea-breeze circulations, convective outflows, and a typhoon-influenced strong-wind episode near the end of the month. It is not a climatological sample; it is a controlled testbed in which the same synoptic sequence is available at four resolutions.

The simulation uses WRF-ARW v4 (Skamarock et al., 2019) with four one-way nests at 27, 9, 3, and 1 km (d01–d04). The 1-km nest covers the Shenzhen–Hong Kong–Dongguan core and adjacent coastal waters. The vertical grid has 61 levels, with the lowest 20 mass levels below 1 km and 40 below 2 km. The MYJ boundary-layer scheme (Janjić, 1994; Mellor & Yamada, 1982) is used for development; a parallel YSU simulation is reserved for the Phase 6 transfer test. The run produces 744 hourly coarse frames; the 1-km nest is saved every 10 minutes, giving six frames per hour and 4,464 frames per scheme. The archive contains 8,928 fine files (about 44 GB) and 1,488 coarse files (about 18 GB), with 744 hourly pairs for the spatial experiments and five intermediate fine frames per hour for Phase 5. The month provides 528 training hours, 72 validation hours, and 144 test hours; the test blocks include both a quiescent period and the strong-wind episode.

## 5.2 Native-grid data and variables

The data are stored on the native Arakawa C grid rather than a regridded Cartesian product. In the C grid, U lives on the west–east faces, V on the north–south faces, and W on the vertical interfaces; the components are not collocated, and the discrete divergence operator is defined on this staggered arrangement. Regridding to a collocated product before training would destroy the structure the physical constraint is designed to respect.

The fine-grid shapes are 40 stored mass levels for U and V, 41 interfaces for W, and 100 × 121 horizontal points after the native faces are placed on a common canvas. The training target uses the lowest 23 mass levels—20 below 1 km plus three background levels—and the corresponding 24 W interfaces. The target tensor has 72 channels: 23 U, 23 V, 24 W, and 10-m U and V. The input has 146 channels: 74 condition channels and the 72-channel coarse state. The canvas is assembled by placing each staggered field on the common grid and folding the vertical dimension into channels; the virtual edge row and column are filled by replication, and the loss is evaluated only on valid points.

The coarse-to-fine mapping uses a precomputed four-point regridding operator (nearest source node plus inverse-bilinear weights), built once from the WRF coordinates and reused for every field and experiment. It is constructed separately for the mass, U, V, and W grids, so the coarse field is mapped to the same staggered positions as the fine target. Coordinate reconstruction error is 0.13 m in latitude and 1.13 m in longitude, with no invalid points. The eta-coordinate check shows a maximum deviation of 2.9 × 10⁻⁸ between the archive and the namelist, and the point-by-point comparison with the original wrfout files shows a maximum deviation of zero.

Normalization is performed separately for the coarse and fine archives, using statistics from the training blocks only. U and V have zero mean and a per-level standard deviation, sharing one scale per level; W is normalized independently. Log roughness length and log AGL height are normalized as log quantities, and the MOST variables are transformed first (RMOL to z/L and a signed logarithm; UST and PBLH logged). 2D static fields use domain-wide statistics; time encoding and cos(SZA) are not normalized. The normalization file is saved with the model so inference is reproducible.

The AGL operator interpolates model-level wind to 11 target heights—10, 30, 50, 70, 100, 150, 200, 300, 500, 700, and 1000 m—using linear interpolation in ln z with per-pixel weights from the 1-km static z_agl. The 10-m level is anchored to U10/V10 rather than the lowest mass level, which is typically tens of meters above the surface. The same operator is used in training, evaluation, and loss. The round-trip error is 0.146 m s⁻¹ for U and 0.155 m s⁻¹ for V, with 95th percentiles of 0.300 and 0.319 m s⁻¹; against a same-frame signal RMS of 1.31 m s⁻¹ this is about 11%, small relative to the task error of about 31%.

The split is defined on ten continuous blocks. Validation uses block 0 (1–3 July), test uses block 5 (16–19 July) and block 9 (30–31 July), and training uses the remaining blocks: 528 h, 72 h, and 144 h, or 71.0%, 9.7%, and 19.4%. The held-out blocks are not adjacent, reducing the risk that autocorrelation inflates the test score. The split file is frozen and shared by every experiment.

The variable set is the result of the Phase 1 ablation: coarse U and V on 23 levels, coarse z_agl on 23 levels, coarse log z0, cos(SZA), and fine-grid static geometry (terrain height and per-level z_agl). The target is fine U, V, and W plus 10-m wind. The residual output is the fine field minus the coarse field regridded to the fine grid; the model learns the increment the coarse field cannot represent. Several variables were constructed by the project, and the distinction is stated explicitly in Table 2.

**Table 2. Provenance of the input variables.**

| Variable | Provenance | Construction and validation |
|---|---|---|
| Coarse U, V, W, θ, PH, surface fields | Provided (WRF d02 archive) | Extracted from wrfout on the native C grid; eta consistency checked to 2.9 × 10⁻⁸ |
| Fine U, V, W, U10, V10 | Provided (WRF d04 archive) | Extracted every 10 min on the native C grid; shapes checked against the WRF grid |
| Terrain height (HGT) | Provided (WRF static) | Used as the reference for z_agl and the AGL operator |
| Per-level z_agl | Derived | PHB/g − HGT, not PH; the algorithm is prescribed by the advisor's outline |
| Coarse log z0 (monthly) | **Constructed** | The advisor did not provide a z0 file because wrfout does not output ZNT. Reconstructed offline from the shared WPS static geography (MODIS land cover and monthly green fraction) using the Noah Z0BRD formula with VEGPARM.TBL; water surfaces use the monthly table value |
| cos(SZA) | **Constructed** | Astronomical formula at the domain coordinates and time; validated against WRF COSZEN (maximum difference 0.007; lag-1 autocorrelation 0.996) |
| Coarse 10-m wind proxy | **Constructed** | The coarse archive has no U10/V10; the lowest-level coarse wind is de-staggered to mass points and regridded; used only for the coarse 10-m channels of the residual state |
| Land-cover and green-fraction fractions | **Constructed** | Offline aggregation of the MODIS/static geography to the fine grid; static input channels |
| Dry-air density ρ | **Constructed (diagnostic)** | Hydrostatic integration of psfc and θ with qv ≈ 0 (error about 1%); used only in the divergence loss, never as a network input |

The log z0 reconstruction deserves a separate note because it is the item most likely to be questioned. The advisor's outline lists log z0 as a required input, but no z0 file was supplied and WRF does not output ZNT. The project rebuilt the field from the static geography accompanying the WRF run: MODIS land-cover classes and monthly vegetation fraction were mapped to the Noah Z0BRD formula through VEGPARM.TBL, and water points were assigned the monthly table value. The reconstruction is documented in the Phase 0 report and is reproducible from the shared static archive. It is a project-built input, not an advisor-provided product, and every report that uses it must say so.

A second clarification concerns the vertical dimension. The advisor's outline specifies “all model layers below 2 km”, which corresponds to 40 mass levels; the current experiments use 23 levels—20 below 1 km plus three background levels—because the delivered target is below 1 km and the 23-level configuration was frozen at Checkpoint A to keep training cost and channel count manageable. The archive stores both the 0–39 mass levels and the 0–40 W interfaces, so the 40-level configuration can be rerun without re-extraction. The final choice will be confirmed with the advisor, and the thesis will report the sensitivity of the main conclusions to the number of levels; all results in this report use 23 levels.

A third clarification concerns the diffusion implementation. The advisor's outline suggested PhysicsNeMo for the diffusion corrector; the project implemented it directly, with Karras preconditioning and Heun sampling in the CorrDiff two-step style, because PhysicsNeMo introduced a PyTorch dependency conflict and offered no scientific advantage. The interface is equivalent: a deterministic regression provides the conditional mean and a diffusion model learns the residual, with deterministic evaluation of the mean and ensemble evaluation of the distribution.

## 5.3 Model and training

The model is a conditional stochastic-interpolant diffusion model with a U-Net backbone: inner width 64, 79.26M parameters, 146 input channels, and a 72-channel residual output. Fine-grid static fields are injected at the middle of the encoder–decoder path, where the spatial resolution is closest to the scale of terrain and land-cover contrasts. The diffusion uses ten timesteps, corresponding to eleven Euler steps from noise to data; the small number is deliberate, because operational inference must be fast and the residual is already close to the target.

The training target is r = y − y0, where y is the fine field and y0 is the coarse field regridded to the fine grid. The model is trained with a regression loss on the conditional mean and a diffusion loss on the residual. At inference, two products are available: a deterministic product from setting the noise to zero and integrating the probability-flow ODE, and an ensemble from sampling the initial noise. The deterministic product is used for point metrics; the ensemble for CRPS, spread–skill, and rank histograms.

Training uses Adam (Kingma & Ba, 2015) with a learning rate of 2 × 10⁻⁴, early stopping with patience 40, and two seeds for the key arms. The rate is not a free parameter: a rate of 5 × 10⁻⁴ produces intermittent collapses in which train and validation losses jump from about 0.11–0.13 to 0.27–0.30 within a few epochs and then recover, without NaN; a patience of 40 can terminate a run that would have recovered. Lowering the rate to 2 × 10⁻⁴ eliminated the collapse in a 147-epoch run and produced 0.9574, statistically indistinguishable from the 0.9601 stable baseline. A result obtained at the higher rate may therefore be a lower bound rather than a converged value; the thesis reports the learning rate for every arm.

The compute budget is modest: 482.71 GPU hours across 125 jobs from 17 July to 31 October 2026, including 90.73 hours for the Shenzhen experiments, 233.34 for Phases 0–1, 118.17 for Phase 2, and 39.91 for Phase 3. Phase 4 is budgeted at about 25 GPU hours, and Phases 5–6 at 30–50 GPU hours. The remaining work is well within the allocation, and the main constraint is queue latency.

## 5.4 Dual-space supervision

The central methodological experiment compares four supervision spaces, holding the model, data, architecture, and optimizer fixed and changing only where the accuracy loss is computed.

**Method 1 (model-level supervision).** The loss is computed on native model levels; after training, the output is interpolated to the AGL grid with the standard operator.

**Method 2 (dual-space supervision).** The output passes through a differentiable AGL interpolation layer that uses the same per-pixel weights as the evaluation operator. The accuracy loss is computed on the AGL grid, while the physical constraint remains on the model grid. The 10-m wind channels bypass the layer because they are already at the surface. The total loss is L = L_model + λ L_AGL, with λ = 0.339, U and V weighted by 1.0, and W by 0.5. λ was chosen so the AGL and model-level terms have comparable magnitude at initialization (data mean 0.1020 versus AGL mean 0.3006), not by tuning on the test set.

The motivation is straightforward. The delivered product is defined on the AGL grid, but a model-level loss weights each level by grid-point count and mass thickness, not by its importance for delivery; it can therefore be optimal for the native field and suboptimal for the product. The opposite extreme, an AGL-only loss, optimizes the product but discards native structure and can produce a field accurate at the 11 delivery levels and unphysical between them. The dual-space loss attempts to retain both: the AGL term aligns optimization with the product, and the model-level term preserves vertical structure and the physical constraint.

Preliminary results support the mechanism but reveal its limits. Dual-space supervision reduces AGL vector RMSE from 0.9574 to 0.8697 (−9.2%, 95% CI [−0.1030, −0.0721]) and shear RMSE from 0.00885 to 0.00704 (−20.5%, CI [−0.00201, −0.00164]). A decomposition into a low-level-weighting arm and a joint arm attributes about 76% of the gain to reweighting the low levels and about 24% to spatial alignment (CI [−0.0299, −0.0112]). The gain is not uniform across seeds: a second seed is essentially unchanged (−0.01%), a third gains 5.6%, and the three-seed mean is −4.9%, while the shear gain is consistent (−13.7% to −20.5%). The honest conclusion is that the AGL gain is real but seed-sensitive, and the shear gain is the more robust part.

## 5.5 Physical constraint on the native grid

The constraint is a compressible divergence penalty. On the C grid, the discrete divergence at a mass point is computed from staggered U, V, and W with the same finite-difference stencil the model uses for its own dynamics, and density is obtained by hydrostatic integration of psfc and θ with qv ≈ 0. The constraint is applied to the single-step prediction ŷ1 in physical units, not to the normalized residual or a post-processed field. The threshold τ is calibrated from the 95th percentile of the truth-field divergence residual, so the penalty is inactive for a field already consistent with truth. The loss is a hinge penalty, max(0, |D| − τ), with its weight calibrated by a probe to be of the same order as the data term.

The Phase 2 result is clear but uncomfortable. The divergence arm reduces output divergence P95 by 9.7% and the exceedance fraction by 16.5%, but its RMSE is 1.0460, 8.6% worse than the L1 baseline of 0.9601. A probe explains why: the unconstrained model's output divergence is already 5.5 × 10⁻⁴ s⁻¹, close to the truth value of 4.9 × 10⁻⁴ s⁻¹, so the constraint is not correcting a large physical bias. It suppresses estimator noise—the high-frequency component of predicted divergence not present in truth. The constraint is best interpreted as a regularizer that trades a small amount of accuracy for a smoother, more physical-looking field, not as a route to better accuracy. The thesis will evaluate it as a trade-off and report both the divergence reduction and the accuracy cost; it will not claim an RMSE improvement.

## 5.6 Evaluation protocol

The protocol was frozen at Checkpoint A and is shared by every experiment. The primary metric is the pooled vector RMSE over the nine AGL levels from 10 to 500 m, computed over the 144-h test set. “Pooled” means squared errors are summed over all hours, grid points, and levels, and the square root is taken once; each level is weighted by its number of valid points rather than equally. The metric is reported with a paired moving-block bootstrap confidence interval (block 24 h, 2,000 resamples), with a 12-h block as a robustness check because the test set contains only six days.

The shear metric is the vector shear error, the difference between predicted and true vertical gradient of horizontal wind between adjacent AGL levels. It is computed for the eight pairs from 10–30 m to 300–500 m and reported in m s⁻¹ per m. It matters because a model can be accurate in mean wind and still misrepresent the vertical structure a drone experiences during a climb.

Probabilistic metrics are CRPS, spread–skill ratio, rank histogram, and mean rank. The spread–skill ratio is ensemble spread divided by RMSE: near one is calibrated, below one under-dispersed, above one over-dispersed. The rank histogram is computed over the 16-member ensemble, and the mean rank is reported alongside because a U-shaped histogram can be caused by a few extreme cases. Physical metrics are output divergence P95 and exceedance fraction, power spectrum, PDF, and the 95th and 99th percentiles. Evaluation is stratified by day and night, urban and rural, weak and strong wind, and height relative to the PBL top; the masks are computed from static fields and coarse meteorology and applied identically to every arm. Baselines are bicubic interpolation, the coarse field regridded with the project operator, deterministic regression, the ensemble mean, and—for temporal experiments—linear interpolation between hourly frames.

The observational anchor is limited but useful. Hong Kong GHCNh stations 45039 and 45045 provide 3-hourly surface wind within the domain, and IGRA station 45004 at King's Park provides two soundings per day. The surface stations check 10-m wind and the diurnal cycle; the sounding checks the vertical profile and inversion height. No wind profiler or Doppler lidar is available, so vertical validation is limited to one site and two times per day; the thesis states this and does not over-interpret a single profile.

## 5.7 Cross-resolution and temporal downscaling

Phase 4 asks how the method behaves when the coarse input is 27 km or 3 km instead of 9 km. The 3→1 arm reuses a pre-trained model from the project's cross-scale sidequest after four equivalence checks: the static arrays are byte-identical, the split file is byte-identical, the normalization configuration differs only in its timestamp, and the fine npz files are the same. The 27→1 arm is trained from scratch with the same architecture, variable set, loss, and seed. The two arms therefore differ only in coarse resolution.

The interpretation is pre-registered. The coarse–fine variance decomposition gives gap fractions of 2.6% for 27→9, 20.4% for 9→3, 15.8% for 3→1, and 55.7% for 27→1. The gap is not a simple function of the scale ratio: 9→3 is larger than 3→1 despite a smaller ratio, and 27→1 is more than three times the gap of 3→1. The relative-gain bands over interpolation are: at least 30% means coarse information is not the bottleneck; 20–30% means skill degrades but the method remains usable; 10–20% means the method is beginning to fail; below 10% means the coarse field contains little usable information for the target. Absolute RMSE is not comparable across scales, because the coarse field itself changes; the comparison is always relative to the interpolation baseline on the same coarse input, and the band boundaries are not to be reinterpreted after the results are known. If the 27→1 gain falls below 10%, the thesis will report a negative result and interpret it as an information-content limit, not an architecture failure.

Phase 4 also includes a multi-scale joint model, which trains on a mixture of 27-, 9-, and 3-km inputs with a domain indicator and tests whether one model can cover the range without losing accuracy at 9 km, and a cascade that chains a 27→9 model with a 9→1 model and compares it with a direct 27→1 model. Both are exploratory and not required for the main conclusion.

Phase 5 extends the method from hourly to 10-minute output. The fine archive contains five intermediate frames between each hourly pair, so the task is to generate those five frames from the two bounding analyses and the coarse hourly sequence, either directly or through a cascade. The baseline is linear interpolation in time. Evaluation is deliberately not dominated by point RMSE: a temporal model can have low RMSE and still be too smooth in time, so the metrics include the distribution of 10-minute wind variability, the temporal power spectrum, and the rank histogram of intermediate frames. The expected difficulty is that 10-minute variability is partly stochastic and partly driven by the coarse field; the model must reproduce the former without inventing the latter.

## 5.8 Generalization, feasibility, schedule, and risks

Phase 6 tests whether the method transfers beyond its development configuration. The first test is the boundary-layer scheme: the same architecture is trained on YSU and evaluated on the MYJ test period, and vice versa. The second remaps the coarse input to a slightly different vertical coordinate and evaluates with and without an adaptation layer. The third is the observational anchor above. The fourth is a set of representative cases: a sea-breeze day, a strong-wind day, and a convective outflow. The expected outcome is not perfect transfer but a quantified statement of how much skill is lost and which changes matter most.

The project is feasible. About 85% of required variables are directly available from the WRF archive; the remaining 15% are the constructed variables in Table 2, each with a documented, reproducible construction. The archive is complete for July 2020, the splits are frozen, and the AGL operator has been validated against synthetic fields; no new simulation is required for Phases 0–5, and the YSU simulation for Phase 6 exists. The data pipeline, native-grid dataset, SI and EDM models, AGL operator, divergence loss, and evaluation scripts are implemented and used in Phases 0–3; the codebase is version-controlled, configurations are archived, and the evaluation chain has a synthetic self-test for AGL interpolation, shear accumulation, and bootstrap. The project has used 482.71 GPU hours; Phase 4 is budgeted at about 25 hours and Phases 5–6 at 30–50 hours, all on a single GPU, so the constraint is queue latency rather than allocation. The net effort is 17–25 weeks (Phase 0 3–4, Phase 1 3–4, Phase 2 1–2, Phase 3 3–5, Phase 4 2–3, Phase 5 3–4, Phase 6 2–3), plus 6–8 weeks for writing. Phases 0–3 are complete, leaving 7–10 weeks of experiments plus writing.

**Table 3. Planned schedule for the remaining work.**

| Period | Work package | Milestone |
|---|---|---|
| Nov 2026 | Phase 4: 27→1 and 3→1, gap analysis | Cross-resolution envelope; checkpoint D1 |
| Nov–Dec 2026 | Phase 5: 10-minute temporal downscaling | Temporal skill and spectrum; checkpoint D2 |
| Dec 2026–Jan 2027 | Phase 6: MYJ/YSU, eta mismatch, observations | Transfer penalty and observational anchor |
| Jan–Mar 2027 | Writing, revision, patent, software copyright | Thesis draft and submission |

The most serious risk is that the 27→1 experiment produces a negative result; the mitigation is to pre-register the interpretation, so a negative result is a statement about the information content of the coarse field, not a failure of the method. The second risk is the single-month training period; the mitigation is to state the scope and test YSU transfer and the strongest-wind cases, which are most likely to break a July-trained model. The third is sparse vertical observations; the mitigation is to rely on the internal d04 truth for main evaluation and use the sounding as an independent anchor, not a training signal. The fourth is intermittent training collapse; the mitigation is the lower learning rate, checkpointing, and loss-trajectory monitoring. The fifth is the 23-versus-40-level question; the 40-level archive is stored and a sensitivity run is planned. The sixth is ensemble under-dispersion; the mitigation is the EDM arm, rank histograms, and post-hoc calibration if the spread–skill ratio remains below one.

## 5.9 Reproducibility and research integrity

The thesis follows four integrity rules. Every experiment uses the same frozen split and evaluation operator; a result from a different split is not compared with the main table. Every number in a report is traceable to a script output, a configuration file, and a stated denominator; summary and detail numbers come from the same run, not hand transcription. Negative results are reported with the same prominence as positive ones, and interpretation bands are fixed before results are seen. Constructed data are labeled as constructed, with method and validation evidence, in every report that uses them. The code, configurations, and evaluation scripts will be archived with the thesis; the data are too large to redistribute in full, but the extraction scripts and static archive are sufficient to rebuild the dataset from the original WRF output, and model weights for the main arms will be released with the paper, subject to patent timing.

# 6. Progress Related to This Proposed Study

## 6.1 Overview

Phases 0–3 are complete at the level of the main pre-registered comparisons. The work has produced 56 training runs (28 in Phase 1, 15 in Phase 2, 7 in the supervision study, and 6 in the architecture study), used 482.71 GPU hours across 125 jobs, and passed Checkpoints A (protocol freeze, 27 September 2026) and B (input ablation, 30 September 2026). Checkpoint C—the method and supervision-space decision—is effectively complete with the architecture study of 31 October 2026. The remaining Phase 3 item is a secondary ablation review (T3.4), which does not change the main conclusions.

**Table 4. Summary of completed phases.**

| Phase | Experiments | Main finding | Status |
|---|---|---|---|
| 0. Data and protocol | No training; 744 hourly pairs; 8,928 fine files; 1,488 coarse files | Native C-grid archive, 23 levels, 11 AGL levels, frozen split, operator round-trip 11% | Complete (Checkpoint A) |
| 1. Input ablation | 28 runs (15 direct, 13 residual) | Residual output −27%; compact variable set V*; all added variables neutral or worse | Complete (Checkpoint B) |
| 2. Loss and physics | 15 runs | Pure L1 best; spectral/L2/divergence/vorticity/extremum losses worse; learning-rate collapse diagnosed and fixed | Complete |
| 3. Supervision and architecture | 7 supervision arms + 6 architecture arms | Dual-space −9.2% AGL RMSE and −20.5% shear; regression −12.1%; EDM best CRPS (0.3384) | Main comparisons complete; T3.4 pending |
| 4. Cross-resolution | 27→1 and 3→1 | — | Planned |
| 5. Temporal | 10-minute downscaling | — | Planned |
| 6. Generalization | MYJ/YSU, eta mismatch, observations | — | Planned |

## 6.2 Phase 0: data engineering and protocol freeze

Phase 0 built the archive and established the rules that make later comparisons meaningful. The fine d04 was extracted every 10 minutes on the native C grid, giving 4,464 frames per scheme (8,928 files, about 44 GB); the coarse d02 was extracted hourly, giving 744 frames per scheme (1,488 files, about 18 GB). The archives are paired one-to-one at the top of each hour, and the five intermediate fine frames are retained for Phase 5. The eta check against the namelist gives a maximum deviation of 2.9 × 10⁻⁸, and the point-by-point comparison with the original wrfout files gives zero, establishing that the archive is a faithful representation of the simulation, not a lossy derivative. The target uses 23 mass levels and 24 W interfaces; the full archive stores 40 mass levels and 41 interfaces, so the 40-level configuration can be rerun without re-extraction. The AGL operator uses a per-pixel ln z table with 10 m anchored to U10/V10; its round-trip error is 0.146 m s⁻¹ for U and 0.155 m s⁻¹ for V, about 11% of the 1.31 m s⁻¹ signal, small relative to the task error of about 31%.

The truth diagnostics are part of the contribution. Power spectra of all four domains steepen at about 7Δx: d01 from −2.34 to −3.72, d02 from −2.60 to −3.91, d03 from −2.05 to −4.02, and d04 from −2.31 to −4.09. This is the effective-resolution signature of the model and sets a limit on what any downscaling method can recover: the target contains little reliable power below about seven grid intervals, and a model that produces more small-scale structure than truth is not necessarily better. The d04 C-grid divergence check gives internal-cell P95 values of 8.1 × 10⁻⁴, 1.07 × 10⁻³, and 4.3 × 10⁻⁴ kg m⁻³ s⁻¹ for the three strong-wind times; after dividing by density, 7.5 × 10⁻⁴, 9.9 × 10⁻⁴, and 3.9 × 10⁻⁴ s⁻¹. These are the reference values for the model's divergence and the basis for τ.

The MYJ–YSU comparison shows a near-surface wind RMSE of 1.39 m s⁻¹ (P95 2.03), a PBLH difference of 90.7 m, and a friction-velocity RMSE of 0.115 m s⁻¹. The difference is large enough that the schemes cannot be treated as interchangeable, so development is fixed to MYJ; YSU is reserved for the Phase 6 transfer test, where the question is precisely whether a model trained on one scheme transfers to the other.

## 6.3 Phase 1: input ablation and the residual output

Phase 1 ran 28 experiments: 15 with direct output and 13 with residual output. The direct-output baseline has an AGL vector RMSE of 1.311 m s⁻¹, and 13 of the 15 direct arms are worse than bicubic interpolation (1.162 m s⁻¹). The residual baseline reaches 0.963 m s⁻¹, a 27% reduction, and all 13 residual arms beat bicubic (1.1617 m s⁻¹). The diagnosis is that the direct model must predict the full field, including the large-scale drift already present in the coarse input; the drift error accumulates over the eleven Euler steps and reaches about 0.85 m s⁻¹. The residual model removes the drift by construction and learns only the increment, a much smaller and more stationary target.

The residual arms also show that added variables do not help. The compact set V*—coarse U/V on 23 levels, coarse z_agl, coarse log z0, cos(SZA), and fine geometry—is best or statistically indistinguishable from best in every comparison. Adding MOST is neutral (0.9731 versus 0.9634); adding θ is slightly worse (+0.9%, significant); adding urban roughness (+7.9%), urban-plus-vegetation (+8.1%), height difference (+11.6%), coordinate channels (+8.3%), W (+12.1%), or PH (+14.3%) all degrade the score. The coordinate result is the most striking: latitude–longitude channels degrade RMSE by 8.3%, significantly, because they let the network memorize the training-month geography instead of learning a transferable mapping. This motivates the third hard rule: geographic coordinates are used for pairing, observation matching, and plotting, but not as network inputs.

W deserves a note: it is one third of the target channels but contributes 68% of the unweighted L1 loss because its variance and error are large relative to U and V. Later experiments down-weight W to 0.5, and the primary metric is defined on the horizontal wind vector, not the full 3D vector. The operational product is the horizontal wind a vehicle experiences, and W is an auxiliary constraint; the choice is stated so the reported RMSE is not mistaken for a full 3D error.

## 6.4 Phase 2: loss functions and physical constraints

Phase 2 ran 15 experiments with the UNet, V*, residual output, and model-level supervision. The L1 baseline is 0.9601. The spectral loss is 1.0118 (+5.2%), the L2 loss 1.0213 (+6.1%), the vorticity warm-start arm 1.0021 (+4.2%), the divergence warm-start arm 1.0460 (+8.6%), and the extremum arm 1.1175 (+15.7%). The extremum arm is the clearest failure: the loss pushes the model toward the tails, but point accuracy collapses to the level of the coarse field. This is consistent with the literature on extreme-value losses: emphasizing the tails can improve tail statistics while degrading the bulk.

The divergence arm is the most instructive. At training time the hinge penalty is applied to the single-step prediction ŷ1, and a probe shows 42.7% of predicted divergence exceeds τ, with a P95/τ ratio of 3.95. At sampling time the output exceedance fraction is only 1.5%, and P95 is 5.5 × 10⁻⁴ s⁻¹, close to the truth value of 4.9 × 10⁻⁴ s⁻¹. The constraint therefore does not correct a large physical bias; it suppresses the high-frequency component of predicted divergence not present in truth. This is why the +8.6% RMSE cost is not accompanied by a proportional physical gain.

Phase 2 also produced an engineering finding that affects every later experiment. About half of the training trajectories collapse between epochs 7 and 51: train and validation losses jump from 0.11–0.13 to 0.27–0.30 within a few epochs, with no NaN, and the run can recover on its own. One run dropped at epoch 13, recovered around 110, dropped again at 125, and recovered around 140. A patience of 40 would have terminated it during the first recovery, so early stopping can kill a run that would have converged. Lowering the learning rate from 5 × 10⁻⁴ to 2 × 10⁻⁴ fixes it: the 147-epoch run is stable and reaches 0.9574, indistinguishable from the 0.9601 baseline. Cosine decay does not fix the collapse, and the L2 data term is also stable. The early-stopping victims in the input ablation (the cosine arm, urban-z0 arms, height-difference arm, coordinate arm, and MOST-flux arm) should therefore be read as lower bounds, not converged comparisons; the V* conclusion is unaffected because the retained variables were stable.

## 6.5 Phase 3: supervision space, architecture, and capacity

The supervision study fixed the UNet, V*, pure L1, residual output, and learning rate 2 × 10⁻⁴, changing only the space in which the accuracy loss is computed. The model-level baseline is 0.9574. AGL-only supervision reaches 0.9383 (−2.0%, not significant). Model-level supervision with low-level weighting reaches 0.8904 (−7.0%, significant). Dual-space supervision reaches 0.8697 (−9.2%, CI [−0.1030, −0.0721]). Shear RMSE falls from 0.00885 to 0.00704 (−20.5%, CI [−0.00201, −0.00164]). The ordering is monotonic: as the loss moves closer to the delivery space, AGL skill improves, and dual-space is best of the four.

**Table 5. Supervision-space comparison (144-h test set; 10–500 m AGL; 8 shear pairs).**

| Supervision | AGL vector RMSE (m s⁻¹) | Δ vs model-level | 95% CI | Shear RMSE (m s⁻¹ m⁻¹) | Δ shear | 95% CI |
|---|---|---|---|---|---|---|
| Model-level (baseline) | 0.9574 | — | — | 0.00885 | — | — |
| AGL only | 0.9383 | −2.0% | [−0.0444, +0.0046] | 0.00798 | −9.9% | [−0.00099, −0.00077] |
| Model-level + low-level weighting | 0.8904 | −7.0% | [−0.0878, −0.0475] | 0.00741 | −16.4% | [−0.00174, −0.00117] |
| Dual-space | 0.8697 | −9.2% | [−0.1030, −0.0721] | 0.00704 | −20.5% | [−0.00201, −0.00164] |

The three-seed check tempers the result: 0.8697 (−9.2%), 0.9573 (−0.01%, not significant), and 0.9041 (−5.6%), with a mean of −4.9%. The shear gain is consistent across seeds (−20.5%, −13.7%, −14.5%), and the 10-m level improves in every seed. The honest summary is that the AGL gain is real but seed-sensitive, while the shear gain is robust. The mechanism decomposition attributes about 76% of the total gain to low-level weighting (−0.0670 of −0.0876) and about 24% to spatial alignment (−0.0206, CI [−0.0299, −0.0112]). The joint arm does not degrade upper levels, while the low-level-weighting-only arm degrades at 500 and 700 m (+0.046 and +0.034); this is the strongest argument for dual-space. The spatial stratification shows the gain is not confined to one surface type: at 10–100 m, baseline RMSEs for steep-urban, steep-rural, flat-urban, and flat-rural are 1.2605, 1.2850, 1.0447, and 0.9054 m s⁻¹, and dual-space values are 1.1201, 1.1778, 0.9354, and 0.7967, a reduction of 8.3–12.0% in every group.

The architecture study compared six arms against the 16-member SI ensemble baseline (0.9420). The deterministic 79.26M UNet regression is 0.8277 (−12.1%, CI [−0.1853, −0.0520]); a second seed gives 0.8215 (−12.8%, CI [−0.1839, −0.0649]). The regression-plus-EDM arm is 0.8715 (−7.5%, CI [−0.1418, −0.0076]). The 19.01M SwinIR is 0.9981 (+5.9%, CI [+0.0356, +0.0788]), and the 19.87M UNet is 1.0596 (+12.5%, CI [+0.1059, +0.1301]).

**Table 6. Architecture and capacity comparison (144-h test set; 10–500 m AGL).**

| Arm | Parameters | AGL vector RMSE (m s⁻¹) | Δ vs baseline | 95% CI | Shear RMSE (m s⁻¹ m⁻¹) | Δ shear |
|---|---|---|---|---|---|---|
| p2 SI ensemble, N = 16 (baseline) | 79.26M | 0.9420 | — | — | 0.00960 | — |
| p3 deterministic regression | 79.26M | 0.8277 | −12.1% | [−0.1853, −0.0520] | 0.00809 | −15.7% |
| p3 regression, second seed | 79.26M | 0.8215 | −12.8% | [−0.1839, −0.0649] | 0.00803 | −16.4% |
| p3 regression + EDM | 79.26M + ε | 0.8715 | −7.5% | [−0.1418, −0.0076] | 0.00948 | −1.3% |
| p3 SwinIR | 19.01M | 0.9981 | +5.9% | [+0.0356, +0.0788] | 0.00843 | −12.2% |
| p3 small UNet | 19.87M | 1.0596 | +12.5% | [+0.1059, +0.1301] | 0.01141 | +18.8% |

Three conclusions follow. Capacity matters: the 19.87M UNet is 1.0596 and the 79.26M SI baseline is 0.9420, an 11.1% capacity gain. Architecture matters at fixed capacity: the 19.01M SwinIR is 5.8% better than the 19.87M UNet with slightly fewer parameters. And the 79.26M UNet is 5.6% better than SwinIR, so capacity is first-order and architecture second-order. The per-parameter comparison favors SwinIR, but absolute skill favors the larger UNet; the thesis uses the large UNet for main arms and treats SwinIR as a diagnostic of the capacity–architecture trade-off.

The shear results add nuance. Regression improves all eight layer pairs, from −15.2% at 10–30 m to −7.1% at 300–500 m. SwinIR improves the low-level pairs (−13.5% for the four pairs below 100 m) but only −2.0% above 100 m, and it degrades the 300–500 m pair by 3.7%. SwinIR's global attention captures near-surface texture but preserves the upper-level vertical gradient poorly; the regression's convolutional inductive bias is better matched to vertical structure. This is a concrete example of why a 3D target needs a different architecture evaluation than a 2D image.

The ensemble evaluation gives a different ranking. The UNet-SI ensemble has spread 0.596 and CRPS 0.363; the SwinIR ensemble has spread 0.461 and CRPS 0.399. Both are under-dispersed: spread–skill is 0.61–0.69 for UNet-SI and 0.49–0.50 for SwinIR. Rank histograms are U-shaped, with UNet-SI first and last bins at +54.4% and +96.7% and SwinIR at +105.9% and +217.9%; mean ranks are 8.55 and 9.00 against an ideal of 8. The 150–300 m layer is the most under-dispersed (0.55–0.57 for UNet-SI). Spread does contain information: the Spearman correlation between spread and hourly RMSE is 0.734 for UNet-SI and 0.576 for SwinIR, so the ensemble is useful as a relative uncertainty signal even though its absolute magnitude is too small.

The EDM arm is the best probabilistic model. Its CRPS is 0.3384, 6.8% better than the UNet-SI ensemble, and its spread–skill is 0.87–0.91, much closer to one; its mean rank is 7.09, slightly over-dispersed relative to the ideal of 8. But its point RMSE is 0.8715, worse than regression's 0.8277, and its shear improvement is only −1.3%. On the 31 July strong-wind day its bias is 0.105 m s⁻¹ versus 0.043 for regression. EDM is a distributional model, not a point model, and the thesis treats it accordingly.

The vertical analysis shows the learned advantage is largest near the surface and decreases with height. RMSE reduction relative to interpolation is 29.9% at 10 m, 18.1% at 500 m, and 14.2% at 1 km. Deterministic sampling at 1 km is actually 1.5% worse than the baseline, while the ensemble and SwinIR are 6.3% and 3.5% better. This is consistent with physics: the coarse field contains more information about the free atmosphere than about the surface layer, where the learned correction has the most to add. The height-band sensitivity check confirms identical ranking for the 10–100, 10–300, 10–500, and 10–1000 m bands (regression −11.8% to −12.4%, SwinIR +5.9% to +6.5%), so the main conclusion is not an artifact of the 10–500 m choice.

The comparison is fair to the ensemble baseline. The same weights sampled deterministically give 0.9574, while the 16-member ensemble mean gives 0.9420, a 1.6% advantage from averaging. The regression's −12.1% is therefore measured against a baseline already stronger than a single deterministic sample; the thesis reports both numbers so the reader can see the averaging effect.

## 6.6 What the preliminary results imply

The results support a two-product design. The deterministic regression is the best point predictor: 12.1% better than the ensemble baseline, improving shear at every layer pair, and stable across two seeds. EDM is the best distributional model: lowest CRPS and best-calibrated spread, but weaker on point RMSE, shear, and strong-wind bias. A single product cannot be optimal on both axes, so the thesis will report a deterministic product for point accuracy and an ensemble product for uncertainty, using the regression mean as the deterministic product and the EDM residual for the ensemble.

The supervision and architecture results are complementary. Dual-space supervision improves AGL skill and shear without degrading 500–700 m AGL levels in the single-seed comparison; regression improves point skill; EDM improves the distribution. The natural next step is to combine them—a regression-plus-EDM model trained with dual-space supervision. That combination has not been trained and is part of the Phase 4–5 plan rather than a completed result; the thesis will test whether the gains compose or whether the dual-space loss interacts unfavorably with the EDM residual.

The preliminary results also identify open questions. The seed sensitivity of the AGL gain must be resolved with more seeds. The 23-versus-40-level question needs a sensitivity run. The ensemble is under-dispersed in the SI and GAN arms and slightly over-dispersed in EDM; post-hoc calibration may be needed. The 27→1 experiment is the largest unknown and will determine whether the cross-resolution claim is a positive envelope or a negative information-content limit.

# 7. Preliminary Chapter Outline of the Thesis

The thesis is organized into seven chapters. The first two establish the problem and the data; the middle three present the method and its evaluation; the last two synthesize results and state limits. The outline follows the work packages in Section 4.2, so each chapter corresponds to a coherent set of experiments rather than a chronological log.

## Chapter 1 Introduction

States the operational problem, reviews the three families of downscaling methods, and defines the scientific questions. It explains why a 3D, native-grid, AGL-delivered product differs from 2D super-resolution and introduces the supervision-space question as the organizing idea.

### 1.1 Background: the low-altitude economy and the need for 3D wind
### 1.2 Dynamical, statistical, and machine-learning downscaling
### 1.3 Scientific questions, objectives, and contributions
### 1.4 Thesis structure

## Chapter 2 Data, Variable System, and Evaluation Framework

Documents the WRF simulation, native-grid archive, variable system, and evaluation protocol. It gives the provenance of every input, including constructed variables, and reports truth diagnostics that bound what any downscaling method can recover.

### 2.1 Study domain and WRF simulation
### 2.2 Native-grid data engineering and the AGL operator
### 2.3 Variable system and data provenance
### 2.4 Evaluation protocol, baselines, and statistical tests
### 2.5 Truth diagnostics: spectra, divergence, and boundary-layer sensitivity

## Chapter 3 Model-Level Downscaling Baseline and Input Conditions

Answers the first practical question: what should the model predict, and what should it be given? It compares direct and residual output, reports the 28-run input ablation, and derives V*. The negative results—especially the coordinate shortcut—are presented as evidence rather than failure.

### 3.1 Direct versus residual output
### 3.2 Input ablation and the compact variable set V*
### 3.3 Error decomposition: drift, W dominance, and the limits of added variables
### 3.4 Implications for the 3D target

## Chapter 4 Method Comparison and Supervision Space

The methodological core: the diffusion formulation, dual-space supervision layer, architecture and capacity comparison, native-grid divergence constraint, and ensemble calibration. It reports the supervision-space and six-arm tables and separates deterministic and probabilistic conclusions.

### 4.1 Stochastic-interpolant diffusion and the regression-plus-EDM design
### 4.2 Dual-space supervision: operator, loss, and mechanism
### 4.3 Architecture and capacity at fixed data and loss
### 4.4 Compressible divergence on the native C grid
### 4.5 Ensemble calibration: CRPS, spread–skill, and rank histograms

## Chapter 5 Cross-Resolution and Temporal Downscaling

Tests the method outside the 9→1 km pair: the 27→1 and 3→1 experiments, the multi-scale joint model, the cascade comparison, and 10-minute temporal downscaling. The central result is the relation between the coarse–fine variance gap and achievable skill.

### 5.1 The resolution-gap experiment and the pre-registered bands
### 5.2 Multi-scale joint training
### 5.3 Cascade versus direct downscaling
### 5.4 Temporal downscaling from hourly to 10 minutes

## Chapter 6 Generalization, Robustness, and Observational Anchoring

Asks whether the method transfers: MYJ versus YSU, eta-coordinate mismatch, validation against Hong Kong surface stations and the IGRA sounding, and representative cases. It closes with a structured statement of limitations.

### 6.1 Boundary-layer scheme transfer
### 6.2 Eta-coordinate mismatch and input adaptation
### 6.3 Surface and sounding validation
### 6.4 Case studies: sea breeze, strong wind, and convective outflow
### 6.5 Limitations and their implications

## Chapter 7 Conclusions and Outlook

Summarizes the answers to the four scientific questions, states methodological and practical contributions, and identifies next steps: a multi-season archive, a multi-city transfer study, and an operational prototype with latency and reliability requirements.

### 7.1 Summary of findings
### 7.2 Contributions and claims
### 7.3 Outlook

# References

Albergo, M. S., & Vanden-Eijnden, E. (2023). Building normalizing flows with stochastic interpolants. In *International Conference on Learning Representations (ICLR)*.

Bauer, P., Thorpe, A., & Brunet, G. (2015). The quiet revolution of numerical weather prediction. *Nature, 525*(7567), 47–55. https://doi.org/10.1038/nature14956

Benton, B. N., Buster, G., Pinchuk, P., Glaws, A., King, R. N., Maclaurin, G., & Chernyakhovskiy, I. (2025). Super-resolution for renewable energy resource data with wind from reanalysis data and application to Ukraine. *Energies, 18*(14), 3769. https://doi.org/10.3390/en18143769

Bi, K., Xie, L., Zhang, H., Chen, X., Gu, X., & Tian, Q. (2023). Accurate medium-range global weather forecasting with 3D neural networks. *Nature, 619*(7970), 533–538. https://doi.org/10.1038/s41586-023-06185-3

Dettling, S., Haupt, S. E., Brummet, T., Kosović, B., Gagne, D. J., & Jimenez, P. A. (2025). Downscaling from mesoscale to microscale in complex terrain using a compound GAN. *Artificial Intelligence for the Earth Systems, 4*, e240004. https://doi.org/10.1175/AIES-D-24-0004.1

Ericson, L., Achermann, F., Lawrance, N., Villinger, D., Andersson, O., & Siegwart, R. (2025). Evaluating machine-learning models for wind-speed downscaling from ECMWF-IFS data. *Quarterly Journal of the Royal Meteorological Society, 151*, e5063. https://doi.org/10.1002/qj.5063

Hersbach, H., Bell, B., Berrisford, P., Hirahara, S., Horányi, A., Muñoz-Sabater, J., Nicolas, J., Peubey, C., Radu, R., Schepers, D., Simmons, A., Soci, C., Abdalla, S., Abellan, X., Balsamo, G., Bechtold, P., Biavati, G., Bidlot, J., Bonavita, M., ... Thépaut, J.-N. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society, 146*(730), 1999–2049. https://doi.org/10.1002/qj.3803

Ho, J., Jain, A., & Abbeel, P. (2020). Denoising diffusion probabilistic models. In *Advances in Neural Information Processing Systems* (Vol. 33, pp. 6840–6851).

Janjić, Z. I. (1994). The step-mountain eta coordinate model: Further developments of the convection, viscous sublayer, and turbulence closure schemes. *Monthly Weather Review, 122*(5), 927–945.

Karras, T., Aittala, M., Aila, T., & Laine, S. (2022). Elucidating the design space of diffusion-based generative models. In *Advances in Neural Information Processing Systems* (Vol. 35, pp. 26565–26577).

Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. In *International Conference on Learning Representations (ICLR)*.

Kurihana, T., Elmegreen, B., Yeo, K., Mukkavilli, S. K., Szwarcman, D., Schmude, J., & Klein, L. (2023). *A 3D super-resolution of wind fields via physics-informed pixel-wise self-attention generative adversarial network* (arXiv:2312.13212).

Lam, R., Sanchez-Gonzalez, A., Willson, M., Wirnsberger, P., Fortunato, M., Alet, F., Ravuri, S., Ewalds, T., Nogueras, A., Azizzadenesheli, K., Bhoopchand, A., Stott, J., Walton, S., Sreepathi, S., Kunkel, D., Kerner, S., Chen, F., Ramesh, K., Baskerville, N., ... Battaglia, P. (2023). Learning skillful medium-range global weather forecasting. *Science, 382*(6677), 1416–1421. https://doi.org/10.1126/science.adi2336

Liang, J., Cao, J., Sun, G., Zhang, K., Van Gool, L., & Timofte, R. (2021). SwinIR: Image restoration using Swin Transformer. In *Proceedings of the IEEE/CVF International Conference on Computer Vision Workshops* (pp. 1833–1844).

Mardani, M., Brenowitz, N., Pathak, J., Vahdat, A., Kashinath, K., Kautz, J., & Pritchard, M. (2025). Residual corrective diffusion modeling for km-scale atmospheric downscaling. *Communications Earth & Environment, 6*, 124. https://doi.org/10.1038/s43247-025-02042-5

Mellor, G. L., & Yamada, T. (1982). Development of a turbulence closure model for geophysical fluid problems. *Reviews of Geophysics, 20*(4), 851–875.

Pathak, J., Subramanian, S., Harrington, P., Raja, S., Chattopadhyay, A., Mardani, M., Kurth, T., Hall, D., Li, Z., Azizzadenesheli, K., Hassanzadeh, P., Kashinath, K., & Anandkumar, A. (2022). *FourCastNet: A global data-driven high-resolution weather model using adaptive Fourier neural operators* (arXiv:2202.11214).

Rasp, S., Hoyer, S., Merose, A., Langmore, I., Battaglia, P., Russell, T., Sanchez-Gonzalez, A., Yang, J., Carver, R., Agrawal, S., Chantry, M., Boucher, O., & Sha, F. (2024). WeatherBench 2: A benchmark for the next generation of data-driven global weather models. *Journal of Advances in Modeling Earth Systems, 16*(6), e2023MS004019. https://doi.org/10.1029/2023MS004019

Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. In *Medical Image Computing and Computer-Assisted Intervention (MICCAI)* (pp. 234–241). Springer.

Skamarock, W. C., Klemp, J. B., Dudhia, J., Gill, D. O., Liu, Z., Berner, J., Wang, W., Powers, J. G., Duda, M. G., Barker, D. M., & Huang, X.-Y. (2019). *A description of the Advanced Research WRF version 4* (NCAR Technical Note NCAR/TN-556+STR). National Center for Atmospheric Research.

Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S., & Poole, B. (2021). Score-based generative modeling through stochastic differential equations. In *International Conference on Learning Representations (ICLR)*.

Stengel, K., Glaws, A., Hettinger, D., & King, R. N. (2020). Adversarial super-resolution of climatological wind and solar data. *Proceedings of the National Academy of Sciences, 117*(29), 16805–16815. https://doi.org/10.1073/pnas.1915664117

Sun, H., Jing, H., Xiao, S., Sun, J., Lu, Q., Dai, Z., & Xue, W. (2026). *China regional 3 km downscaling based on residual corrective diffusion model* (arXiv:2512.05377).

Wang, Z., Cun, X., Bao, J., Zhou, W., Liu, J., & Li, H. (2022). Uformer: A general U-shaped transformer for image restoration. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 17683–17693).

Wu, H., Cao, Y., Chen, Y., Laima, S., Chen, W., Zhou, D., & Li, H. (2025). *Generalizable super-resolution turbulence reconstruction from minimal training data* (arXiv:2511.02604).

Zhou, S., Wei, H., Jia, S., et al. (2026). *U3DWind: A low altitude wind field dataset and benchmark for urban air mobility* (arXiv:2607.04495).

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
