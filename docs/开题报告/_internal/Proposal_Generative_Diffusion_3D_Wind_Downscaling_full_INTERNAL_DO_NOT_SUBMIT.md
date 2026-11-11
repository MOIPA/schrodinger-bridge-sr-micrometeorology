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

The low-altitude economy—unmanned logistics, urban air mobility, inspection, and emergency response—operates mainly below 1 km above ground level (AGL), where wind shear, gusts, and turbulence directly affect safety, endurance, and route planning. Operational services require three-dimensional (3D) wind fields at kilometer horizontal resolution and minute-scale update, yet neither global nor regional models provide them at an affordable cost. Dynamical downscaling with the Weather Research and Forecasting (WRF) model can produce such fields, but a 1-km simulation costs two to three orders of magnitude more than its 9-km driver and requires case-by-case tuning. Machine-learning (ML) downscaling is cheap at inference, but most existing studies target a single near-surface or pressure-level wind component, and the choice of where the accuracy loss is evaluated—on the native model levels or on the AGL delivery levels—has not been treated as a design variable.

This thesis develops a generative diffusion framework that downscales 9-km WRF fields to 1-km, 3D wind fields on the native Arakawa C grid and delivers 11 AGL levels from 10 to 1000 m. The framework combines a residual stochastic-interpolant diffusion model with a 79.26M-parameter U-Net, a differentiable AGL interpolation layer for dual-space supervision, and a compressible divergence constraint discretized on the native staggered grid. Phases 0–3 are complete. The data and evaluation protocol are frozen; a 28-run input ablation identifies a compact variable set (V*); a 15-run loss study selects pure L1 as the data term and documents clean negative results for spectral, L2, divergence, vorticity, and extremum losses; dual-space supervision reduces AGL vector RMSE by 9.2% in the primary seed and vector shear RMSE by 20.5%, with the shear gain consistent across seeds and the RMSE gain seed-dependent; and a six-arm architecture study shows that a deterministic 79.26M U-Net reaches 0.8277 m s⁻¹ (−12.1% against the ensemble baseline), while a regression-plus-EDM arm achieves the best CRPS (0.3384). The remaining work will quantify skill degradation across 27→1 and 3→1 resolution gaps, extend the model to 10-minute temporal downscaling, and anchor the results against soundings and surface observations. The expected outcome is a physically constrained, probabilistic 3D downscaling method with a quantified cross-resolution operating envelope.

**Keywords:** low-altitude wind; 3D downscaling; diffusion model; WRF; dual-space supervision; above ground level; Shenzhen

# 2. Proposed Scientific Problem and Significance

## 2.1 The operational gap between weather models and low-altitude operations

Low-altitude economic activities share a common meteorological dependency: the wind field in the first kilometer of the atmosphere. Unmanned aerial vehicles are sensitive to gusts and to the vertical shear they must penetrate during climb and descent; urban air mobility concepts require route-level wind estimates inside street canopies and above rooftops; inspection and emergency missions require nowcasting of wind shifts in complex terrain and coastal zones. The most restrictive layer is not the whole boundary layer but the lowest few hundred meters, where take-off, landing, and safety margins are concentrated. A useful product must therefore be three-dimensional, must resolve the 1-km horizontal scale of the local terrain and coastline, and must update at minute-scale rather than at the 6-hour cadence of global analyses.

Numerical weather prediction has improved steadily over the past decades (Bauer et al., 2015), but the improvement has been largest at synoptic scales, not in the first hundred meters above the surface. Current operational products do not meet this combination. Global reanalyses and forecasts provide 0.25° (about 25 km) fields at hourly resolution; regional numerical weather prediction (NWP) provides 1–3 km fields but at hourly or 3-hourly cadence and at a computational cost that rules out routine high-resolution ensembles. The gap is both spatial and temporal, and it is largest exactly where the wind matters most: near the surface, where the model's lowest levels are far above the height of a drone, and in the vertical direction, where a single 10-m wind value is insufficient to describe the shear encountered during a climb.

## 2.2 Why dynamical downscaling is not a complete answer

Dynamical downscaling is the reference method. A regional model is nested inside a coarse analysis or forecast, and the fine-scale response to terrain, land–water contrast, and urban surfaces is simulated explicitly. The approach is physically defensible and, at 1-km grid spacing, begins to resolve the mesoscale circulations that a 9-km model misses. It is, however, expensive: the cost of a 1-km simulation is two to three orders of magnitude higher than that of its 9-km driver, and the cost grows further when the vertical resolution is refined or when an ensemble is required. It also requires careful configuration—nest placement, spin-up, boundary-layer scheme, urban canopy, and the frequency of boundary updates—and long integrations drift unless they are periodically reinitialized.

These properties are acceptable for case studies and for generating training data, but they are poorly matched to the operational requirement of a 10-minute update over a city-scale domain. The practical question is therefore not whether dynamical downscaling can produce the target field, but whether its essential output can be learned and reproduced at a small fraction of the cost.

## 2.3 Why existing machine-learning downscaling is not yet sufficient

ML downscaling has advanced rapidly, but three limitations recur. First, most studies target a two-dimensional field—usually the 10-m wind speed—or a small number of pressure levels. A 10-m wind map is useful for surface applications, but it does not describe the vertical structure that a low-altitude vehicle experiences. Pressure-level products are closer to a 3D description, but they are not the native representation of the regional model, and interpolating to them discards the model's own vertical coordinate and its consistency with terrain.

Second, the choice of target space is usually treated as an implementation detail. If the model is trained on native model levels, its loss weights each level by the number of grid points and by the mass thickness represented by that level; the delivered AGL product is then obtained by interpolation after training. If the model is trained on AGL levels, the loss directly optimizes the delivered product, but the vertical interpolation becomes part of the model and the native-level structure may be lost. These two choices define different optimization problems, and there is no systematic evidence on which is better for a 3D low-altitude product.

Third, physical consistency is often imposed after training or evaluated only qualitatively. A generated wind field can look realistic while violating mass continuity, especially on a staggered grid where the discrete divergence operator is not the same as the continuous one. The literature on physics-informed downscaling has shown that constraints can help, but it has also shown that a constraint applied to the wrong quantity—for example, to a single time step or to a diagnostic derived from the output—can suppress estimator noise rather than correct a physical bias.

## 2.4 The scientific problem

The proposal is organized around one overarching question: **how should a generative model be designed so that its three-dimensional wind output is accurate on the native model grid, consistent with the model's physics, and skillful on the AGL levels that low-altitude operations actually use?**

This question decomposes into four sub-problems.

**(P1) Target-space design.** A 3D downscaling model must represent U, V, and W on the native Arakawa C grid, where the three components live on different staggered positions and W lives on vertical interfaces. It must also deliver a common AGL grid for users. The mapping between the two spaces is a linear operator with fixed weights; the question is whether the accuracy loss should be computed before or after this operator, and whether a dual-space loss can retain the advantages of both.

**(P2) Physical consistency on the native grid.** Mass continuity is a differential constraint. On a staggered grid it must be discretized with the same stencil that defines the model's own divergence, and it must be applied in physical units with a density that is consistent with the terrain-following coordinate. A constraint that is imposed on the wrong grid or with the wrong density is not a physical constraint; it is a smoothing prior.

**(P3) Skill across resolution gaps.** A downscaling model trained on a 9→1 km pair may not transfer to a 27→1 km pair, because the coarse field contains less of the fine-scale variance. The relationship between the coarse–fine variance gap and the achievable skill is not well quantified. Without such a relationship, it is impossible to say whether a negative result at a larger gap is a failure of the method or a statement about the information content of the input.

**(P4) Probabilistic calibration and extremes.** A generative model produces an ensemble, and an ensemble is only useful if its spread is calibrated against its error. The atmospheric downscaling literature has repeatedly found that diffusion models improve distributional metrics such as CRPS while remaining under-dispersive in some regimes and over-confident in others. The thesis must therefore evaluate not only mean accuracy but also spread–skill consistency, rank histograms, and behavior on strong-wind days.

## 2.5 Significance

The methodological significance is threefold. First, the thesis treats the supervision space as an explicit design variable and provides a controlled comparison between model-level, AGL-only, low-level-weighted, and dual-space losses. This is a question that cuts across downscaling, super-resolution, and inverse problems, and the answer is not obvious from image super-resolution because the vertical coordinate of the atmosphere is not a second image dimension: it is a physical coordinate with a non-uniform metric.

Second, the thesis develops a discrete compressible divergence constraint on the native C grid and evaluates it as a physical regularizer rather than as a post-hoc correction. The constraint is applied to the single-step prediction in physical units, with a threshold calibrated from the truth field. This provides a template for imposing differential constraints on staggered geophysical fields.

Third, the thesis quantifies how downscaling skill degrades as the resolution gap increases. The 27→1 pair spans a factor of 27 in horizontal resolution, while the 9→1 and 3→1 pairs provide the development and intermediate cases; the coarse–fine variance decomposition provides a predictor of the achievable skill that is independent of the particular network. This is a step toward an operating envelope for ML downscaling, rather than a single-case demonstration.

The practical significance is direct. A 1-km, 10-minute, 3D wind product at a small fraction of the cost of a nested simulation would enable route planning, fleet management, and risk assessment for low-altitude operations. The same method can be reused for other coastal cities with similar terrain and land–water contrasts, and the evaluation protocol can be adopted by operational centers that need to certify a downscaling product before it is used.

## 2.6 Scope and delimitation

The study is deliberately bounded. It uses one month (July 2020) over Shenzhen and the surrounding Pearl River Delta, one regional model configuration (WRF, MYJ boundary layer), and one horizontal pair (9→1 km) for method development, with 27→1 and 3→1 pairs for the cross-resolution analysis. The vertical target is the lowest 1 km, represented by 23 native model levels and 11 AGL delivery levels. The observational anchor is limited to two Hong Kong surface stations and one IGRA sounding; no wind-profiler or Doppler lidar data are available. The thesis therefore makes claims about method behavior and internal consistency, not about operational forecast skill in all seasons. The limitations are stated again in Section 5.11 and are treated as part of the contribution rather than as caveats added at the end.

# 3. Current Status of International and Domestic Studies

## 3.1 Dynamical and statistical downscaling

Dynamical downscaling remains the reference against which any statistical method must be judged. A regional model such as WRF (Skamarock et al., 2019) is nested inside a global analysis or forecast, typically ERA5 (Hersbach et al., 2020) or an operational global forecast, and the fine-scale response to terrain, land–water contrast, and urban morphology is simulated explicitly. At 1-km grid spacing, the model begins to resolve the mesoscale circulations that a 9-km driver misses, including sea-breeze fronts, valley flows, and urban heat island circulations. The method is physically transparent and can be evaluated against observations in a way that a learned mapping cannot. Its limitation is cost: a 1-km simulation over a city-scale domain for one month requires a cluster, and the cost multiplies when the vertical resolution is refined, when the domain is enlarged, or when an ensemble is required. The method also depends on configuration choices—nest placement, spin-up, boundary-layer scheme, urban canopy, and boundary-update frequency—that are difficult to transfer from one city to another without retuning.

Data-driven global models (Pathak et al., 2022; Bi et al., 2023; Lam et al., 2023) have changed the coarse-input landscape, but they do not by themselves provide 1-km 3D wind. Benchmark efforts such as WeatherBench 2 (Rasp et al., 2024) have standardized global evaluation, but no comparable benchmark exists for 3D low-altitude downscaling. The thesis therefore treats the coarse input as given and asks what can be recovered from it at 1 km.

Statistical downscaling occupies the opposite corner. Methods such as the delta method, bias correction and spatial disaggregation (BCSD), analog methods, and quantile mapping are cheap and interpretable, and they are widely used for climate-impact studies. Their common assumption is that the statistical relationship between large-scale and local variables is stationary and approximately linear. That assumption is reasonable for monthly means and for variables with a strong large-scale control, but it is weak for wind, where the local field is shaped by terrain, land–water contrast, and boundary-layer processes that are not linear functions of the coarse state. Statistical methods also tend to produce smooth fields: they reproduce the mean and the variance of the training period but not the intermittent, small-scale structures that dominate gusts and shear.

## 3.2 Discriminative deep learning

The first generation of deep-learning downscaling borrowed directly from image super-resolution. SRCNN, SRResNet, U-Net (Ronneberger et al., 2015), Uformer (Wang et al., 2022), SwinIR (Liang et al., 2021), and their variants learn a mapping from a coarse field to a fine field using paired data, and they can be trained with a pixel-wise loss in a fraction of the time required by a dynamical model. Early studies focused on wind speed at 10 m or on a single near-surface variable, and they demonstrated that a convolutional network can outperform bilinear or bicubic interpolation on standard error metrics.

A representative and unusually careful evaluation is that of Ericson et al. (2025), who downscaled ECMWF-IFS fields from about 9 km to 1 km over Switzerland and compared SRCNN, SRResNet, DeepRU, ViT, Uformer, and a new Windflow-SRnet. The best model achieved a mean absolute error of 0.99 m s⁻¹, compared with 1.52 m s⁻¹ for linear interpolation—a reduction of about 35%. The Uformer family was the strongest, and the authors concluded that discriminative regression is already competitive for 10-m wind. They also found that cross-terrain generalization is limited and that a model trained in one region must be retrained or fine-tuned for another. The study is important because it establishes a fair baseline and because it shows that architecture choice matters less than the input and the training distribution.

Discriminative models have two structural limitations for the present problem. First, they produce a conditional mean, so they are smooth by construction: a pixel-wise loss cannot represent the multiple fine-scale fields that are consistent with the same coarse input. Second, they are usually trained on a single-level or two-dimensional target. Extending them to 3D is not simply a matter of adding channels, because the vertical coordinate has a non-uniform metric and because the three wind components are coupled by continuity.

## 3.3 Generative models: GANs and diffusion

Generative models address the smoothness limitation by learning a conditional distribution rather than a conditional mean. Generative adversarial networks (GANs) were the first to be applied to atmospheric super-resolution. Stengel et al. (2020) used an adversarial loss to generate high-resolution wind and solar fields and showed that the generated fields reproduce the observed spatial structure better than a pixel-wise network. Benton et al. (2025) extended the idea to a three-level cascade and produced a 24-year, 2-km, 5-minute wind resource dataset for Ukraine from ERA5 at 30 km, using the North American Wind Toolkit as high-resolution supervision. The generated dataset reproduces the historical fidelity and the spatiotemporal variability of the dynamical downscaling at about two orders of magnitude lower cost. The same study is notable for using real coarse–fine pairs rather than synthetically coarsened high-resolution data, which removes a common source of optimistic bias.

GANs have also been used at the microscale. Dettling et al. (2025) trained a compound GAN to map approximately 1-km mesoscale fields to 30-m turbulent fields over complex terrain, with high-resolution terrain as a conditional input. The model generates a 90 km × 180 km domain in seconds on a single GPU and reproduces turbulence statistics that are consistent with WRF-LES. Because the microscale flow is chaotic, the target is a distribution rather than a unique field, and the evaluation is correspondingly distribution-based. Kurihana et al. (2023) applied a physics-informed pixel-wise self-attention GAN to a 3D wind field with eight near-surface levels, upscaling by a factor of nine in each horizontal direction. The vertical self-attention was designed to learn convective organization, and the model reduced the computational cost relative to LES by about 89.7 times. The work is explicitly a preliminary prototype, but it demonstrates that a 3D wind target is tractable and that the vertical axis requires a dedicated architectural treatment.

Diffusion models have recently become the strongest generative approach for atmospheric downscaling. The denoising diffusion probabilistic model (DDPM) of Ho et al. (2020) and the score-based formulation of Song et al. (2021) learn to reverse a noising process, and the EDM reformulation of Karras et al. (2022) provides a clean preconditioning and sampling framework. The stochastic interpolant (SI) formulation of Albergo and Vanden-Eijnden (2023) generalizes the same idea to a continuous-time interpolation between the coarse and fine states and is particularly convenient when the coarse field is used as a conditional input.

The most direct precedent for this thesis is CorrDiff. Mardani et al. (2025) combined a deterministic U-Net that predicts the conditional mean with an EDM diffusion model that learns the residual, and downscaled ERA5 at 25 km to WRF at 2 km over Taiwan—a factor of 12.5. The two-step design preserves the point accuracy of regression while adding a generative correction for the unresolved scales. CorrDiff improved CRPS, power spectra, and the representation of fronts and typhoons relative to regression and interpolation, and it required only about 12 sampling steps. The authors reported that inference was about two orders of magnitude faster than a 928-core WRF simulation and about three orders of magnitude more energy-efficient, while noting that ensemble calibration remained unresolved.

Sun et al. (2026) adapted the CorrDiff framework to a Chinese regional domain at 3 km, using CMA-GFS and a data-driven global model as coarse inputs and extending the target from surface fields to six pressure levels. A global residual connection with a bilinear identity skip improved the accuracy, and the downscaled fields were competitive with the operational CMA-MESO regional model for many variables. The study also found a pattern that recurs in the literature: the deterministic regression was better on point-wise MAE, while the diffusion model was better on CRPS and on the realism of small-scale radar echoes. This division of labor is directly relevant to the present thesis, which must decide whether its operational product is a deterministic field, an ensemble, or both.

## 3.4 Three-dimensional and urban wind

The 3D wind literature is smaller than the 2D literature but growing. Kurihana et al. (2023) is the clearest precursor for a 3D atmospheric target, although the domain is idealized and the target is limited to eight near-surface levels. U3DWind (Zhou et al., 2026) provides a complementary resource: a GPU-accelerated lattice-Boltzmann LES dataset for five Chinese megacities (Beijing, Shanghai, Guangzhou, Shenzhen, and Hong Kong) at 10-m grid spacing, with 720 stationary scenarios and five urban air mobility tasks. One of those tasks—reconstructing a full field from sparse sensors—is mathematically isomorphic to downscaling, and the dataset establishes a benchmark for urban 3D wind. The limitation is that the LES is driven by idealized or prescribed boundary conditions and does not represent the full synoptic-to-local coupling that a WRF-based downscaling system must learn.

Wu et al. (2025) approached the same problem from turbulence physics. They pretrained a library of SRGAN experts on a single direct numerical simulation of homogeneous isotropic turbulence, indexed the experts by the Taylor microscale, and reconstructed small-scale turbulence in unseen flows without target-domain training data. The result is a strong demonstration of zero-shot generalization across Reynolds numbers and boundary-layer types, and it suggests that scale-indexed experts may be a useful alternative to a single monolithic network. The method is not directly applicable to the mesoscale-to-local problem, where the coarse field contains deterministic terrain forcing rather than a statistically stationary cascade, but it reinforces the importance of scale-aware evaluation.

## 3.5 Domestic progress

China has both the operational need and the modeling infrastructure for this problem. CMA-GFS provides global forecasts at about 25 km, and CMA-MESO provides regional forecasts at about 3 km; both are used operationally for aviation and severe-weather warnings. The low-altitude economy has been designated a strategic sector in several national and municipal plans, and Shenzhen has become a pilot city for drone logistics and urban air mobility. The observational network is dense at the surface—including automatic weather stations, wind towers, and boundary-layer profilers in some districts—but vertical profiles remain sparse. The operational radiosonde network provides two soundings per day at a limited number of sites, and Doppler lidar and wind profiler data are not routinely available over the urban core.

The Chinese ML downscaling literature has followed the international trend: most studies target 10-m wind or 2D surface fields, and a smaller number target pressure levels. Sun et al. (2026) is the most directly relevant because it applies a CorrDiff-style model to a Chinese domain and because it evaluates against an operational regional model. U3DWind (Zhou et al., 2026) is the most relevant 3D dataset, but it is an LES benchmark rather than a synoptic downscaling system. To the best of our knowledge, no published study has combined a WRF-native 3D target, an AGL delivery grid, a systematic comparison of supervision spaces, and a native-grid physical constraint in a single framework.

## 3.6 Synthesis: five gaps and the positioning of this thesis

The literature can be summarized by five gaps.

**G1. Target dimensionality.** Most ML downscaling studies produce a 2D near-surface field or a small number of pressure levels. A 3D field on the native model grid, with W on vertical interfaces and U/V on staggered horizontal faces, is rare.

**G2. Target space.** Studies that do produce 3D fields usually train on pressure levels or on a regridded Cartesian product. The native model coordinate—terrain-following eta levels—is the space in which the regional model's physics is defined, and it is the space in which mass continuity is naturally discretized. Training outside that space introduces an interpolation that is difficult to undo.

**G3. Supervision space.** The choice between model-level and AGL supervision has not been isolated as a design variable. Existing work either trains on the native grid and interpolates afterward, or trains on a delivery grid and accepts the loss of native structure. There is no controlled comparison, and there is no evidence on whether a dual-space loss can retain both.

**G4. Physical consistency.** Physics-informed losses are often applied as post-hoc corrections or as soft penalties on derived diagnostics. A constraint that is discretized on the native staggered grid, with a density consistent with the terrain-following coordinate and a threshold calibrated from the truth field, is uncommon.

**G5. Cross-resolution and calibration.** The relationship between the coarse–fine variance gap and the achievable skill is not quantified, and ensemble calibration is usually reported as an open problem rather than as a measured property. A downscaling method without an operating envelope is difficult to transfer to a new region or a new coarse resolution.

Table 1 positions the present work against the most relevant studies. The table is not a claim that the other studies are deficient; each was designed for a different target. It is a statement of what is missing for the specific combination of requirements that low-altitude operations impose.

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

The table makes the contribution visible: the thesis is not simply another downscaling experiment. It is a controlled study of how the target space, the supervision space, and the physical constraint interact when the product is a 3D low-altitude wind field.

# 4. Specific Contents, Objectives and Key Scientific Problems

## 4.1 Overall objective

The overall objective is to develop and evaluate a generative diffusion method that produces 1-km, 3D wind fields from 9-km WRF fields, delivers them on an AGL grid suitable for low-altitude operations, and remains physically consistent and probabilistically calibrated. The method is developed on the Shenzhen case, where the combination of complex terrain, a rugged coastline, and a dense urban canopy produces a wind field that is both scientifically interesting and operationally relevant.

The objective is deliberately stated as a method-plus-evaluation objective rather than as a single-number accuracy target. A downscaling system that is accurate on average but under-dispersed, physically inconsistent, or transferable only to the training month is not a solution. The thesis therefore treats accuracy, calibration, physical consistency, and cross-resolution behavior as four co-equal evaluation axes.

## 4.2 Research contents

The work is organized into four work packages.

**WP1. Data, variable system, and evaluation protocol.** Build the native-grid archive for the fine and coarse domains, define the variable set and the normalization, implement the AGL operator, freeze the train/valid/test split, and establish the evaluation protocol before any model comparison. This package is complete (Phase 0).

**WP2. Generative 3D downscaling: architecture, supervision space, and physical constraint.** Compare direct and residual output, ablate the input variables, select the data loss, compare UNet, SwinIR, and EDM, introduce the differentiable AGL layer and the dual-space loss, and implement the native-grid divergence constraint. This package is complete at the level of the main pre-registered comparisons (Phases 1–3); a secondary ablation review remains.

**WP3. Cross-resolution and temporal downscaling.** Quantify how skill degrades when the coarse input is 27 km or 3 km instead of 9 km, test a multi-scale joint model and a cascade, and extend the method from hourly to 10-minute output using the five intermediate fine frames that are already archived. This package is the immediate next step (Phases 4–5).

**WP4. Generalization, robustness, and observational anchoring.** Test the transfer between MYJ and YSU boundary-layer schemes, test the sensitivity to eta-coordinate mismatch, validate against surface stations and the IGRA sounding, and analyze representative cases. This package completes the thesis (Phase 6).

## 4.3 Key scientific problems

The four sub-problems introduced in Section 2.4 are the key scientific problems. They are restated here in the form in which they will be answered.

**K1. How does the choice of supervision space change the accuracy and the physical structure of a 3D downscaled wind field?** The comparison is between four losses: model-level only, AGL only, model-level with low-level weighting, and dual-space. The evaluation is on the AGL delivery grid, but the native-level accuracy and the vertical structure will also be reported, because a gain on the delivery grid that comes at the cost of the native field is not a gain for a 3D product.

**K2. Can a compressible divergence constraint on the native C grid improve physical consistency without unacceptable accuracy loss, and what does the constraint actually act on?** The constraint is applied to the single-step prediction in physical units. The diagnostic question is whether the constraint reduces a physical bias or merely suppresses estimator noise. The phase 2 probe—comparing the model's output divergence with the truth divergence—is the basis for the answer.

**K3. How does downscaling skill depend on the coarse–fine variance gap, and can the gap predict the achievable skill?** The 27→9, 9→3, 3→1, and 27→1 pairs provide a controlled sequence. The gap decomposition (the fraction of fine-scale variance that is not explained by the coarse field) is computed independently of any model, so it can be used as a predictor. The test is whether the relative gain over interpolation follows the gap rather than the nominal scale ratio.

**K4. How well calibrated is the generative ensemble, and where does it fail?** The evaluation compares CRPS, spread–skill, and rank histograms across the SI, EDM, and SwinIR ensembles. The diagnostic question is whether the under-dispersion is a constant scale error or a regime-dependent one, for example on strong-wind days or in the upper part of the 10–500 m layer. A method that is accurate on the mean but over-confident in those regimes is not suitable for operational risk assessment.

## 4.4 Hypotheses and success criteria

The thesis is organized around four hypotheses. They are stated with the evidence that would support or falsify them, so that the results cannot be reinterpreted after the fact.

**H1. Dual-space supervision improves AGL skill without degrading native-level skill.** Success: a reduction of at least 5% in AGL vector RMSE relative to model-level supervision, with no more than a 2% increase in native-level RMSE. Preliminary evidence: −9.2% AGL RMSE and −20.5% shear RMSE, with no degradation at 500–700 m AGL in the single-seed comparison; the native-level check itself remains to be run. The hypothesis is supported but not yet confirmed across seeds.

**H2. A native-grid divergence constraint reduces the divergence residual, but at a measurable accuracy cost; the cost is attributable to noise suppression rather than to physical bias.** Success: a reduction of at least 20% in the 95th percentile of the output divergence, a quantified RMSE cost, and a probe showing that the unconstrained output divergence is already close to the truth. Preliminary evidence: the divergence arm reduced the output divergence P95 by 9.7% and the exceedance fraction by 16.5%, at a +8.6% RMSE cost; the probe showed that the unconstrained output divergence (5.5 × 10⁻⁴ s⁻¹) was already close to the truth (4.9 × 10⁻⁴ s⁻¹). The preliminary evidence supports the “noise suppression” interpretation and does not support a claim of improved accuracy.

**H3. Skill degradation across resolution gaps is predicted by the coarse–fine variance gap, not by the nominal scale ratio.** Success: the relative gain over interpolation is ordered by the gap fraction, and the 27→1 case follows the pre-registered interpretation bands. The gap fractions are 2.6% (27→9), 20.4% (9→3), 15.8% (3→1), and 55.7% (27→1). The non-monotonicity between 9→3 and 3→1 is itself a result: it shows that the gap is not a simple function of the scale ratio.

**H4. A regression-plus-EDM model improves distributional metrics relative to a deterministic regression and a GAN, but does not improve point RMSE or shear; calibration remains incomplete.** Success: a lower CRPS than the alternatives, a spread–skill ratio closer to one, and a documented residual under-dispersion. Preliminary evidence: EDM achieves the best CRPS (0.3384) but a higher RMSE (0.8715) than regression (0.8277) and a shear improvement of only −1.3%; its spread–skill ratio is 0.87–0.91 and its mean rank is 7.09. The hypothesis is supported.

## 4.5 Deliverables

The thesis will produce four deliverables. The scientific deliverables are two journal papers: one on the method (Phases 0–3: 3D target, supervision space, native-grid constraint, and the clean negative results) and one on the application and evaluation (Phases 4–6: cross-resolution envelope, temporal downscaling, and observational anchoring). The technical deliverables are an open, reproducible codebase with the data protocol, the configuration files, and the evaluation scripts, and a prototype that produces a 1-km, 10-minute, 11-level AGL wind field from a coarse WRF input. A patent application on the differentiable AGL interpolation layer and the dual-space supervision scheme will be submitted before the method paper is published; a software copyright registration will cover the implementation.

## 4.6 Boundaries

The thesis does not attempt to produce an operational forecast system, to assimilate observations, or to cover all seasons. It does not claim that a model trained on July 2020 will generalize to winter or to a different city without retraining. It does not attempt to resolve turbulence at the meter scale; the target is the 1-km, 10-minute field, and the smallest resolved scales are those that the WRF simulation itself contains. These boundaries are stated in advance because they define the claims that the thesis will and will not make.

# 5. Proposed Research Plan and Feasibility

## 5.1 Study area and simulation

The study domain is Shenzhen and the surrounding Pearl River Delta, a region where low-altitude operations are expanding rapidly and where the wind field is shaped by four competing influences: a complex coastline, a mountain range to the east, a dense urban canopy, and the South China Sea monsoon. July 2020 is chosen because it contains the full range of conditions that matter for the method: synoptic southwesterly flow, strong daytime sea-breeze circulations, convective outflows, and a typhoon-influenced strong-wind episode near the end of the month. The month is not a climatological sample, and the thesis does not claim seasonal generality; it is a controlled testbed in which the same synoptic sequence is available at four resolutions.

The simulation uses WRF-ARW version 4 (Skamarock et al., 2019) with four one-way nests at 27, 9, 3, and 1 km (d01–d04). The 1-km nest covers the Shenzhen–Hong Kong–Dongguan core and the adjacent coastal waters. The vertical grid has 61 levels, with the lowest 20 mass levels below 1 km and 40 mass levels below 2 km. The MYJ boundary-layer scheme (Janjić, 1994; Mellor & Yamada, 1982) is used for the development experiments; a parallel YSU simulation is reserved for the generalization test in Phase 6. The simulation is run for July 2020 and produces 744 hourly coarse frames. The 1-km nest is saved every 10 minutes, giving six frames per hour and 4,464 frames per boundary-layer scheme. The archive therefore contains 8,928 fine files (about 44 GB) and 1,488 coarse files (about 18 GB), with 744 hourly pairs available for the spatial experiments and five intermediate fine frames per hour available for the temporal experiments in Phase 5.

The choice of a single month is a deliberate compromise. A multi-season archive would be preferable for a production model, but it would multiply the data volume and the training cost, and it would not change the methodological questions that the thesis addresses. The month is long enough to contain 528 training hours, 72 validation hours, and 144 test hours, and the test blocks are chosen to include both a relatively quiescent period and the strong-wind episode. The limitation is stated explicitly: the model is a July model, and its transfer to other seasons is a question for future work rather than a claim of this thesis.

## 5.2 Native-grid data engineering

The data are stored on the native Arakawa C grid rather than on a regridded Cartesian product. This choice is central to the thesis. In the C grid, U lives on the west–east faces, V on the north–south faces, and W on the vertical interfaces; the three components are not collocated, and the discrete divergence operator that the model uses is defined on this staggered arrangement. Regridding to a collocated product before training would destroy the structure that the physical constraint is designed to respect.

The fine-grid shapes are 40 stored mass levels for U and V, 41 stored interfaces for W, and 100 × 121 horizontal points after the native faces are placed on a common canvas. The training target uses the lowest 23 mass levels—the 20 levels below 1 km plus three background levels—and the corresponding 24 W interfaces. The target tensor therefore has 72 channels: 23 U levels, 23 V levels, 24 W interfaces, and the 10-m U and V components. The input tensor has 146 channels: 74 condition channels and the 72-channel coarse state. The canvas is assembled by placing each staggered field on the common grid and folding the vertical dimension into channels; the virtual row and column at the canvas edge are filled by edge replication, and the loss is evaluated only on valid points.

The coarse-to-fine mapping uses a precomputed four-point regridding operator (nearest source node plus inverse-bilinear weights) that is built once from the WRF coordinates and reused for every field and every experiment. The operator is constructed separately for the mass, U, V, and W grids, so that the coarse field is mapped to the same staggered positions as the fine target. The coordinate reconstruction error is 0.13 m in latitude and 1.13 m in longitude, with no invalid points. The eta-coordinate consistency check shows a maximum deviation of 2.9 × 10⁻⁸ between the archive and the namelist, and the point-by-point comparison with the original wrfout files shows a maximum deviation of zero. These checks are not cosmetic: a silent misalignment between the coarse and fine grids would produce a residual field that is dominated by geometric error, and every subsequent conclusion about the model would be contaminated.

Normalization is performed separately for the coarse and fine archives, using statistics computed only on the training blocks. U and V are given zero mean and a per-level standard deviation, with the two components sharing the same scale at each level. W is normalized independently because its variance and its physical role are different. The log of the roughness length and the log of the AGL height are normalized as log quantities, and the MOST variables are transformed before normalization: RMOL is converted to z/L and then passed through a signed logarithm, while UST and PBLH are logged. The 2D static fields use domain-wide statistics. The time encoding and cos(SZA) are not normalized. The normalization file is saved with the model so that inference can be reproduced exactly.

The AGL operator is the bridge between the native model grid and the delivery grid. It interpolates the model-level wind to 11 target heights—10, 30, 50, 70, 100, 150, 200, 300, 500, 700, and 1000 m—using linear interpolation in ln z, with per-pixel weights computed from the 1-km static z_agl field. The 10-m level is anchored to the model's U10 and V10 rather than to the lowest mass level, because the lowest mass level is typically tens of meters above the surface and would bias the 10-m product. The same operator is used in training, in evaluation, and in the loss, so there is no discrepancy between the interpolation that the model learns and the interpolation that the evaluation applies. The round-trip error of the operator—interpolating the model levels to AGL and then back to the model levels—is 0.146 m s⁻¹ for U and 0.155 m s⁻¹ for V, with 95th percentiles of 0.300 and 0.319 m s⁻¹. Against a same-frame signal RMS of 1.31 m s⁻¹, this is about 11% and is small relative to the task error of about 31%. The synthetic ln z field round-trips to 9.5 × 10⁻⁷.

The train/validation/test split is defined on ten continuous blocks of the month. Validation uses block 0 (1–3 July), test uses block 5 (16–19 July) and block 9 (30–31 July), and training uses the remaining blocks. The split is 528 h for training, 72 h for validation, and 144 h for testing, or 71.0%, 9.7%, and 19.4% of the month. The held-out blocks are not adjacent to each other, which reduces the risk that autocorrelation across the block boundary inflates the test score. The split file is frozen and is shared by every experiment; a model comparison that uses a different split is not comparable, and the thesis treats this as a hard rule.

## 5.3 Variable system and data provenance

The variable set used in the thesis is the result of the Phase 1 ablation, not an a priori list. It contains the coarse U and V on 23 levels, the coarse z_agl on 23 levels, the coarse log z0, the cosine of the solar zenith angle, and the fine-grid static geometry (terrain height and per-level z_agl). The target is the fine U, V, and W on the native grid plus the 10-m wind. The residual output is the difference between the fine field and the coarse field regridded to the fine grid; the model therefore learns the increment that the coarse field cannot represent, rather than the full field.

Several of these variables are not provided as files by the advisor and were constructed by the project. The distinction matters, and it is stated here explicitly rather than buried in a data appendix.

**Table 2. Provenance of the input variables.**

| Variable | Provenance | Construction and validation |
|---|---|---|
| Coarse U, V, W, θ, PH, surface fields | Provided (WRF d02 archive) | Extracted from wrfout on the native C grid; eta consistency checked to 2.9 × 10⁻⁸ |
| Fine U, V, W, U10, V10 | Provided (WRF d04 archive) | Extracted every 10 min on the native C grid; shapes checked against the WRF grid |
| Terrain height (HGT) | Provided (WRF static) | Used as the reference for z_agl and for the AGL operator |
| Per-level z_agl | Derived | PHB/g − HGT, not PH; the algorithm is prescribed by the advisor's outline |
| Coarse log z0 (monthly) | **Constructed** | The advisor did not provide a z0 file because wrfout does not output ZNT. The field was reconstructed offline from the shared WPS static geography (MODIS land cover and monthly green fraction) using the Noah Z0BRD formula with VEGPARM.TBL; water surfaces use the monthly table value |
| cos(SZA) | **Constructed** | Astronomical formula evaluated at the domain coordinates and time; validated against the WRF COSZEN output (maximum difference 0.007; lag-1 autocorrelation 0.996) |
| Coarse 10-m wind proxy | **Constructed** | The coarse archive does not contain U10/V10; the lowest-level coarse wind is de-staggered to mass points and regridded, and this proxy is used only for the coarse 10-m channels of the residual state |
| Land-cover and green-fraction fractions | **Constructed** | Offline aggregation of the MODIS/static geography to the fine grid; used as static input channels |
| Dry-air density ρ | **Constructed (diagnostic)** | Hydrostatic integration of psfc and θ with qv ≈ 0 (error about 1%); used only in the divergence loss, never as a network input |

The log z0 reconstruction deserves a separate note because it is the item most likely to be questioned. The advisor's outline lists log z0 as a required input, but no z0 file was supplied; the WRF output does not include ZNT. The project therefore rebuilt the field from the static geography that accompanies the WRF run: the MODIS land-cover classes and the monthly vegetation fraction were mapped to the Noah Z0BRD formula through VEGPARM.TBL, and water points were assigned the monthly table value. The reconstruction is documented in the Phase 0 report and is reproducible from the shared static archive. It is a project-built input, not an advisor-provided product, and every report that uses it must say so.

A second clarification concerns the vertical dimension. The advisor's outline specifies “all model layers below 2 km” in a parenthetical note, which corresponds to 40 mass levels. The current experiments use 23 levels: the 20 levels below 1 km plus three background levels. The reason is that the delivered target is below 1 km, and the 23-level configuration was frozen at Checkpoint A to keep the training cost and the channel count manageable. The archive stores both the 0–39 mass levels and the 0–40 W interfaces, so the 40-level configuration can be rerun without re-extracting the data. The final choice will be confirmed with the advisor, and the thesis will report the sensitivity of the main conclusions to the number of levels. All results in the present report use the 23-level configuration.

A third clarification concerns the diffusion implementation. The advisor's outline suggested using PhysicsNeMo for the diffusion corrector. The project implemented the corrector directly, with Karras preconditioning and Heun sampling in the CorrDiff two-step style, because PhysicsNeMo introduced a PyTorch dependency conflict and offered no scientific advantage for this configuration. The interface is equivalent: a deterministic regression provides the conditional mean, and a diffusion model learns the residual. The scientific requirements—two-step training, deterministic evaluation of the mean, ensemble evaluation of the distribution—are preserved.

## 5.4 Model and training

The model is a conditional stochastic-interpolant diffusion model with a U-Net backbone. The backbone has an inner width of 64 channels, 79.26M parameters, and 146 input channels; it predicts the 72-channel residual. The fine-grid static fields are injected at the middle of the encoder–decoder path, where the spatial resolution is closest to the scale of the terrain and land-cover contrasts. The diffusion uses ten timesteps, which corresponds to eleven Euler integration steps from the noise to the data; the small number of steps is deliberate, because the operational requirement is a fast inference and because the residual field is already close to the target.

The training target is the residual r = y − y0, where y is the fine field and y0 is the coarse field regridded to the fine grid. The model is trained with a regression loss on the conditional mean and with the diffusion loss on the residual. At inference, two products are available: a deterministic product obtained by setting the noise to zero and integrating the probability-flow ODE, and an ensemble obtained by sampling the initial noise. The deterministic product is used for point-wise metrics; the ensemble is used for CRPS, spread–skill, and rank histograms. The two products are evaluated separately, because a method that is good on one is not necessarily good on the other.

Training uses Adam (Kingma & Ba, 2015) with a learning rate of 2 × 10⁻⁴, early stopping with a patience of 40 epochs, and two seeds for the key arms. The learning rate is not a free parameter: the Phase 2 experiments showed that a rate of 5 × 10⁻⁴ produces intermittent training collapses, in which the training and validation losses jump from about 0.11–0.13 to 0.27–0.30 within a few epochs and then recover. The collapse is not a NaN event, and a patience of 40 can terminate a run that would have recovered. Lowering the rate to 2 × 10⁻⁴ eliminated the collapse in a 147-epoch run and produced a validation loss of 0.9574, statistically indistinguishable from the 0.9601 of the stable baseline. This is an engineering finding with scientific consequences: a result obtained at the higher rate may be a lower bound rather than a converged value, and the thesis reports the learning rate for every arm.

The six-arm architecture study compares a 79.26M UNet regression, a second seed of the same regression, a regression-plus-EDM arm, a 19.01M SwinIR, and a 19.87M UNet, against the 16-member SI ensemble baseline. The capacity-matched comparison is important: the SwinIR and the small UNet have almost the same parameter count, so the difference between them is a difference of architecture rather than of capacity. The large UNet has four times the parameters, so its advantage over the small models is a capacity effect. The study is designed to separate these two effects, and the results are reported in Section 6.4.

The compute budget is modest by the standards of the field. The project has used 482.71 GPU hours across 125 jobs from 17 July to 31 October 2026, including 90.73 hours for the Shenzhen experiments, 233.34 hours for Phases 0–1, 118.17 hours for Phase 2, and 39.91 hours for Phase 3. Phase 4 is budgeted at about 25 GPU hours for the 27→1 arm, and Phases 5–6 are estimated at 30–50 GPU hours. The remaining work is therefore well within the available allocation, and the main constraint is queue latency rather than compute.

## 5.5 Dual-space supervision

The central methodological experiment is the comparison of four supervision spaces. The model, the data, the architecture, and the optimizer are held fixed; only the space in which the accuracy loss is computed changes.

**Method 1 (model-level supervision).** The loss is computed on the native model levels. After training, the output is interpolated to the AGL grid with the standard operator. This is the conventional approach: the model is trained where the physics is defined, and the delivery grid is a post-processing step.

**Method 2 (dual-space supervision).** The output is passed through a differentiable AGL interpolation layer that uses the same per-pixel weights as the evaluation operator. The accuracy loss is computed on the AGL grid, while the physical constraint remains on the model grid. The 10-m wind channels bypass the interpolation layer because they are already at the surface. The total loss is L = L_model + λ L_AGL, with λ = 0.339, U and V weighted by 1.0, and W weighted by 0.5. The value of λ was chosen so that the AGL term and the model-level term have comparable magnitude at initialization (data mean 0.1020 versus AGL mean 0.3006), not by tuning on the test set.

The motivation is straightforward. The delivered product is defined on the AGL grid, and a loss that is computed on the model levels weights each level by the number of grid points and by the mass thickness it represents, not by its importance for the delivery. A model-level loss can therefore be optimal for the native field and suboptimal for the product. The opposite extreme—an AGL-only loss—optimizes the product but discards the native-level structure, and it can produce a field that is accurate at the 11 delivery levels and unphysical between them. The dual-space loss is an attempt to retain both: the AGL term aligns the optimization with the product, and the model-level term preserves the vertical structure and the physical constraint.

The preliminary results support the mechanism but also reveal its limits. Dual-space supervision reduces the AGL vector RMSE from 0.9574 to 0.8697 (−9.2%, 95% CI [−0.1030, −0.0721]) and the shear RMSE from 0.00885 to 0.00704 (−20.5%, CI [−0.00201, −0.00164]). A decomposition into a low-level-weighting arm and a joint arm attributes about 76% of the gain to the reweighting of the low levels and about 24% to the spatial alignment (CI [−0.0299, −0.0112]). The gain is not uniform across seeds: a second seed is essentially unchanged (−0.01%), a third seed gains 5.6%, and the three-seed mean is −4.9%, while the shear gain is consistent across seeds (−13.7% to −20.5%). The honest conclusion is that the AGL gain is real but seed-sensitive, and that the shear gain is the more robust part of the result. The thesis will repeat the comparison with more seeds and will report the seed distribution rather than a single number.

## 5.6 Physical constraint on the native grid

The physical constraint is a compressible divergence penalty. On the C grid, the discrete divergence at a mass point is computed from the staggered U, V, and W using the same finite-difference stencil that the model uses for its own dynamics, and the density is obtained by hydrostatic integration of psfc and θ with qv ≈ 0. The constraint is applied to the single-step prediction ŷ1 in physical units, not to the normalized residual and not to a post-processed field. The threshold τ is calibrated from the 95th percentile of the divergence residual of the truth field, so that the penalty is inactive for a field that is already consistent with the truth. The loss is a hinge penalty, max(0, |D| − τ), and its weight is calibrated by a probe so that it is of the same order as the data term.

The Phase 2 experiments show a clear but uncomfortable result. The divergence arm reduces the output divergence P95 by 9.7% and the exceedance fraction by 16.5%, but its RMSE is 1.0460, which is 8.6% worse than the L1 baseline of 0.9601. A probe explains why: the unconstrained model's output divergence is already 5.5 × 10⁻⁴ s⁻¹, close to the truth value of 4.9 × 10⁻⁴ s⁻¹, so the constraint is not correcting a large physical bias. What it suppresses is estimator noise—the high-frequency component of the predicted divergence that is not present in the truth. The constraint is therefore best interpreted as a regularizer that trades a small amount of accuracy for a smoother, more physical-looking field, not as a route to better accuracy.

This interpretation shapes the thesis. The constraint will be evaluated as a trade-off, with both the divergence reduction and the accuracy cost reported. The thesis will not claim that the constraint improves the RMSE; it will claim that the constraint changes the error structure in a measurable way and that the change is consistent with noise suppression. If the final model can retain the divergence reduction at a smaller accuracy cost—for example, by applying the constraint only to the W component or by using a soft threshold—that will be reported as an improvement. If not, the negative result is itself useful, because it warns against treating a physics-informed loss as a free accuracy gain.

## 5.7 Evaluation protocol

The evaluation protocol was frozen at Checkpoint A and is shared by every experiment. The primary metric is the pooled vector RMSE over the nine AGL levels from 10 to 500 m, computed over the 144-h test set. “Pooled” means that the squared errors are summed over all hours, grid points, and levels, and the square root is taken once; this weights each level by its number of valid points rather than giving each level an equal weight. The primary metric is reported with a paired moving-block bootstrap confidence interval (block length 24 h, 2,000 resamples), and a 12-h block length is reported as a robustness check because the test set contains only six days.

The shear metric is the vector shear error, defined as the difference between the predicted and true vertical gradient of the horizontal wind, (∂V/∂z), between adjacent AGL levels. It is computed for the eight pairs from 10–30 m to 300–500 m and is reported in m s⁻¹ per m. The shear metric is important because a model can be accurate in the mean wind and still misrepresent the vertical structure that a drone experiences during a climb.

The probabilistic metrics are CRPS, the spread–skill ratio, the rank histogram, and the mean rank. The spread–skill ratio is the ratio of the ensemble spread to the RMSE; a value near one indicates a calibrated ensemble, a value below one indicates under-dispersion, and a value above one indicates over-dispersion. The rank histogram is computed over the 16-member ensemble, and the mean rank is reported alongside the histogram because a U-shaped histogram can be caused by a few extreme cases. The ensemble metrics are computed on the same test set and with the same AGL operator as the point metrics.

The physical metrics are the output divergence P95 and exceedance fraction, the power spectrum, the probability density function, and the 95th and 99th percentiles. The spectrum is computed on the native grid and on the AGL grid; the comparison with the truth spectrum shows whether the model reproduces the small-scale variability or smooths it out. The PDF and the extremes show whether the model is over-confident in the tails.

The evaluation is stratified by day and night, urban and rural, weak and strong wind, and height relative to the PBL top. The stratification is not an afterthought: a model that is good on average but poor in the urban canopy or in the strong-wind regime is not suitable for low-altitude operations. The strata masks are computed from the static fields and the coarse meteorology, and they are applied identically to every arm.

The baselines are bicubic interpolation, the coarse field regridded with the project operator, the deterministic regression, the ensemble mean, and—for the temporal experiments—linear interpolation between the hourly frames. A comparison that reports only the best arm against a weak baseline is not informative; the thesis reports the full ladder.

The observational anchor is limited but useful. The Hong Kong GHCNh stations 45039 and 45045 provide 3-hourly surface wind within the domain, and the IGRA station 45004 at King's Park provides two soundings per day. The surface stations are used to check the 10-m wind and the diurnal cycle; the sounding is used to check the vertical profile and the inversion height. No wind profiler or Doppler lidar is available, so the vertical validation is limited to one site and two times per day. The thesis states this limitation explicitly and does not over-interpret a single profile.

## 5.8 Phase 4: cross-resolution downscaling

Phase 4 asks how the method behaves when the coarse input is not 9 km but 27 km or 3 km. The 3→1 arm reuses a pre-trained model from the project's cross-scale sidequest, after four equivalence checks: the static arrays are byte-identical, the split file is byte-identical, the normalization configuration differs only in its timestamp, and the fine npz files are the same. The 27→1 arm is trained from scratch with the same architecture, the same variable set, the same loss, and the same seed. The two arms therefore differ only in the coarse resolution, which is the variable of interest.

The interpretation is pre-registered. The coarse–fine variance decomposition gives a gap fraction of 2.6% for 27→9, 20.4% for 9→3, 15.8% for 3→1, and 55.7% for 27→1. The gap is not a simple function of the scale ratio: 9→3 is larger than 3→1 despite a smaller ratio, and 27→1 is more than three times the gap of 3→1. The pre-registered bands for the relative gain over interpolation are: at least 30% means that the coarse information is not the bottleneck; 20–30% means that the skill degrades but the method remains usable; 10–20% means that the method is beginning to fail; below 10% means that the coarse field contains little usable information for the target.

Two rules are fixed in advance. First, absolute RMSE is not comparable across scales, because the coarse field itself changes; the comparison is always relative to the interpolation baseline on the same coarse input. Second, the boundary between bands is not to be reinterpreted after the results are known. If the 27→1 gain falls below 10%, the thesis will report a negative result and will interpret it as an information-content limit, not as a failure of the architecture. This is the most likely outcome given the 55.7% gap, and the thesis is designed to make it informative rather than embarrassing.

Phase 4 also includes two secondary experiments. The multi-scale joint model trains on a mixture of 27-km, 9-km, and 3-km inputs with a domain indicator, and tests whether a single model can cover the range without a loss of accuracy at 9 km. The cascade experiment chains a 27→9 model with a 9→1 model and compares it with a direct 27→1 model; the cascade is expected to be better when the intermediate scale is dynamically meaningful, but it compounds the errors of the two stages. Both experiments are exploratory and are not required for the main conclusion.

## 5.9 Phase 5: temporal downscaling

Phase 5 extends the method from hourly to 10-minute output. The fine archive contains five intermediate frames between each pair of hourly frames, so the temporal task is to generate the five frames that lie between two 1-km analyses. The baseline is linear interpolation in time. The model is a temporal extension of the spatial model: it takes the two bounding frames and the coarse hourly sequence as input and predicts the intermediate frames, either directly or through a cascade.

The evaluation is deliberately not dominated by point-wise RMSE. A temporal downscaling model can have a low RMSE and still produce a field that is too smooth in time; the metrics therefore include the distribution of 10-minute wind variability, the temporal power spectrum, and the rank histogram of the intermediate frames. The point RMSE is reported, but it is not the sole criterion. The expected difficulty is that the 10-minute variability is partly stochastic and partly driven by the coarse field; the model must reproduce the former without inventing the latter. This is a distributional problem, and the evaluation is designed accordingly.

## 5.10 Phase 6: generalization and observational anchoring

Phase 6 tests whether the method transfers beyond the configuration in which it was developed. The first test is the boundary-layer scheme: the same architecture is trained on the YSU simulation and evaluated on the MYJ test period, and vice versa. The question is whether the learned residual is a property of the coarse–fine relationship or a property of the particular boundary-layer parameterization. The second test is the eta-coordinate mismatch: the coarse input is remapped to a slightly different vertical coordinate, and the model is evaluated with and without an adaptation layer. The third test is the observational anchor described in Section 5.7. The fourth is a set of representative cases: a sea-breeze day, a strong-wind day, and a convective outflow.

The expected outcome is not that the model transfers perfectly. The expected outcome is a quantified statement of how much skill is lost when the configuration changes, and an identification of which changes matter most. A method that is accurate only in the exact configuration in which it was trained is a case study; a method with a measured transfer penalty is a contribution.

## 5.11 Feasibility

The project is feasible for four reasons.

**Data.** About 85% of the required variables are directly available from the WRF archive. The remaining 15% are the constructed variables listed in Table 2, and each has a documented, reproducible construction. The archive is complete for July 2020, the splits are frozen, and the evaluation operator has been validated against synthetic fields. No new simulation is required for Phases 0–5; the YSU simulation for Phase 6 already exists.

**Code and protocol.** The data pipeline, the native-grid dataset, the SI and EDM models, the AGL operator, the divergence loss, and the evaluation scripts are implemented and have been used in the Phase 0–3 experiments. The codebase is version-controlled, and the configuration files for every arm are archived. The evaluation chain has a synthetic self-test that checks the AGL interpolation, the shear accumulation, and the bootstrap against analytic solutions.

**Compute.** The project has used 482.71 GPU hours across 125 jobs. Phase 4 is budgeted at about 25 GPU hours, and Phases 5–6 are estimated at 30–50 GPU hours. The remaining work is small relative to the work already done, and the main constraint is queue latency. The experiments are configured to run on a single GPU, so they do not require a large allocation.

**Time.** The net effort is estimated at 17–25 weeks: 3–4 weeks for Phase 0, 3–4 for Phase 1, 1–2 for Phase 2, 3–5 for Phase 3, 2–3 for Phase 4, 3–4 for Phase 5, and 2–3 for Phase 6, plus 6–8 weeks for writing and revision. Phases 0–3 are complete, so the remaining effort is 7–10 weeks of experiments plus writing. The schedule is shown in Table 3.

**Table 3. Planned schedule for the remaining work.**

| Period | Work package | Milestone |
|---|---|---|
| Nov 2026 | Phase 4: 27→1 and 3→1, gap analysis | Cross-resolution envelope; checkpoint D1 |
| Nov–Dec 2026 | Phase 5: 10-minute temporal downscaling | Temporal skill and spectrum; checkpoint D2 |
| Dec 2026–Jan 2027 | Phase 6: MYJ/YSU, eta mismatch, observations | Transfer penalty and observational anchor |
| Jan–Mar 2027 | Writing, revision, patent, software copyright | Thesis draft and submission |

## 5.12 Risks and mitigation

The risks are listed in Table 4. The most serious is the possibility that the 27→1 experiment produces a negative result. The mitigation is not to avoid the experiment but to pre-register the interpretation, so that a negative result is a statement about the information content of the coarse field rather than a failure of the method. The second risk is the single-month training period. The mitigation is to state the scope clearly and to test the transfer to the YSU simulation and to the strongest-wind cases, which are the conditions most likely to break a July-trained model. The third risk is the sparse vertical observations. The mitigation is to rely on the internal d04 truth for the main evaluation and to use the sounding as an independent anchor rather than as a training signal. The fourth risk is the intermittent training collapse. The mitigation is the lower learning rate, the checkpointing, and the monitoring of the loss trajectory; the collapse is now understood well enough to be detected early. The fifth risk is the 23-versus-40-level question. The mitigation is the stored 40-level archive and the planned sensitivity run. The sixth risk is the under-dispersion of the ensemble. The mitigation is the EDM arm, the rank histogram, and a post-hoc calibration step if the spread–skill ratio remains below one.

**Table 4. Risk register.**

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| 27→1 gain below 10% | Medium–high | Medium | Pre-registered negative-result interpretation; report as information-content limit |
| Single-month training limits generality | High | Medium | State scope; test YSU transfer and strong-wind cases; future multi-month work |
| Sparse vertical observations | High | Medium | Use d04 truth for main evaluation; sounding as independent anchor |
| Intermittent training collapse | Medium | Medium | lr 2 × 10⁻⁴; checkpointing; early detection; report lr for every arm |
| 23 vs 40 levels unresolved | Medium | Low–medium | 40-level archive stored; sensitivity run; confirm with advisor |
| Ensemble under-dispersion | High | Medium | EDM; rank histogram; post-hoc calibration if needed |
| Queue latency and compute | Medium | Low | Single-GPU jobs; 25-hour Phase 4 budget; schedule buffer |

## 5.13 Reproducibility and research integrity

The thesis follows four integrity rules. First, every experiment uses the same frozen split and the same evaluation operator; a result obtained with a different split is not compared with the main table. Second, every number in a report is traceable to a script output, a configuration file, and a stated denominator; summary numbers and detail numbers are generated by the same run, not transcribed by hand. Third, negative results are reported with the same prominence as positive ones, and the interpretation bands are fixed before the results are seen. Fourth, constructed data are labeled as constructed, with the construction method and the validation evidence, in every report that uses them.

The code, the configuration files, and the evaluation scripts will be archived with the thesis. The data are too large to redistribute in full, but the extraction scripts and the static archive are sufficient to rebuild the dataset from the original WRF output. The model weights for the main arms will be released with the paper, subject to the patent timing.

# 6. Progress Related to This Proposed Study

## 6.1 Overview

Phases 0–3 are complete at the level of the main pre-registered comparisons. The work has produced 56 training runs (28 in Phase 1, 15 in Phase 2, 7 in the supervision study, and 6 in the architecture study), used 482.71 GPU hours across 125 jobs, and passed Checkpoints A (protocol freeze, 27 September 2026) and B (input ablation, 30 September 2026). Checkpoint C—the method and supervision-space decision—is effectively complete with the architecture study of 31 October 2026. The remaining Phase 3 item is a secondary ablation review (T3.4), which does not change the main conclusions. The progress is summarized in Table 5 and described in the following subsections.

**Table 5. Summary of completed phases.**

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

Phase 0 built the archive and, more importantly, established the rules that make the later comparisons meaningful. The fine domain d04 was extracted every 10 minutes on the native Arakawa C grid, giving 4,464 frames per boundary-layer scheme (8,928 files in total, about 44 GB). The coarse domain d02 was extracted hourly, giving 744 frames per scheme (1,488 files, about 18 GB). The two archives are paired one-to-one at the top of each hour, and the five intermediate fine frames are retained for the temporal experiments. The eta-coordinate check against the namelist gives a maximum deviation of 2.9 × 10⁻⁸, and the point-by-point comparison with the original wrfout files gives a maximum deviation of zero. These checks establish that the archive is a faithful representation of the simulation, not a lossy derivative.

The training space is the native C grid, not a regridded Cartesian product. The U, V, and W fields are placed on a 100 × 121 canvas, with the vertical dimension folded into channels. The training target uses 23 mass levels and 24 W interfaces; the full archive stores 40 mass levels and 41 interfaces, so the 40-level configuration can be rerun without re-extraction. The 11 AGL delivery levels are computed with a per-pixel ln z interpolation table, with the 10-m level anchored to U10/V10. The round-trip error of the operator is 0.146 m s⁻¹ for U and 0.155 m s⁻¹ for V, with 95th percentiles of 0.300 and 0.319 m s⁻¹; against a same-frame signal RMS of 1.31 m s⁻¹, this is about 11%, and it is small relative to the task error of about 31%. The synthetic ln z field round-trips to 9.5 × 10⁻⁷.

The truth diagnostics are part of the contribution. The power spectra of all four domains steepen at about 7Δx: the d01 slope changes from −2.34 to −3.72, d02 from −2.60 to −3.91, d03 from −2.05 to −4.02, and d04 from −2.31 to −4.09. This is the effective-resolution signature of the model, and it sets a limit on what any downscaling method can recover: the target contains little reliable power below about seven grid intervals, and a model that produces more small-scale structure than the truth is not necessarily better. The divergence check on the d04 C grid gives internal-cell P95 values of 8.1 × 10⁻⁴, 1.07 × 10⁻³, and 4.3 × 10⁻⁴ kg m⁻³ s⁻¹ for the three strong-wind times; after dividing by density, the values are 7.5 × 10⁻⁴, 9.9 × 10⁻⁴, and 3.9 × 10⁻⁴ s⁻¹. These are the numbers against which the model's divergence is compared, and they are also the basis for the threshold τ in the physical constraint.

The boundary-layer sensitivity check compared MYJ and YSU. The near-surface wind RMSE between the two schemes is 1.39 m s⁻¹ (P95 2.03 m s⁻¹), the PBLH difference is 90.7 m, and the friction-velocity RMSE is 0.115 m s⁻¹. The difference is large enough that the two schemes cannot be treated as interchangeable, and the development experiments are therefore fixed to MYJ. The YSU simulation is reserved for the transfer test in Phase 6, where the question is precisely whether a model trained on one scheme transfers to the other.

## 6.3 Phase 1: input ablation and the residual output

Phase 1 ran 28 experiments: 15 with direct output and 13 with residual output. The first result is the most consequential. The direct-output baseline has an AGL vector RMSE of 1.311 m s⁻¹, and 13 of the 15 direct-output arms are worse than bicubic interpolation (1.162 m s⁻¹). The residual-output baseline reaches 0.963 m s⁻¹, a reduction of 27%, and all 13 residual arms are better than bicubic (1.1617 m s⁻¹). The diagnosis is that the direct model must predict the full wind field, including the large-scale drift, from a coarse input that already contains that drift; the error in the drift accumulates over the eleven Euler steps and reaches about 0.85 m s⁻¹. The residual model removes the drift by construction and learns only the increment, which is a much smaller and more stationary target.

The residual arms also show that the added variables do not help. The compact variable set V*—coarse U/V on 23 levels, coarse z_agl, coarse log z0, cos(SZA), and fine geometry—is the best or statistically indistinguishable from the best in every comparison. Adding MOST is neutral (0.9731 versus 0.9634, not significant). Adding θ is slightly worse (+0.9%, significant). Adding the urban roughness variant (+7.9%), the urban-plus-vegetation variant (+8.1%), the height difference (+11.6%), the coordinate channels (+8.3%), W (+12.1%), or PH (+14.3%) all degrade the score. The negative results are not a failure of the ablation; they are the evidence that the compact set is sufficient and that adding physically plausible but redundant variables increases the variance of the fit.

The most striking negative result is the coordinate input. Adding the latitude–longitude channels degrades the RMSE by 8.3%, and the degradation is significant. The interpretation is that the coordinates allow the network to memorize the geography of the training month instead of learning a transferable mapping; the static fields already provide the geometry, and the coordinates add a shortcut that does not generalize. This result motivates the third hard rule of the project: geographic coordinates are used for pairing, observation matching, and plotting, but not as network inputs.

The W channel deserves a separate note. W accounts for only one third of the target channels, but it contributes 68% of the unweighted L1 loss, because its variance and its error are large relative to U and V. The later experiments therefore down-weight W to 0.5, and the primary metric is defined on the horizontal wind vector, not on the full 3D vector. This is a deliberate choice: the operational product is the horizontal wind that a vehicle experiences, and W is treated as an auxiliary constraint rather than as a co-equal target. The choice is stated explicitly so that the reported RMSE is not mistaken for a full 3D error.

**Table 6. Selected Phase 1 residual arms (AGL vector RMSE, m s⁻¹).**

| Arm | RMSE | Change vs residual baseline | Note |
|---|---|---|---|
| Residual baseline (V*) | 0.9634 | — | 23 levels, residual output |
| V* without explicit time encoding | 0.9601 | −0.3% (ns) | Simplest time encoding is sufficient |
| V* with z0 only | 0.9607 | −0.3% (ns) | z0 is retained |
| V* + θ | 0.9721 | +0.9% (significant) | θ adds variance |
| V* + MOST | 0.9731 | +1.0% (ns) | Neutral |
| V* + z_agl difference | 0.9978 | +3.6% (significant) | Redundant with z_agl |
| V* + urban z0 | 1.0422 | +8.2% | Degrades |
| V* + coordinates | 1.0461 | +8.6% (significant) | Shortcut, not transferable |
| V* + W | 1.0843 | +12.6% | W is an auxiliary target |
| V* + PH | 1.1066 | +14.9% | Redundant with z_agl |
| y0 (coarse regridded) | 1.1161 | +15.9% | No model |
| Bicubic interpolation | 1.1617 | +20.6% | Classical baseline |

The percentages in Table 6 are relative to the residual baseline of 0.9634, not to the direct baseline; the two baselines are different experiments and should not be mixed. The table is included to make the negative results visible, not to rank the variables by physical importance.

## 6.4 Phase 2: loss functions and physical constraints

Phase 2 ran 15 experiments with the UNet, V*, residual output, and model-level supervision. The L1 baseline is 0.9601. The spectral loss is 1.0118 (+5.2%), the L2 loss is 1.0213 (+6.1%), the vorticity warm-start arm is 1.0021 (+4.2%), the divergence warm-start arm is 1.0460 (+8.6%), and the extremum arm is 1.1175 (+15.7%). The extremum arm is the clearest failure: the loss pushes the model toward the tails, but the point accuracy collapses to the level of the coarse field. The result is consistent with the literature on extreme-value losses in regression: a loss that emphasizes the tails can improve the tail statistics while degrading the bulk.

The divergence arm is the most instructive. At training time, the hinge penalty is applied to the single-step prediction ŷ1, and a probe shows that 42.7% of the predicted divergence exceeds τ, with a P95/τ ratio of 3.95. At sampling time, the output divergence exceedance fraction is only 1.5%, and the P95 is 5.5 × 10⁻⁴ s⁻¹, close to the truth value of 4.9 × 10⁻⁴ s⁻¹. The constraint therefore does not correct a large physical bias; it suppresses the high-frequency component of the predicted divergence that is not present in the truth. This is why the RMSE cost (+8.6%) is not accompanied by a proportional physical gain. The result is a warning: a physics-informed loss that is evaluated on a diagnostic can be dominated by estimator noise, and its benefit must be demonstrated on the diagnostic, not assumed.

The Phase 2 work also produced an engineering finding that affects every subsequent experiment. About half of the training trajectories collapse between epochs 7 and 51: the train and validation losses jump from 0.11–0.13 to 0.27–0.30 within a few epochs, with no NaN, and the run can recover on its own. One run dropped at epoch 13, recovered around epoch 110, dropped again at 125, and recovered around 140. A patience of 40 would have terminated the run during the first recovery, which means that the early-stopping rule can kill a run that would have converged. The fix is to lower the learning rate from 5 × 10⁻⁴ to 2 × 10⁻⁴; the 147-epoch run at the lower rate is stable and reaches 0.9574, statistically indistinguishable from the 0.9601 baseline. Cosine decay does not fix the collapse, and the L2 data term is also stable. The lesson is that the early-stopping victims in the input ablation (the cosine arm, the urban-z0 arms, the height-difference arm, the coordinate arm, and the MOST-flux arm) should be read as lower bounds, not as converged comparisons. The V* conclusion is not affected, because the retained variables are the ones that were stable.

## 6.5 Phase 3: supervision space, architecture, and capacity

The supervision study fixed the UNet, V*, pure L1, residual output, and a learning rate of 2 × 10⁻⁴, and changed only the space in which the accuracy loss is computed. The results are shown in Table 7. The model-level baseline is 0.9574. AGL-only supervision reaches 0.9383 (−2.0%, not significant). Model-level supervision with low-level weighting reaches 0.8904 (−7.0%, significant). Dual-space supervision reaches 0.8697 (−9.2%, CI [−0.1030, −0.0721]). The shear RMSE falls from 0.00885 to 0.00704 (−20.5%, CI [−0.00201, −0.00164]). The ordering is monotonic: as the loss moves closer to the delivery space, the AGL skill improves, and the dual-space loss is the best of the four.

**Table 7. Supervision-space comparison (144-h test set; 10–500 m AGL; 8 shear pairs).**

| Supervision | AGL vector RMSE (m s⁻¹) | Δ vs model-level | 95% CI | Shear RMSE (m s⁻¹ m⁻¹) | Δ shear | 95% CI |
|---|---|---|---|---|---|---|
| Model-level (baseline) | 0.9574 | — | — | 0.00885 | — | — |
| AGL only | 0.9383 | −2.0% | [−0.0444, +0.0046] | 0.00798 | −9.9% | [−0.00099, −0.00077] |
| Model-level + low-level weighting | 0.8904 | −7.0% | [−0.0878, −0.0475] | 0.00741 | −16.4% | [−0.00174, −0.00117] |
| Dual-space | 0.8697 | −9.2% | [−0.1030, −0.0721] | 0.00704 | −20.5% | [−0.00201, −0.00164] |

The three-seed check tempers the result. The seeds give 0.8697 (−9.2%), 0.9573 (−0.01%, not significant), and 0.9041 (−5.6%), with a mean of −4.9%. The shear gain is consistent across seeds (−20.5%, −13.7%, and −14.5%), and the 10-m level improves in every seed. The honest summary is that the AGL gain is real but seed-sensitive, while the shear gain is robust. The thesis will report the seed distribution rather than a single seed, and it will treat the shear gain as the more reliable evidence for the dual-space mechanism.

The mechanism decomposition attributes about 76% of the total gain to the low-level weighting (−0.0670 of −0.0876) and about 24% to the spatial alignment (−0.0206, CI [−0.0299, −0.0112]). The joint arm does not degrade the upper levels, while the low-level-weighting-only arm degrades at 500 and 700 m (+0.046 and +0.034). This is the strongest argument for the dual-space design: the AGL term alone improves the low levels at the expense of the upper levels, and the model-level term prevents that trade.

The spatial stratification shows that the gain is not confined to one surface type. At 10–100 m, the baseline RMSEs for steep-urban, steep-rural, flat-urban, and flat-rural are 1.2605, 1.2850, 1.0447, and 0.9054 m s⁻¹; the dual-space values are 1.1201, 1.1778, 0.9354, and 0.7967 m s⁻¹, a reduction of 8.3–12.0% in every group. The improvement is therefore not a coastal or urban artifact. The case study of 19 July 2020, 05:00 UTC, a day with a domain-mean wind of 11.5 m s⁻¹, shows the same behavior at 100 m: the dual-space model gives 11.44 m s⁻¹, the model-level baseline gives 11.32 m s⁻¹, and the truth is 11.53 m s⁻¹. The dual-space model is closer, but the difference is small relative to the case-to-case variability; the case is illustrative, not decisive.

The architecture study compared six arms against the 16-member SI ensemble baseline. The baseline is 0.9420. The deterministic 79.26M UNet regression is 0.8277 (−12.1%, CI [−0.1853, −0.0520]); a second seed gives 0.8215 (−12.8%, CI [−0.1839, −0.0649]). The regression-plus-EDM arm is 0.8715 (−7.5%, CI [−0.1418, −0.0076]). The 19.01M SwinIR is 0.9981 (+5.9%, CI [+0.0356, +0.0788]), and the 19.87M UNet is 1.0596 (+12.5%, CI [+0.1059, +0.1301]). The results are shown in Table 8.

**Table 8. Architecture and capacity comparison (144-h test set; 10–500 m AGL).**

| Arm | Parameters | AGL vector RMSE (m s⁻¹) | Δ vs baseline | 95% CI | Shear RMSE (m s⁻¹ m⁻¹) | Δ shear |
|---|---|---|---|---|---|---|
| p2 SI ensemble, N = 16 (baseline) | 79.26M | 0.9420 | — | — | 0.00960 | — |
| p3 deterministic regression | 79.26M | 0.8277 | −12.1% | [−0.1853, −0.0520] | 0.00809 | −15.7% |
| p3 regression, second seed | 79.26M | 0.8215 | −12.8% | [−0.1839, −0.0649] | 0.00803 | −16.4% |
| p3 regression + EDM | 79.26M + ε | 0.8715 | −7.5% | [−0.1418, −0.0076] | 0.00948 | −1.3% |
| p3 SwinIR | 19.01M | 0.9981 | +5.9% | [+0.0356, +0.0788] | 0.00843 | −12.2% |
| p3 small UNet | 19.87M | 1.0596 | +12.5% | [+0.1059, +0.1301] | 0.01141 | +18.8% |

Three conclusions follow. First, capacity matters: the 19.87M UNet is 1.0596 and the 79.26M SI baseline is 0.9420, an 11.1% capacity gain. Second, architecture matters at fixed capacity: the 19.01M SwinIR is 5.8% better than the 19.87M UNet, with slightly fewer parameters. Third, the 79.26M UNet is 5.6% better than the SwinIR, so capacity is the first-order factor and architecture is the second-order factor. The per-parameter comparison favors SwinIR, but the absolute skill favors the larger UNet. The thesis uses the large UNet for the main arms and treats SwinIR as a diagnostic of the architecture–capacity trade-off.

The shear results add an important nuance. The regression improves all eight layer pairs, from −15.2% at 10–30 m to −7.1% at 300–500 m. The SwinIR improves the low-level pairs (−13.5% for the four pairs below 100 m) but only −2.0% above 100 m, and it degrades the 300–500 m pair by 3.7%. The SwinIR's global attention is good at capturing the near-surface texture but poor at preserving the vertical gradient in the upper part of the layer. The regression's convolutional inductive bias is better matched to the vertical structure. This is a concrete example of why a 3D target requires a different architecture evaluation than a 2D image: a model that wins on the 2D texture can lose on the vertical gradient.

The ensemble evaluation shows a different ranking. The UNet-SI ensemble has a spread of 0.596 and a CRPS of 0.363; the SwinIR ensemble has a spread of 0.461 and a CRPS of 0.399. Both are under-dispersed: the spread–skill ratio is 0.61–0.69 for UNet-SI and 0.49–0.50 for SwinIR. The rank histograms are U-shaped, with the UNet-SI first and last bins at +54.4% and +96.7% and the SwinIR at +105.9% and +217.9%; the mean ranks are 8.55 and 9.00 against an ideal of 8. The 150–300 m layer is the most under-dispersed (0.55–0.57 for UNet-SI). The spread does contain information: the Spearman correlation between spread and hourly RMSE is 0.734 for UNet-SI and 0.576 for SwinIR. The ensemble is therefore useful as a relative uncertainty signal even though its absolute magnitude is too small.

The EDM arm is the best probabilistic model. Its CRPS is 0.3384, 6.8% better than the UNet-SI ensemble, and its spread–skill ratio is 0.87–0.91, much closer to one. Its mean rank is 7.09, slightly over-dispersed relative to the ideal of 8. But its point RMSE is 0.8715, worse than the regression's 0.8277, and its shear improvement is only −1.3%. On the 31 July strong-wind day, its bias is 0.105 m s⁻¹, compared with 0.043 m s⁻¹ for the regression. The EDM is a distributional model, not a point model, and the thesis treats it accordingly.

The vertical analysis shows that the advantage of the learned model is largest near the surface and decreases with height. The RMSE reduction relative to the interpolation baseline is 29.9% at 10 m, 18.1% at 500 m, and 14.2% at 1 km. The deterministic sampling at 1 km is actually 1.5% worse than the baseline, while the ensemble and the SwinIR are 6.3% and 3.5% better. The height dependence is consistent with the physics: the coarse field contains more information about the free atmosphere than about the surface layer, and the surface layer is where the learned correction has the most to add. The height-band sensitivity check confirms that the ranking of the arms is identical for the 10–100, 10–300, 10–500, and 10–1000 m bands (regression −11.8% to −12.4%, SwinIR +5.9% to +6.5%), so the main conclusion is not an artifact of the 10–500 m choice.

Finally, the comparison is fair to the ensemble baseline. The same weights sampled deterministically give 0.9574, while the 16-member ensemble mean gives 0.9420, a 1.6% advantage from averaging. The regression's −12.1% is therefore measured against a baseline that is already stronger than a single deterministic sample. The thesis reports both numbers so that the reader can see the effect of the ensemble averaging.

## 6.6 What the preliminary results imply for the thesis

The preliminary results support a two-product design. The deterministic regression is the best point predictor: it is 12.1% better than the ensemble baseline, it improves the shear at every layer pair, and it is stable across two seeds. The EDM is the best distributional model: it has the lowest CRPS and the best-calibrated spread, but it is weaker on point RMSE, shear, and the strong-wind bias. A single product cannot be optimal on both axes, and the thesis will therefore report a deterministic product for point accuracy and an ensemble product for uncertainty, with the regression mean used as the deterministic product and the EDM residual used for the ensemble.

The supervision result and the architecture result are complementary. Dual-space supervision improves the AGL skill and the shear without degrading the 500–700 m AGL levels in the single-seed comparison; the regression improves the point skill; the EDM improves the distribution. The natural next step is to combine them: a regression-plus-EDM model trained with dual-space supervision. That combination has not yet been trained, and it is part of the Phase 4–5 plan rather than a completed result. The thesis will test whether the gains compose or whether the dual-space loss interacts unfavorably with the EDM residual.

The preliminary results also identify the questions that remain open. The seed sensitivity of the AGL gain must be resolved with more seeds. The 23-versus-40-level question must be settled with a sensitivity run. The ensemble is under-dispersed in the SI and GAN arms and slightly over-dispersed in the EDM arm; a post-hoc calibration may be needed. The 27→1 experiment is the largest unknown, and its result will determine whether the thesis's cross-resolution claim is a positive envelope or a negative information-content limit.

# 7. Preliminary Chapter Outline of the Thesis

The thesis is organized into seven chapters. The first two establish the problem and the data; the middle three present the method and its evaluation; the last two synthesize the results and state the limits. The outline follows the work packages in Section 4.2, so that each chapter corresponds to a coherent set of experiments rather than to a chronological log.

## Chapter 1 Introduction

Chapter 1 states the operational problem, reviews the three families of downscaling methods, and defines the scientific questions. It explains why a 3D, native-grid, AGL-delivered product is different from a 2D super-resolution problem, and it introduces the supervision-space question as the organizing idea of the thesis.

### 1.1 Background: the low-altitude economy and the need for 3D wind
### 1.2 Dynamical, statistical, and machine-learning downscaling
### 1.3 Scientific questions, objectives, and contributions
### 1.4 Thesis structure

## Chapter 2 Data, Variable System, and Evaluation Framework

Chapter 2 documents the WRF simulation, the native-grid archive, the variable system, and the evaluation protocol. It gives the provenance of every input, including the constructed variables, and it reports the truth diagnostics that bound what any downscaling method can recover.

### 2.1 Study domain and WRF simulation
### 2.2 Native-grid data engineering and the AGL operator
### 2.3 Variable system and data provenance
### 2.4 Evaluation protocol, baselines, and statistical tests
### 2.5 Truth diagnostics: spectra, divergence, and boundary-layer sensitivity

## Chapter 3 Model-Level Downscaling Baseline and Input Conditions

Chapter 3 answers the first practical question: what should the model predict, and what should it be given? It compares direct and residual output, reports the 28-run input ablation, and derives the compact variable set V*. The negative results—especially the coordinate shortcut—are presented as evidence rather than as a failure.

### 3.1 Direct versus residual output
### 3.2 Input ablation and the compact variable set V*
### 3.3 Error decomposition: drift, W dominance, and the limits of added variables
### 3.4 Implications for the 3D target

## Chapter 4 Method Comparison and Supervision Space

Chapter 4 is the methodological core. It presents the diffusion formulation, the dual-space supervision layer, the architecture and capacity comparison, the native-grid divergence constraint, and the ensemble calibration. It reports the supervision-space table and the six-arm architecture table, and it separates the deterministic and probabilistic conclusions.

### 4.1 Stochastic-interpolant diffusion and the regression-plus-EDM design
### 4.2 Dual-space supervision: operator, loss, and mechanism
### 4.3 Architecture and capacity at fixed data and loss
### 4.4 Compressible divergence on the native C grid
### 4.5 Ensemble calibration: CRPS, spread–skill, and rank histograms

## Chapter 5 Cross-Resolution and Temporal Downscaling

Chapter 5 tests the method outside the 9→1 km pair. It reports the 27→1 and 3→1 experiments, the multi-scale joint model, the cascade comparison, and the 10-minute temporal downscaling. The central result is the relationship between the coarse–fine variance gap and the achievable skill.

### 5.1 The resolution-gap experiment and the pre-registered bands
### 5.2 Multi-scale joint training
### 5.3 Cascade versus direct downscaling
### 5.4 Temporal downscaling from hourly to 10 minutes

## Chapter 6 Generalization, Robustness, and Observational Anchoring

Chapter 6 asks whether the method transfers. It compares MYJ and YSU, tests the eta-coordinate mismatch, validates against the Hong Kong surface stations and the IGRA sounding, and analyzes representative cases. It closes with a structured statement of limitations.

### 6.1 Boundary-layer scheme transfer
### 6.2 Eta-coordinate mismatch and input adaptation
### 6.3 Surface and sounding validation
### 6.4 Case studies: sea breeze, strong wind, and convective outflow
### 6.5 Limitations and their implications

## Chapter 7 Conclusions and Outlook

Chapter 7 summarizes the answers to the four scientific questions, states the methodological and practical contributions, and identifies the next steps: a multi-season archive, a multi-city transfer study, and an operational prototype with latency and reliability requirements.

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
